"""API tests: visit dates, trend endpoint, doctor reviews/agreement, and upgrading an older database.
Trends use recorded eye measurements only (IOP, cup-to-disc ratio, visual acuity), never fundus-image scores.
Images are synthetic and the model is a stub: these tests check wiring, ordering, permissions and persistence."""
import json
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, inspect, text, select

from app.core.audit import AuditLog
from app.core.database import ensure_columns
from tests.conftest import auth, fundus_like, make_doctor, png, register_patient, to_bytes

BASE = datetime(2024, 1, 15, tzinfo=timezone.utc)


def day(i: int, gap: int = 90) -> str:
    return (BASE + timedelta(days=gap * i)).date().isoformat()


def post_visit(client, token, pid, examined_at=None, *, right=True, left=False, clinical=None, seed=1):
    files, data = {}, {}
    if right:
        files["right_image"] = ("r.png", png(seed=seed), "image/png")
    if left:
        files["left_image"] = ("l.png", png(seed=seed + 100), "image/png")
    if examined_at:
        data["examined_at"] = examined_at
    if clinical is not None:
        data["clinical"] = json.dumps(clinical)
    return client.post(f"/api/v1/patients/{pid}/screenings", files=files, data=data, headers=auth(token))


@pytest.fixture
def world(client, stub):
    d = make_doctor(client)
    p = register_patient(client)
    return client, stub, d, p


# ---------- visit date ----------

def test_doctor_can_backdate_a_visit_and_created_at_stays_now(world):
    c, stub, d, p = world
    r = post_visit(c, d, p["patient_id"], "2023-03-01")
    assert r.status_code == 201, r.text
    b = r.json()
    assert b["examined_at"].startswith("2023-03-01")
    assert datetime.fromisoformat(b["created_at"]) > datetime(2025, 1, 1, tzinfo=timezone.utc)


def test_default_examined_at_is_now(world):
    c, _, d, p = world
    b = post_visit(c, d, p["patient_id"]).json()
    assert abs((datetime.fromisoformat(b["examined_at"]) - datetime.now(timezone.utc)).total_seconds()) < 60


def test_patient_cannot_set_the_examination_date(world):
    c, _, _, p = world
    r = post_visit(c, p["token"], p["patient_id"], "2023-03-01")
    assert r.status_code == 403
    assert post_visit(c, p["token"], p["patient_id"]).status_code == 201          # but a normal upload is fine


@pytest.mark.parametrize("value,code", [("2999-01-01", 422), ("1970-01-01", 422), ("not-a-date", 422)])
def test_examination_date_validation(world, value, code):
    c, _, d, p = world
    assert post_visit(c, d, p["patient_id"], value).status_code == code


def test_history_is_ordered_by_visit_date_not_upload_order(world):
    c, _, d, p = world
    for i in (2, 0, 3, 1):                                                       # uploaded out of order on purpose
        assert post_visit(c, d, p["patient_id"], day(i), seed=i + 1).status_code == 201
    items = c.get(f"/api/v1/patients/{p['patient_id']}/screenings", headers=auth(d)).json()["items"]
    assert [i["examined_at"][:10] for i in items] == [day(3), day(2), day(1), day(0)]


def test_doctor_can_correct_a_visit_date_and_it_is_audited(world):
    c, _, d, p = world
    sid = post_visit(c, d, p["patient_id"], "2024-02-01").json()["id"]
    r = c.post(f"/api/v1/screenings/{sid}/examined-at", json={"examined_at": "2024-01-10"}, headers=auth(d))
    assert r.status_code == 200 and r.json()["examined_at"].startswith("2024-01-10")
    with c.app.state.session_factory() as db:
        assert db.scalar(select(AuditLog).where(AuditLog.action == "screening.set_examined_at", AuditLog.entity_id == sid)) is not None
    assert c.post(f"/api/v1/screenings/{sid}/examined-at", json={"examined_at": "2024-01-11"}, headers=auth(p["token"])).status_code == 403


def test_risk_age_uses_the_visit_date_not_the_upload_date(world):
    c, _, d, _ = world
    kid = c.post("/api/v1/patients", json={"full_name": "Old Timer", "date_of_birth": "2000-01-01", "sex": "female"}, headers=auth(d))
    assert kid.status_code == 201, kid.text
    s = post_visit(c, d, kid.json()["id"], "2010-01-02").json()
    assert s["risk"]["inputs"]["age_years"] == 10


# ---------- trends ----------

def seed_rising_iop(c, d, pid, values=(15.0, 16.5, 18.0, 19.5, 21.0), order=None):
    order = order or range(len(values))
    for i in order:
        r = post_visit(c, d, pid, day(i), clinical={"iop_od": values[i], "cdr_od": 0.4}, seed=i + 1)
        assert r.status_code == 201, r.text


def test_rising_iop_over_five_visits_is_worsening_and_explained(world):
    c, stub, d, p = world
    stub.risk = 0.5
    seed_rising_iop(c, d, p["patient_id"], order=[3, 0, 4, 2, 1])               # out-of-order uploads
    r = c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(d))
    assert r.status_code == 200, r.text
    t = r.json()
    assert t["direction"] == "worsening" and t["driven_by"] == "right"
    right, left = t["eyes"]["right"], t["eyes"]["left"]
    assert right["direction"] == "worsening" and right["deciding_signals"] == ["iop"] and right["confidence"] == "high"
    assert left["direction"] == "insufficient_data"
    iop = right["signals"]["iop"]
    assert iop["n_points"] == 5 and iop["method"] == "theil_sen" and iop["p_value"] < 0.05 and iop["change"] == pytest.approx(6.0, abs=0.01)
    assert [pt["value"] for pt in iop["points"]] == [15.0, 16.5, 18.0, 19.5, 21.0]       # ordered by visit date
    assert right["signals"]["cdr"]["state"] == "stable"
    assert set(right["signals"]) == {"iop", "cdr", "va_logmar"}                              # no image signal
    assert not any("placeholder" in w for w in t["warnings"])                               # every threshold now has a reference basis
    assert t["rules_sha256"] and t["current_tier"] in ("Low", "Moderate", "High", "Incomplete")
    with c.app.state.session_factory() as db:
        assert db.scalar(select(AuditLog).where(AuditLog.action == "trends.view")) is not None


def test_image_scores_never_drive_the_trend(world):
    """The image model says normal vs abnormal at one moment. A rising image score with no measurements is not a trend."""
    c, stub, d, p = world
    for i, prob in enumerate([0.05, 0.15, 0.35, 0.6, 0.85]):
        stub.risk = prob
        assert post_visit(c, d, p["patient_id"], day(i), seed=i + 1).status_code == 201
    t = c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(d)).json()
    assert t["direction"] == "insufficient_data"
    assert set(t["eyes"]["right"]["signals"]) == {"iop", "cdr", "va_logmar"}


def test_rising_image_score_does_not_override_flat_measurements(world):
    c, stub, d, p = world
    for i, prob in enumerate([0.05, 0.2, 0.4, 0.65, 0.9]):
        stub.risk = prob
        assert post_visit(c, d, p["patient_id"], day(i), clinical={"iop_od": 15.0, "cdr_od": 0.4}, seed=i + 1).status_code == 201
    t = c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(d)).json()
    assert t["direction"] == "stable" and t["eyes"]["right"]["deciding_signals"] and "image_logit" not in t["eyes"]["right"]["signals"]


def test_a_visit_whose_image_failed_quality_still_counts_for_its_measurements(world):
    c, stub, d, p = world
    stub.risk = 0.3
    for i in range(3):
        post_visit(c, d, p["patient_id"], day(i), clinical={"iop_od": 15.0 + i}, seed=i + 1)
    black = to_bytes(fundus_like(size=(900, 900), brightness=0.1))                       # hard quality fail -> stored, not analysed
    r = c.post(f"/api/v1/patients/{p['patient_id']}/screenings", files={"right_image": ("b.png", black, "image/png")},
               data={"examined_at": day(3), "clinical": json.dumps({"iop_od": 18.0})}, headers=auth(d))
    assert r.status_code == 201 and r.json()["images"][0]["analysis_status"] == "skipped_quality"
    iop = c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(d)).json()["eyes"]["right"]["signals"]["iop"]
    assert iop["n_points"] == 4 and not iop["excluded"]


def test_two_entries_on_the_same_day_are_one_visit_not_two_trend_points(world):
    c, stub, d, p = world
    for i, (when, iop) in enumerate([(day(0), 15.0), (day(0), 15.4), (day(1), 15.2), (day(2), 15.1)]):    # visit 0 was entered twice
        assert post_visit(c, d, p["patient_id"], when, clinical={"iop_od": iop}, seed=i + 1).status_code == 201
    sig = c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(d)).json()["eyes"]["right"]["signals"]["iop"]
    assert sig["n_points"] == 3 and [pt["n_merged"] for pt in sig["points"]] == [2, 1, 1] and sig["state"] == "stable"


def test_uploads_minutes_apart_are_one_visit_not_a_trend(world):
    # regression for the real-world case: several test uploads filed under one patient within minutes
    c, stub, d, p = world
    for i, iop in enumerate((14.0, 15.0, 14.5)):
        assert post_visit(c, d, p["patient_id"], None, clinical={"iop_od": iop}, seed=i + 1).status_code == 201
    t = c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(d)).json()
    iop = t["eyes"]["right"]["signals"]["iop"]
    assert t["direction"] == "insufficient_data"                                          # one visit, however many uploads
    assert iop["n_points"] == 1 and iop["points"][0]["n_merged"] == 3 and iop["points"][0]["value"] == pytest.approx(14.5)


def test_repeats_of_one_visit_that_wildly_disagree_are_inconclusive_with_a_reason(world):
    c, stub, d, p = world
    for i, iop in enumerate((12.0, 31.0, 13.0)):                                          # typo or wrong eye filed together
        assert post_visit(c, d, p["patient_id"], day(0), clinical={"iop_od": iop}, seed=i + 1).status_code == 201
    post_visit(c, d, p["patient_id"], day(1), clinical={"iop_od": 13.0}, seed=9)
    t = c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(d)).json()
    sig = t["eyes"]["right"]["signals"]["iop"]
    assert sig["state"] == "inconclusive" and "same eye" in sig["reason"] and t["direction"] == "inconclusive"


def test_trends_with_a_single_visit_is_insufficient_not_an_error(world):
    c, _, d, p = world
    post_visit(c, d, p["patient_id"], day(0), clinical={"iop_od": 15.0})
    t = c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(d)).json()
    assert t["direction"] == "insufficient_data"
    assert c.get(f"/api/v1/patients/{register_patient(c, 'x@y.org', 'No Visits')['patient_id']}/trends", headers=auth(d)).json()["direction"] == "insufficient_data"


def test_patients_cannot_see_trends_unless_ai_results_are_enabled_and_never_other_patients(make_client, stub):
    c = make_client()
    d, p, q = make_doctor(c), register_patient(c), register_patient(c, "other@clinic.org", "Other P")
    post_visit(c, d, p["patient_id"], day(0))
    assert c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(p["token"])).status_code == 403
    assert c.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(q["token"])).status_code == 404
    assert c.get(f"/api/v1/patients/{p['patient_id']}/trends").status_code == 401
    assert c.get("/api/v1/trends/rules", headers=auth(p["token"])).status_code == 403
    c2 = make_client(patient_can_see_ai_results=True)
    d2, p2 = make_doctor(c2, "dr2@clinic.org"), register_patient(c2, "p2@clinic.org", "Second P")
    assert c2.get(f"/api/v1/patients/{p2['patient_id']}/trends", headers=auth(p2["token"])).status_code == 200


def test_rules_endpoint_exposes_thresholds_and_hash(world):
    c, _, d, _ = world
    r = c.get("/api/v1/trends/rules", headers=auth(d)).json()
    assert r["rules_version"] == "trends-v1" and len(r["rules_sha256"]) == 64 and r["rules"]["signals"]["iop"]["mdc"] == 3.0


# ---------- doctor reviews & agreement ----------

def test_doctor_review_stores_the_system_direction_computed_server_side(world):
    c, stub, d, p = world
    seed_rising_iop(c, d, p["patient_id"])
    r = c.post(f"/api/v1/patients/{p['patient_id']}/trends/reviews", json={"scope": "right", "doctor_direction": "worsening", "comment": "IOP up"}, headers=auth(d))
    assert r.status_code == 201, r.text
    b = r.json()
    assert b["system_direction"] == "worsening" and b["agrees"] is True and b["n_visits"] == 5 and b["doctor_name"] == "Dr. Test"
    r2 = c.post(f"/api/v1/patients/{p['patient_id']}/trends/reviews", json={"scope": "right", "doctor_direction": "stable"}, headers=auth(d))
    assert r2.json()["agrees"] is False
    hist = c.get(f"/api/v1/patients/{p['patient_id']}/trends/reviews", headers=auth(d)).json()
    assert [h["doctor_direction"] for h in hist] == ["stable", "worsening"]            # append-only, newest first
    assert c.post(f"/api/v1/patients/{p['patient_id']}/trends/reviews", json={"scope": "right", "doctor_direction": "insufficient_data"}, headers=auth(d)).status_code == 422


def test_system_direction_cannot_be_supplied_by_the_client(world):
    c, _, d, p = world
    seed_rising_iop(c, d, p["patient_id"])
    r = c.post(f"/api/v1/patients/{p['patient_id']}/trends/reviews", json={"scope": "right", "doctor_direction": "stable", "system_direction": "stable"}, headers=auth(d))
    assert r.status_code == 201 and r.json()["system_direction"] == "worsening"        # extra field ignored; server value stored


def test_agreement_uses_the_newest_review_per_patient_and_scope(world):
    c, stub, d, p = world
    seed_rising_iop(c, d, p["patient_id"])
    q = register_patient(c, "q@clinic.org", "Quiet Q")
    post_visit(c, d, q["patient_id"], day(0), clinical={"iop_od": 15.0})
    post_visit(c, d, q["patient_id"], day(1), clinical={"iop_od": 15.4})
    post = lambda pid, direction, scope="right": c.post(f"/api/v1/patients/{pid}/trends/reviews", json={"scope": scope, "doctor_direction": direction}, headers=auth(d))
    post(p["patient_id"], "stable")           # later corrected below
    post(p["patient_id"], "worsening")
    post(q["patient_id"], "stable")
    a = c.get("/api/v1/trends/agreement", headers=auth(d)).json()
    assert a["n_reviews"] == 2 and a["n_scored"] == 2 and a["raw_agreement"] == 1.0
    assert a["matrix"] == {"worsening": {"worsening": 1}, "stable": {"stable": 1}} and a["cohens_kappa"] == 1.0
    assert c.get("/api/v1/trends/agreement", headers=auth(p["token"])).status_code == 403


# ---------- upgrading an older database ----------

def test_ensure_columns_adds_examined_at_and_backfills_from_created_at(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE screenings (id VARCHAR(32) PRIMARY KEY, patient_id VARCHAR(32), created_at DATETIME)"))
        conn.execute(text("INSERT INTO screenings VALUES ('a', 'p', '2023-05-05 10:00:00')"))
    assert ensure_columns(eng) == ["screenings.examined_at"]
    assert "examined_at" in {c["name"] for c in inspect(eng).get_columns("screenings")}
    with eng.connect() as conn:
        assert conn.execute(text("SELECT examined_at FROM screenings")).scalar().startswith("2023-05-05")
    assert ensure_columns(eng) == []                                             # idempotent
