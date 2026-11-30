"""Existing OphthaScreen behaviour is identical with and without the optional measurement model."""
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import StubEngine, StubGlaucoma, auth, make_doctor, make_settings, png, register_patient, upload

A = "/api/v1"
import re

VOLATILE = {"id", "created_at", "updated_at", "uploaded_at", "examined_at", "recorded_at", "ts"}
_HEX = re.compile(r"\b[0-9a-f]{32}\b")
_TS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)?")


def scrub(x):
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items() if k not in VOLATILE and not k.endswith("_id") and not k.endswith("_at") and k != "url"}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    if isinstance(x, str):
        return _TS.sub("<ts>", _HEX.sub("<id>", x))      # random ids / timestamps embedded in values
    return x


def scenario(tmp_path, with_glaucoma, tag):
    settings = make_settings(tmp_path / tag)
    app = create_app(settings, engine_loader=lambda s: StubEngine(), glaucoma_loader=(lambda s: StubGlaucoma()) if with_glaucoma else (lambda s: None))
    out = {}
    with TestClient(app) as c:
        pat = register_patient(c)
        d = make_doctor(c)
        s = upload(c, pat["token"], pat["patient_id"], right=png(seed=1), left=png(seed=2)).json()
        sid, pid = s["id"], pat["patient_id"]
        out["screening"] = c.get(f"{A}/screenings/{sid}", headers=auth(d)).json()
        out["intake"] = c.get(f"{A}/screenings/{sid}/intake", headers=auth(d)).json()
        out["risk0"] = c.get(f"{A}/screenings/{sid}/risk", headers=auth(d)).json()
        c.post(f"{A}/screenings/{sid}/clinical", json={"iop_od": 24.0, "cdr_od": 0.7, "family_history_glaucoma": True, "visual_field_loss": True}, headers=auth(d))
        out["risk1"] = c.get(f"{A}/screenings/{sid}/risk", headers=auth(d)).json()
        out["trends"] = c.get(f"{A}/patients/{pid}/trends", headers=auth(d)).json()
        out["queue"] = c.get(f"{A}/dashboard/queue", headers=auth(d)).json()
        out["patient_view"] = c.get(f"{A}/screenings/{sid}", headers=auth(pat["token"])).json()
        pred = s["images"][0]
        out["reanalyze_status"] = c.post(f"{A}/images/{pred['id']}/analyze", headers=auth(d)).status_code
    return scrub(out)


def test_everything_existing_is_identical_with_and_without_glaucoma_model(tmp_path):
    without = scenario(tmp_path, False, "a")
    with_g = scenario(tmp_path, True, "b")
    assert without.keys() == with_g.keys()
    for k in without:
        assert without[k] == with_g[k], f"{k} differs when the optional measurement model is present"


def test_clinical_inputs_change_general_risk_but_never_the_ai_measurement(gclient):
    """Replaces the old test_clinical_inputs_change_risk, which tested the removed glaucoma risk engine and used a vacuous
    `A and B or C` assertion. Every assertion below is a strict equality/inequality."""
    d = make_doctor(gclient)
    gclient.app.state.glaucoma_engine.vcdr = 0.62
    p = gclient.post(f"{A}/patients", json={"full_name": "R", "date_of_birth": "1950-01-01"}, headers=auth(d)).json()
    s = upload(gclient, d, p["id"], right=png(seed=1)).json()
    g0 = gclient.get(f"{A}/screenings/{s['id']}/glaucoma", headers=auth(d)).json()["eyes"]["right"]["current"]
    r0 = gclient.get(f"{A}/screenings/{s['id']}/risk", headers=auth(d)).json()
    assert gclient.post(f"{A}/screenings/{s['id']}/clinical", json={"iop_od": 26.0, "cdr_od": 0.75, "visual_field_loss": True}, headers=auth(d)).status_code in (200, 201)
    r1 = gclient.get(f"{A}/screenings/{s['id']}/risk", headers=auth(d)).json()
    g1 = gclient.get(f"{A}/screenings/{s['id']}/glaucoma", headers=auth(d)).json()["eyes"]["right"]
    assert r1["eyes"]["right"] != r0["eyes"]["right"]                       # existing general risk reacts to the clinical inputs
    for k in ("ai_vcdr", "ai_quality_status", "reasons", "features", "id"):
        assert g1["current"][k] == g0[k]                                    # the AI measurement does not
    assert g1["current"]["doctor_vcdr"] is None and g1["current"]["doctor_review_status"] == "pending"
    assert g1["clinical_record_cdr"] == 0.75                                # shown separately, never merged into either value
