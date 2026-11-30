"""API tests for the adaptive intake: wiring into the clinical record and risk layer, roles, privacy, urgent alerts, provenance."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from tests.conftest import auth, make_doctor, png, register_patient, upload

URGENT = ("u_sudden_vision_loss", "u_flashes_curtain", "u_painful_red_eye", "u_recent_injury")
BASE = datetime(2024, 1, 15, tzinfo=timezone.utc)


def answers(**kw):
    return {"answers": [{"question_id": k, "status": "answered", "value": v} for k, v in kw.items()]}


def a(qid, value=None, status="answered", eye=None):
    d = {"question_id": qid, "status": status, "value": value}
    if eye:
        d["eye"] = eye
    return d


@pytest.fixture
def world(client, stub):
    d = make_doctor(client)
    p = register_patient(client)
    r = upload(client, d, p["patient_id"], right=png(seed=1))
    assert r.status_code == 201, r.text
    return client, stub, d, p, r.json()["id"]


def plan(c, tok, sid):
    r = c.get(f"/api/v1/screenings/{sid}/intake", headers=auth(tok))
    assert r.status_code == 200, r.text
    return r.json()


def post(c, tok, sid, body):
    return c.post(f"/api/v1/screenings/{sid}/intake/answers", json=body, headers=auth(tok))


def ids(items):
    return [i["question_id"] for i in items]


# ---------- the patient flow, end to end ----------

def test_patient_flow_urgent_first_then_core_and_answers_land_in_the_clinical_record_and_refresh_risk(world):
    c, stub, d, p, sid = world
    pl = plan(c, p["token"], sid)
    assert ids(pl["next"]) == list(URGENT) and pl["urgent"] is None
    pl = post(c, p["token"], sid, {"answers": [a(q, False) for q in URGENT]}).json()
    assert ids(pl["next"]) == ["diabetes"]
    r = post(c, p["token"], sid, {"answers": [a("diabetes", True), a("diabetes_duration_years", 12), a("hypertension", False)]})
    assert r.status_code == 200, r.text                                   # parent and follow-up in one request
    assert set(r.json()["changed_fields"]) == {"diabetes", "diabetes_duration_years", "hypertension"}
    clin = c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json()
    assert clin["diabetes"] is True and clin["diabetes_duration_years"] == 12 and clin["hypertension"] is False
    risk = c.get(f"/api/v1/screenings/{sid}/risk", headers=auth(d)).json()
    assert risk["trigger"] == "intake_updated"                            # the risk layer re-ran on the new facts
    assert risk["clinical_status"] == "incomplete"


def test_the_plan_and_the_risk_layer_report_the_same_missing_fields(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a(q, False) for q in URGENT] + [a("diabetes", True), a("hypertension", False)]})
    pl = plan(c, d, sid)
    risk = c.get(f"/api/v1/screenings/{sid}/risk", headers=auth(d)).json()
    risk_missing = {g["field"] for g in risk["data_gaps"] if g.get("field")}
    assert set(pl["risk_gaps"]) == risk_missing


def test_not_sure_keeps_the_field_empty_and_the_gap_visible(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a(q, False) for q in URGENT]})
    r = post(c, p["token"], sid, {"answers": [a("hypertension", status="unknown")]})
    assert r.status_code == 200 and "hypertension" not in ids(r.json()["next"])
    assert "hypertension" in r.json()["risk_gaps"]
    clin = c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json()
    assert clin is None or clin["hypertension"] is None


def test_the_whole_questionnaire_can_be_completed_by_patient_then_doctor(world):
    c, stub, d, p, sid = world
    body = [a(q, False) for q in URGENT] + [a(k, False) for k in ("diabetes", "hypertension", "blurred_vision", "floaters", "visual_field_loss",
            "visual_distortion", "eye_pain", "family_history_glaucoma", "family_history_diabetic_retinopathy", "family_history_amd", "previous_eye_surgery")]
    body.append(a("previous_eye_condition", "none"))
    pl = post(c, p["token"], sid, {"answers": body}).json()
    assert pl["complete_for_role"] and not pl["complete"] and pl["awaiting_other_role"] == 6
    meas = [a("va", 1.0, eye=e) for e in ("right", "left")] + [a("iop", 15.0, eye=e) for e in ("right", "left")] + [a("cdr", 0.3, eye=e) for e in ("right", "left")]
    pl = post(c, d, sid, {"answers": meas}).json()
    assert pl["risk_gaps"] == [] and pl["progress"]["percent"] >= 90
    risk = c.get(f"/api/v1/screenings/{sid}/risk", headers=auth(d)).json()
    assert risk["clinical_status"] == "complete"


# ---------- roles and validation ----------

def test_a_patient_cannot_enter_measurements_but_a_doctor_can(world):
    c, stub, d, p, sid = world
    assert post(c, p["token"], sid, {"answers": [a("iop", 15.0, eye="right")]}).status_code == 403
    r = post(c, d, sid, {"answers": [a("iop", 23.0, eye="right")]})
    assert r.status_code == 200
    assert c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json()["iop_od"] == 23.0


@pytest.mark.parametrize("answer,code", [
    (a("diabetes", "yes"), 422), (a("nope", True), 422), (a("iop", 15.0), 422),                    # per-eye question without an eye
    (a("diabetes", True, eye="right"), 422), (a("diabetes_duration_years", 5), 409),               # follow-up before its parent
    (a("u_recent_injury", status="unknown"), 422),                                                  # the urgent screen cannot be skipped
    (a("hypertension", True, status="unknown"), 422),
])
def test_bad_answers_are_rejected_with_the_right_status(world, answer, code):
    c, stub, d, p, sid = world
    assert post(c, d, sid, {"answers": [answer]}).status_code == code


def test_a_rejected_batch_writes_nothing(world):
    c, stub, d, p, sid = world
    r = post(c, d, sid, {"answers": [a("diabetes", True), a("hypertension", "maybe")]})
    assert r.status_code == 422
    assert c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json() is None
    assert c.get(f"/api/v1/screenings/{sid}/intake/answers", headers=auth(d)).json() == []


def test_changing_diabetes_to_no_clears_the_duration_instead_of_failing(world):
    c, stub, d, p, sid = world
    post(c, d, sid, {"answers": [a("diabetes", True), a("diabetes_duration_years", 8)]})
    r = post(c, d, sid, {"answers": [a("diabetes", False)]})
    assert r.status_code == 200
    clin = c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json()
    assert clin["diabetes"] is False and clin["diabetes_duration_years"] is None


def test_an_existing_clinical_record_is_respected_and_not_asked_again(world):
    c, stub, d, p, sid = world
    assert c.post(f"/api/v1/screenings/{sid}/clinical", json={"diabetes": False}, headers=auth(d)).status_code == 200
    pl = plan(c, d, sid)
    item = next(i for i in pl["items"] if i["question_id"] == "diabetes")
    assert item["state"] == "answered" and item["source"] == "record"


# ---------- image awareness and the privacy rule ----------

def test_a_doctor_gets_the_image_aware_plan(world):
    c, stub, d, p, sid = world                            # stub: risk 0.9, flags DR
    pl = plan(c, d, sid)
    core = [i for i in pl["items"] if i["stage"] == "core"]
    assert core[0]["question_id"] == "diabetes" and core[0]["boosted"] and "Diabetic Retinopathy" in core[0]["image_reason"]
    assert "last_diabetic_eye_check" in ids(pl["items"])


def test_a_patient_does_not_learn_what_the_model_saw_when_ai_results_are_hidden(world):
    c, stub, d, p, sid = world
    pl = plan(c, p["token"], sid)
    assert not any(i["boosted"] or i["image_reason"] for i in pl["items"])
    assert "last_diabetic_eye_check" not in ids(pl["items"]) and "prior_laser_or_injection" not in ids(pl["items"])
    blob = json.dumps(pl).lower()
    assert "the model" not in blob and "flagged" not in blob and "asked because" not in blob


def test_when_policy_lets_patients_see_ai_results_their_plan_is_image_aware_too(make_client, stub):
    c = make_client(patient_can_see_ai_results=True)
    d, p = make_doctor(c), register_patient(c)
    sid = upload(c, d, p["patient_id"], right=png(seed=1)).json()["id"]
    assert any(i["boosted"] for i in plan(c, p["token"], sid)["items"])


def test_a_flagged_finding_never_removes_a_risk_question(client, stub):
    d, p = make_doctor(client), register_patient(client)
    stub.flagged, stub.risk = [], 0.01
    s1 = upload(client, d, p["patient_id"], right=png(seed=1)).json()["id"]
    stub.flagged, stub.risk = ["ODC", "DR"], 0.95
    s2 = upload(client, d, p["patient_id"], right=png(seed=2)).json()["id"]
    required = lambda sid: sorted((i["question_id"], i["eye"]) for i in plan(client, d, sid)["items"] if i["required_by_risk"] and i["question_id"] != "diabetes_duration_years")
    assert required(s1) == required(s2)


# ---------- urgent screen ----------

def test_an_urgent_yes_alerts_the_patient_at_once_and_reaches_the_doctor_until_acknowledged(world):
    c, stub, d, p, sid = world
    pl = post(c, p["token"], sid, {"answers": [a("u_flashes_curtain", True), a("u_sudden_vision_loss", False), a("u_painful_red_eye", False), a("u_recent_injury", False)]}).json()
    assert pl["urgent"]["active"] and "today" in pl["urgent"]["advice"] and pl["urgent"]["acknowledged"] is None     # patients never see ack state
    lst = c.get("/api/v1/intake/urgent", headers=auth(d)).json()
    assert [x["screening_id"] for x in lst] == [sid] and "flashes" in lst[0]["flags"][0]
    assert plan(c, d, sid)["urgent"]["acknowledged"] is False
    ack = c.post(f"/api/v1/screenings/{sid}/intake/urgent/acknowledge", json={"comment": "Called the patient."}, headers=auth(d))
    assert ack.status_code == 200 and ack.json()["urgent"]["acknowledged"] is True
    assert c.get("/api/v1/intake/urgent", headers=auth(d)).json() == []
    assert len(c.get("/api/v1/intake/urgent?include_acknowledged=true", headers=auth(d)).json()) == 1
    post(c, p["token"], sid, {"answers": [a("u_recent_injury", True)]})                                   # a newer urgent answer re-opens it
    assert len(c.get("/api/v1/intake/urgent", headers=auth(d)).json()) == 1


def test_the_urgent_flag_does_not_change_the_risk_tier(world):
    c, stub, d, p, sid = world
    before = c.get(f"/api/v1/screenings/{sid}/risk", headers=auth(d)).json()["tier"]
    post(c, p["token"], sid, {"answers": [a(q, q == "u_sudden_vision_loss") for q in URGENT]})
    assert c.get(f"/api/v1/screenings/{sid}/risk", headers=auth(d)).json()["tier"] == before


def test_only_doctors_can_list_or_acknowledge_urgent_cases(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a("u_recent_injury", True)]})
    assert c.get("/api/v1/intake/urgent", headers=auth(p["token"])).status_code == 403
    assert c.post(f"/api/v1/screenings/{sid}/intake/urgent/acknowledge", json={}, headers=auth(p["token"])).status_code == 403
    assert post(c, p["token"], sid, {"answers": [a("u_recent_injury", False)]}).status_code == 200      # retracted: the doctor must still be able to see it
    assert c.post(f"/api/v1/screenings/{sid}/intake/urgent/acknowledge", json={}, headers=auth(d)).status_code == 200
    clean = upload(c, d, p["patient_id"], right=png(seed=5)).json()["id"]                              # a screening that never had a warning symptom
    assert c.post(f"/api/v1/screenings/{clean}/intake/urgent/acknowledge", json={}, headers=auth(d)).status_code == 409


# ---------- provenance, access, audit ----------

def test_answers_are_append_only_with_who_when_role_reason_and_rules_hash(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a(q, False) for q in URGENT]})
    post(c, p["token"], sid, {"answers": [a("hypertension", True)]})
    post(c, d, sid, {"answers": [a("hypertension", False)]})
    h = c.get(f"/api/v1/screenings/{sid}/intake/answers", headers=auth(d)).json()
    hyp = [r for r in h if r["question_id"] == "hypertension"]
    assert [r["value"] for r in hyp] == [False, True] and [r["is_current"] for r in hyp] == [True, False]
    assert [r["answered_role"] for r in hyp] == ["doctor", "patient"] and all(len(r["rules_sha256"]) == 64 for r in h)
    assert hyp[1]["asked_reason"] and hyp[0]["answered_by_name"] == "Dr. Test"
    assert c.get(f"/api/v1/screenings/{sid}/intake/answers", headers=auth(p["token"])).status_code == 403


def test_other_patients_and_anonymous_users_cannot_touch_a_screening(world):
    c, stub, d, p, sid = world
    other = register_patient(c, "other@clinic.org", "Other P")
    assert c.get(f"/api/v1/screenings/{sid}/intake", headers=auth(other["token"])).status_code == 404
    assert post(c, other["token"], sid, answers(diabetes=True)).status_code == 404
    assert c.get(f"/api/v1/screenings/{sid}/intake").status_code == 401


def test_intake_is_audited(world):
    from sqlalchemy import select
    from app.core.audit import AuditLog
    c, stub, d, p, sid = world
    plan(c, p["token"], sid)
    post(c, p["token"], sid, {"answers": [a("u_recent_injury", True)]})
    with c.app.state.session_factory() as db:
        actions = {r.action for r in db.scalars(select(AuditLog))}
    assert {"intake.view", "intake.answer", "intake.urgent_flag"} <= actions


def test_rules_endpoint_is_hidden_from_patients(world):
    c, stub, d, p, sid = world
    assert c.get("/api/v1/intake/rules", headers=auth(p["token"])).status_code == 403
    r = c.get("/api/v1/intake/rules", headers=auth(d)).json()
    assert r["rules_version"] == "intake-v1" and len(r["rules_sha256"]) == 64


# ---------- cross-layer: intake -> clinical record -> trends ----------

def test_measurements_entered_through_intake_feed_the_trend_module(client, stub):
    d, p = make_doctor(client), register_patient(client)
    for i, iop in enumerate((15.0, 21.0)):
        day = (BASE + timedelta(days=90 * i)).date().isoformat()
        r = client.post(f"/api/v1/patients/{p['patient_id']}/screenings", files={"right_image": ("r.png", png(seed=i + 1), "image/png")},
                        data={"examined_at": day}, headers=auth(d))
        assert r.status_code == 201, r.text
        assert post(client, d, r.json()["id"], {"answers": [a("iop", iop, eye="right")]}).status_code == 200
    t = client.get(f"/api/v1/patients/{p['patient_id']}/trends", headers=auth(d)).json()
    iop = t["eyes"]["right"]["signals"]["iop"]
    assert iop["n_points"] == 2 and iop["state"] == "worsening"


# ---------- stopping part-way and resuming ("Do this later") ----------

def test_a_partly_finished_questionnaire_resumes_where_it_stopped_and_nothing_is_defaulted(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a(q, False) for q in URGENT]})
    before = plan(c, p["token"], sid)
    mine = [i for i in before["items"] if i["can_answer"]]
    assert sum(i["state"] != "pending" for i in mine) == 4                       # only the safety screen is done
    post(c, p["token"], sid, {"answers": [a("diabetes", False)]})                # the patient answers one question, then leaves
    after = plan(c, p["token"], sid)                                              # ...and comes back later
    assert ids(after["next"]) == ["hypertension"]                                 # continues, does not repeat or restart
    assert sum(i["state"] != "pending" for i in after["items"] if i["can_answer"]) == 5
    clin = c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json()
    assert clin["diabetes"] is False and clin["hypertension"] is None and clin["blurred_vision"] is None   # unanswered stays unrecorded
    risk = c.get(f"/api/v1/screenings/{sid}/risk", headers=auth(d)).json()
    assert risk["clinical_status"] == "incomplete" and any(g.get("field") == "hypertension" for g in risk["data_gaps"])   # risk still shows the gap


def test_leaving_the_safety_screen_unanswered_keeps_it_first(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a("u_recent_injury", False)]})         # answers only one of the four, then stops
    assert ids(plan(c, p["token"], sid)["next"]) == ["u_sudden_vision_loss", "u_flashes_curtain", "u_painful_red_eye"]


# ---------- one question at a time: the way the screen drives it ----------

def test_answering_one_question_at_a_time_walks_the_whole_flow_and_matches_a_batch(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a(q, False) for q in URGENT]})
    seen = []
    for _ in range(40):
        nxt = plan(c, p["token"], sid)["next"]
        if not nxt:
            break
        assert len(nxt) == 1
        item = nxt[0]
        seen.append(item["question_id"])
        val = {"bool": item["question_id"] == "diabetes", "int": 7, "choice": (item["options"] or [{"value": None}])[0]["value"]}[item["type"]]
        assert post(c, p["token"], sid, {"answers": [a(item["question_id"], val)]}).status_code == 200
    assert seen[:2] == ["diabetes", "diabetes_duration_years"] and "symptom_onset" not in seen        # follow-up appeared; no symptom -> no onset question
    pl = plan(c, p["token"], sid)
    assert pl["complete_for_role"] and pl["progress"]["percent"] == 100 and pl["awaiting_other_role"] == 6
    clin = c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json()
    assert clin["diabetes"] is True and clin["diabetes_duration_years"] == 7 and clin["hypertension"] is False


# ---------- Back: changing an answer ----------

def test_going_back_and_changing_an_answer_to_not_sure_clears_it_and_shows_the_gap_again(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a(q, False) for q in URGENT]})
    post(c, p["token"], sid, {"answers": [a("hypertension", True)]})
    r = post(c, p["token"], sid, {"answers": [a("hypertension", status="unknown")]})
    assert r.status_code == 200 and "hypertension" in r.json()["risk_gaps"] and "hypertension" in r.json()["changed_fields"]
    assert c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json()["hypertension"] is None


def test_changing_diabetes_to_not_sure_also_clears_the_duration(world):
    c, stub, d, p, sid = world
    post(c, d, sid, {"answers": [a("diabetes", True), a("diabetes_duration_years", 9)]})
    assert post(c, d, sid, {"answers": [a("diabetes", status="unknown")]}).status_code == 200
    clin = c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json()
    assert clin["diabetes"] is None and clin["diabetes_duration_years"] is None
    assert "diabetes_duration_years" not in ids(plan(c, d, sid)["items"])                               # the follow-up disappears with its parent


def test_changing_a_parent_answer_changes_which_follow_ups_exist(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a(q, False) for q in URGENT]})
    post(c, p["token"], sid, {"answers": [a("blurred_vision", True)]})
    assert "symptom_onset" in ids(plan(c, p["token"], sid)["next"] + plan(c, p["token"], sid)["items"])
    post(c, p["token"], sid, {"answers": [a("blurred_vision", False)]})
    assert "symptom_onset" not in [i["question_id"] for i in plan(c, p["token"], sid)["items"] if i["state"] == "pending"]


def test_a_value_recorded_by_the_clinical_form_cannot_be_blanked_by_a_not_sure_in_the_wizard(world):
    c, stub, d, p, sid = world
    assert c.post(f"/api/v1/screenings/{sid}/clinical", json={"hypertension": True}, headers=auth(d)).status_code == 200
    r = post(c, p["token"], sid, {"answers": [a("hypertension", status="unknown")]})
    assert r.status_code == 409
    assert c.get(f"/api/v1/screenings/{sid}/clinical", headers=auth(d)).json()["hypertension"] is True


# ---------- safety alerts survive Back ----------

def test_an_urgent_yes_that_the_patient_later_changes_to_no_still_reaches_the_doctor(world):
    c, stub, d, p, sid = world
    post(c, p["token"], sid, {"answers": [a("u_flashes_curtain", True), a("u_sudden_vision_loss", False), a("u_painful_red_eye", False), a("u_recent_injury", False)]})
    pl = post(c, p["token"], sid, {"answers": [a("u_flashes_curtain", False)]}).json()              # the patient goes Back and changes it
    assert pl["urgent"] is None                                                                      # the patient's own screen reflects the current answers
    lst = c.get("/api/v1/intake/urgent", headers=auth(d)).json()
    assert [x["screening_id"] for x in lst] == [sid] and "later changed this answer to No" in lst[0]["flags"][0]
    dplan = plan(c, d, sid)
    assert dplan["urgent"]["active"] and dplan["urgent"]["acknowledged"] is False and dplan["urgent"]["note"]
    assert c.post(f"/api/v1/screenings/{sid}/intake/urgent/acknowledge", json={}, headers=auth(d)).status_code == 200
    assert c.get("/api/v1/intake/urgent", headers=auth(d)).json() == [] and plan(c, d, sid)["urgent"] is None


def test_the_urgent_questions_still_cannot_be_skipped_one_at_a_time(world):
    c, stub, d, p, sid = world
    assert post(c, p["token"], sid, {"answers": [a("u_sudden_vision_loss", status="unknown")]}).status_code == 422
    pl = post(c, p["token"], sid, {"answers": [a("u_sudden_vision_loss", False)]}).json()
    assert ids(pl["next"]) == ["u_flashes_curtain", "u_painful_red_eye", "u_recent_injury"]            # the rest of the safety screen is still pending, together


def test_resending_an_unchanged_answer_writes_nothing_and_does_not_reopen_an_acknowledged_alert(world):
    c, stub, d, p, sid = world
    body = {"answers": [a("u_flashes_curtain", True), a("u_sudden_vision_loss", False), a("u_painful_red_eye", False), a("u_recent_injury", False)]}
    post(c, p["token"], sid, body)
    c.post(f"/api/v1/screenings/{sid}/intake/urgent/acknowledge", json={}, headers=auth(d))
    rows = len(c.get(f"/api/v1/screenings/{sid}/intake/answers", headers=auth(d)).json())
    assert post(c, p["token"], sid, body).status_code == 200                                         # the same screen sent again after Back
    assert len(c.get(f"/api/v1/screenings/{sid}/intake/answers", headers=auth(d)).json()) == rows
    assert c.get("/api/v1/intake/urgent", headers=auth(d)).json() == []                              # still acknowledged
    post(c, p["token"], sid, {"answers": [a("u_recent_injury", True)]})                              # a genuinely new yes does re-open it
    assert len(c.get("/api/v1/intake/urgent", headers=auth(d)).json()) == 1
