"""Unit tests for the pure adaptive-question planner. No database, no model, no network.
The most important tests here are the ALIGNMENT ones: the planner must agree with the risk layer about what is missing,
and the image must never be able to remove a question the risk layer scores."""
import json
import random
from dataclasses import replace

import pytest

from app.modules.intake import plan as P
from app.modules.risk import assess as R
from app.modules.risk.schemas import CLINICAL_FIELDS

RULES = P.default_rules()
PATIENT_FIELDS = [f for f in CLINICAL_FIELDS if not f.startswith(("va_", "iop_", "cdr_"))]
EYE_DR = {"right": P.EyeCtx(True, "I2", False, ("DR",)), "left": P.EyeCtx(True, "I0", False, ())}


def plan(role="patient", recorded=None, answers=None, eyes=None, age=60):
    return P.build_plan(P.PlanInput(role=role, age=age, recorded=recorded or {}, answers=answers or {}, eyes=eyes or {}), RULES)


def ids(items):
    return [(i.question_id, i.eye) for i in items]


URGENT_NO = {(q, None): P.Answer("answered", False) for q in ("u_sudden_vision_loss", "u_flashes_curtain", "u_painful_red_eye", "u_recent_injury")}


# ---------- rules ----------

def test_shipped_rules_load_and_are_marked_as_needing_clinician_review():
    assert RULES.version == "intake-v1" and len(RULES.sha256) == 64
    assert "CLINICIAN" in RULES.data["status"]


def _mutated(fn, tmp_path):
    data = json.loads(P.RULES_PATH.read_text())
    fn(data)
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(data))
    return p


def _q(d, qid):
    return next(q for q in d["questions"] if q["id"] == qid)


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d["questions"].remove(_q(d, "hypertension")), "no question records it"),                                     # a risk input with no question
    (lambda d: (_q(d, "hypertension").pop("always"), _q(d, "hypertension").update(ask_when={"fact": "diabetes", "op": "true"})), "must always be asked"),
    (lambda d: _q(d, "iop").update(answerable_by="patient"), "doctor-only"),                                                  # measurements stay doctor-only
    (lambda d: _q(d, "u_recent_injury").update(unknown_allowed=True), "cannot be skipped"),                                  # urgent screen cannot be skipped
    (lambda d: _q(d, "u_recent_injury").update(boost_when=[{"when": {"image": "any_eye", "band_in": ["I2"]}, "boost": 5, "evidence": "heuristic"}]), "never reordered"),
    (lambda d: _q(d, "glaucoma_drops").update(ask_when={"image": "any_eye", "flagged_any": ["NOT_A_CODE"]}), "unknown RFMiD code"),
    (lambda d: _q(d, "glaucoma_drops").update(ask_when={"fact": "no_such_fact", "op": "true"}), "unknown fact"),
    (lambda d: _q(d, "glaucoma_drops").update(always=True), "exactly one of"),
    (lambda d: d["questions"].append(dict(_q(d, "hypertension"), id="dup")), "asked by two questions"),
    (lambda d: _q(d, "diabetes_duration_years").update(ask_when={"fact": "hypertension", "op": "true"}), "exactly when diabetes is Yes"),
    (lambda d: d["questions"].append(dict(id="x", text="t", stage="core", store="clinical", field="not_a_field", type="bool",
                                          answerable_by="patient", priority=1, always=True, evidence="heuristic")), "not a clinical record field"),
    (lambda d: d.update(page_size=0), "page_size"),
])
def test_bad_rules_fail_loudly_at_load_time(mutate, msg, tmp_path):
    with pytest.raises(P.RulesError, match=msg):
        P.load_rules(_mutated(mutate, tmp_path))


# ---------- ordering and branching ----------

def test_urgent_screen_comes_first_and_alone():
    p = plan()
    assert [i.stage for i in p.next] == ["urgent"] * 4
    assert all(i.reason == "Asked first for your safety." for i in p.next)


def test_after_the_urgent_screen_the_patient_gets_one_question_at_a_time_and_never_doctor_only_ones():
    p = plan(answers=URGENT_NO)
    assert [i.question_id for i in p.next] == ["diabetes"]                                          # page_size = 1
    assert not any(i.answerable_by == "doctor" for i in p.next)
    assert all(not i.can_answer for i in p.items if i.answerable_by == "doctor")


def test_the_four_safety_questions_stay_on_one_screen_whatever_the_page_size():
    assert RULES.data["page_size"] == 1
    assert [i.question_id for i in plan().next] == ["u_sudden_vision_loss", "u_flashes_curtain", "u_painful_red_eye", "u_recent_injury"]
    partial = {("u_sudden_vision_loss", None): P.Answer("answered", False)}
    assert len(plan(answers=partial).next) == 3                                                       # whatever is still unanswered, all together


def test_a_follow_up_is_the_very_next_question_after_its_parent():
    nxt = plan(recorded={"diabetes": True}, answers=URGENT_NO).next
    assert [i.question_id for i in nxt] == ["diabetes_duration_years"]
    nxt = plan("doctor", recorded={"diabetes": True}, answers=URGENT_NO, eyes=EYE_DR).next                # even when the image has reordered the block
    assert [i.question_id for i in nxt] == ["diabetes_duration_years"]


def test_both_eyes_of_a_measurement_are_one_screen_for_the_doctor():
    rec = {f: (False if f != "previous_eye_condition" else "none") for f in PATIENT_FIELDS if f != "diabetes_duration_years"}
    p = plan("doctor", recorded=rec, answers=URGENT_NO)
    assert [(i.question_id, i.eye) for i in p.next] == [("va", "right"), ("va", "left")]
    left_odc = {"right": P.EyeCtx(True, "I0", False, ()), "left": P.EyeCtx(True, "I2", False, ("ODC",))}
    assert {i.question_id for i in plan("doctor", recorded=rec, answers=URGENT_NO, eyes=left_odc).next} == {"iop"}     # image moved IOP first, still both eyes


def test_progress_counts_only_what_this_person_can_answer_so_a_patient_can_reach_100_percent():
    rec = {f: (False if f != "previous_eye_condition" else "none") for f in PATIENT_FIELDS if f != "diabetes_duration_years"}
    pat, doc = plan(recorded=rec, answers=URGENT_NO), plan("doctor", recorded=rec, answers=URGENT_NO)
    assert pat.progress["percent"] == 100 and pat.progress["total"] == 16 and pat.awaiting_other_role == 6
    assert doc.progress["total"] == 22 and doc.progress["percent"] == 73


def test_a_larger_page_size_is_counted_in_questions_not_rows():
    data = json.loads(P.RULES_PATH.read_text())
    data["page_size"] = 2
    rules = P.IntakeRules(data=data, sha256="x")
    rec = {f: (False if f != "previous_eye_condition" else "none") for f in PATIENT_FIELDS if f != "diabetes_duration_years"}
    nxt = P.build_plan(P.PlanInput(role="doctor", age=60, recorded=rec, answers=URGENT_NO), rules).next
    assert [(i.question_id, i.eye) for i in nxt] == [("va", "right"), ("va", "left"), ("iop", "right"), ("iop", "left")]


def test_follow_up_appears_only_when_its_parent_says_so():
    assert "diabetes_duration_years" not in [i.question_id for i in plan(answers=URGENT_NO).items]
    yes = plan(recorded={"diabetes": True}, answers=URGENT_NO)
    dur = next(i for i in yes.items if i.question_id == "diabetes_duration_years")
    assert dur.state == "pending" and "diabetes" in dur.reason.lower()
    no = plan(recorded={"diabetes": False}, answers=URGENT_NO)
    assert "diabetes_duration_years" not in [i.question_id for i in no.items]


def test_context_questions_follow_the_patients_own_symptoms():
    assert "symptom_onset" not in [i.question_id for i in plan(answers=URGENT_NO).items]
    p = plan(recorded={"blurred_vision": True}, answers=URGENT_NO)
    assert {"symptom_onset", "symptom_eye"} <= {i.question_id for i in p.items}


def test_finished_patient_is_told_what_only_a_doctor_can_still_do():
    rec = {f: (False if f not in ("previous_eye_condition",) else "none") for f in PATIENT_FIELDS if f != "diabetes_duration_years"}
    p = plan(recorded=rec, answers=URGENT_NO)
    assert p.complete_for_role and not p.complete and p.awaiting_other_role == 6 and p.next == []


# ---------- the image: reorders and adds, never removes ----------

def test_flagged_dr_moves_the_diabetes_block_to_the_front_and_says_why():
    p = plan("doctor", answers=URGENT_NO, eyes=EYE_DR)
    core = [i for i in p.items if i.stage == "core"]
    assert [i.question_id for i in core[:3]] == ["diabetes", "hypertension", "family_history_diabetic_retinopathy"]
    assert "Diabetic Retinopathy" in core[0].image_reason and "right eye" in core[0].image_reason and core[0].boosted


def test_the_image_can_never_remove_a_question_the_risk_layer_scores():
    """Same person, five very different images: the set of risk-relevant questions must be identical."""
    contexts = [{}, {"right": P.EyeCtx(True, "I0", False, ()), "left": P.EyeCtx(True, "I0", False, ())}, EYE_DR,
                {"right": P.EyeCtx(True, "I2", True, ("ODC", "ODP")), "left": P.EyeCtx(False)},
                {"right": P.EyeCtx(True, "I1", True, ("ARMD", "CSR")), "left": P.EyeCtx(True, "I2", False, ("BRVO",))}]
    base = {tuple(sorted(ids([i for i in plan("doctor", eyes=e).items if i.required_by_risk and i.question_id != "diabetes_duration_years"]))) for e in contexts}
    assert len(base) == 1


def test_a_normal_image_does_not_reduce_or_hide_the_symptom_questions():
    normal = {"right": P.EyeCtx(True, "I0", False, ()), "left": P.EyeCtx(True, "I0", False, ())}
    p = plan(answers=URGENT_NO, eyes=normal)
    assert {"blurred_vision", "floaters", "visual_field_loss", "visual_distortion", "eye_pain"} <= {i.question_id for i in p.items}


def test_the_image_adds_history_questions_only_when_its_finding_is_relevant():
    assert "glaucoma_drops" not in [i.question_id for i in plan("doctor", eyes=EYE_DR).items]
    odc = {"right": P.EyeCtx(True, "I2", False, ("ODC",)), "left": P.EyeCtx(True, "I0", False, ())}
    item = next(i for i in plan("doctor", eyes=odc).items if i.question_id == "glaucoma_drops")
    assert "Optic Disc Cupping" in item.image_reason and "ODC" not in item.image_reason


def test_a_disc_finding_in_one_eye_moves_only_that_eyes_measurements_up():
    left_odc = {"right": P.EyeCtx(True, "I0", False, ()), "left": P.EyeCtx(True, "I2", False, ("ODC",))}
    iop = [i for i in plan("doctor", eyes=left_odc).items if i.question_id == "iop"]
    assert [i.eye for i in iop] == ["left", "right"] and iop[0].boosted and not iop[1].boosted


def test_an_unassessed_image_triggers_nothing():
    p = plan("doctor", eyes={"right": P.EyeCtx(False, None, None, ("DR",))})
    assert not any(i.boosted for i in p.items)


def test_the_persons_own_answer_is_the_stated_reason_not_the_image():
    eyes = {"right": P.EyeCtx(True, "I2", False, ("DR",)), "left": P.EyeCtx(True, "I0", False, ())}
    p = plan("doctor", recorded={"diabetes": True}, eyes=eyes)
    chk = next(i for i in p.items if i.question_id == "last_diabetic_eye_check")
    assert "diabetes" in chk.reason and chk.image_reason is None


# ---------- 'not sure' ----------

def test_not_sure_is_recorded_but_the_field_stays_empty_so_the_risk_layer_still_sees_the_gap():
    p = plan(answers={**URGENT_NO, ("hypertension", None): P.Answer("unknown")})
    item = next(i for i in p.items if i.question_id == "hypertension")
    assert item.state == "unknown" and "hypertension" in p.risk_gaps and "hypertension" not in [i.question_id for i in p.next]


def test_an_existing_record_counts_as_answered_so_nobody_is_asked_twice():
    p = plan(recorded={"diabetes": False}, answers=URGENT_NO)
    d = next(i for i in p.items if i.question_id == "diabetes")
    assert d.state == "answered" and d.source == "record" and "diabetes" not in [i.question_id for i in p.next]


# ---------- urgent ----------

def test_a_yes_to_an_urgent_question_raises_the_flag_with_advice():
    p = plan(answers={**URGENT_NO, ("u_flashes_curtain", None): P.Answer("answered", True)})
    assert p.urgent["active"] and [f["question_id"] for f in p.urgent["flags"]] == ["u_flashes_curtain"] and "today" in p.urgent["advice"]
    assert plan(answers=URGENT_NO).urgent is None


# ---------- alignment with the risk layer ----------

def _clinical_input(rec: dict) -> R.ClinicalInput:
    return R.ClinicalInput(**{k: rec.get(k) for k in CLINICAL_FIELDS})


def test_planner_and_risk_layer_agree_on_what_is_missing_for_hundreds_of_random_records():
    rng = random.Random(7)
    rules = R.default_rules()
    for _ in range(300):
        rec = {}
        for f in CLINICAL_FIELDS:
            if rng.random() < 0.5:
                continue
            rec[f] = ({"diabetes_duration_years": rng.randint(0, 30), "previous_eye_condition": rng.choice(["none", "glaucoma", "other"]),
                       "va_od": 0.8, "va_os": 0.9, "iop_od": 15.0, "iop_os": 16.0, "cdr_od": 0.3, "cdr_os": 0.4}.get(f, rng.choice([True, False])))
        if rec.get("diabetes") is False:
            rec["diabetes_duration_years"] = None
        rec = {k: v for k, v in rec.items() if v is not None}
        ci = _clinical_input(rec)
        gaps, _status = R._data_gaps(ci, R._sources(ci, 60, rules), rules)
        risk_missing = {n.field for n in gaps} - {"age"}
        assert set(plan("doctor", recorded=rec).risk_gaps) == risk_missing, rec


def test_every_field_the_risk_layer_can_miss_has_a_question():
    covered = {i.field for i in plan("doctor", recorded={"diabetes": True}).items if i.field}
    assert P.risk_required_fields() | {"diabetes_duration_years"} <= covered


# ---------- answers ----------

@pytest.mark.parametrize("qid,eye,status,value,ok", [
    ("diabetes", None, "answered", True, True), ("diabetes", None, "answered", "yes", False), ("diabetes", None, "answered", 1, False),
    ("diabetes", None, "unknown", None, True), ("diabetes", None, "unknown", True, False), ("diabetes", None, "maybe", None, False),
    ("u_recent_injury", None, "unknown", None, False), ("u_recent_injury", None, "declined", None, False),
    ("previous_eye_condition", None, "answered", "glaucoma", True), ("previous_eye_condition", None, "answered", "gout", False),
    ("diabetes_duration_years", None, "answered", 12, True), ("diabetes_duration_years", None, "answered", 12.5, False),
    ("diabetes_duration_years", None, "answered", 81, False), ("diabetes_duration_years", None, "answered", True, False),
    ("iop", "right", "answered", 18.5, True), ("iop", "right", "answered", float("nan"), False), ("iop", "right", "answered", 0.5, False),
    ("cdr", "left", "answered", 1.2, False),
])
def test_answer_validation(qid, eye, status, value, ok):
    q, _ = P.find_question(RULES, qid, eye)
    if ok:
        P.check_answer(q, status, value)
    else:
        with pytest.raises(P.AnswerError):
            P.check_answer(q, status, value)


def test_eye_is_required_exactly_for_per_eye_questions():
    with pytest.raises(P.AnswerError):
        P.find_question(RULES, "iop", None)
    with pytest.raises(P.AnswerError):
        P.find_question(RULES, "diabetes", "right")
    with pytest.raises(P.AnswerError):
        P.find_question(RULES, "nope", None)
    assert P.find_question(RULES, "iop", "left")[1] == "iop_os"


def test_plan_is_pure_deterministic_and_json_serialisable():
    a = plan("doctor", answers=URGENT_NO, eyes=EYE_DR)
    b = plan("doctor", answers=URGENT_NO, eyes=EYE_DR)
    assert a.to_dict() == b.to_dict()
    json.dumps(a.to_dict())
    assert a.rules_sha256 == RULES.sha256
