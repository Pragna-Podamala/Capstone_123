"""Glue between the database and the pure question planner (plan.py).

Reads the clinical record, the stored intake answers and the stored image results; hands them to build_plan(); stores
answers. Clinical answers go through risk.service.save_clinical, the same path as the existing clinical form, so
validation, audit and the risk re-assessment are shared and the two layers cannot drift apart.
The ConvNeXt model is never run or modified here: only stored Prediction rows are read.
"""
from __future__ import annotations

from dataclasses import replace

from fastapi import HTTPException, Request, status
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.config import Settings
from app.modules.auth.models import Role, User
from app.modules.intake import plan as P
from app.modules.intake.models import IntakeAnswer, IntakeUrgentAck
from app.modules.intake.schemas import AnswersIn
from app.modules.patients.models import Patient
from app.modules.risk import service as risk_service
from app.modules.risk.schemas import CLINICAL_FIELDS, ClinicalIn
from app.modules.risk.serializers import can_see_risk
from app.modules.screenings.models import FundusImage, Prediction, Screening


def _role(user: User) -> str:
    return "doctor" if user.role == Role.DOCTOR else "patient"


def _urgent_ids(rules: P.IntakeRules) -> list[str]:
    return [q["id"] for q in rules.questions if q["stage"] == "urgent"]


# ---------- reading ----------

def current_answers(db: Session, screening_id: str) -> dict[tuple[str, str | None], IntakeAnswer]:
    rows = db.scalars(select(IntakeAnswer).where(IntakeAnswer.screening_id == screening_id, IntakeAnswer.is_current.is_(True))
                      .order_by(IntakeAnswer.created_at, IntakeAnswer.id)).all()
    return {(r.question_id, r.eye): r for r in rows}


def _eye_contexts(db: Session, screening_id: str) -> dict[str, P.EyeCtx]:
    """Current image of each eye: the band comes from the stored risk result (so it always matches the risk layer), the
    flagged diseases and uncertainty from the image's latest stored prediction."""
    risk = risk_service.current_risk(db, screening_id)
    risk_eyes = (risk.result or {}).get("eyes", {}) if risk else {}
    out: dict[str, P.EyeCtx] = {}
    imgs = db.scalars(select(FundusImage).where(FundusImage.screening_id == screening_id, FundusImage.is_current.is_(True))
                      .order_by(FundusImage.uploaded_at.desc(), FundusImage.id.desc())).all()
    for img in imgs:
        eye = img.eye.value
        if eye in out:
            continue
        pred = db.scalars(select(Prediction).where(Prediction.image_id == img.id)
                          .order_by(Prediction.created_at.desc(), Prediction.id.desc()).limit(1)).first()
        er = risk_eyes.get(eye, {})
        assessed = er.get("state") == "assessed" and pred is not None
        out[eye] = P.EyeCtx(assessed=assessed, band=er.get("image_band") if assessed else None,
                            needs_review=pred.needs_review if pred else None, flagged=tuple(pred.flagged_diseases or ()) if pred else ())
    return out


def load_input(db: Session, screening: Screening, user: User, settings: Settings) -> P.PlanInput:
    patient = db.get(Patient, screening.patient_id)
    rec = risk_service.get_clinical(db, screening.id)
    recorded = {f: getattr(rec, f) for f in CLINICAL_FIELDS} if rec else {}
    answers = {k: P.Answer(r.status, r.value) for k, r in current_answers(db, screening.id).items()}
    # Privacy rule: when AI results are hidden from patients, the image must not shape THEIR questions either, because a
    # question such as "have you had laser treatment?" would reveal what the model saw. Doctors always get the image-aware plan.
    eyes = _eye_contexts(db, screening.id) if can_see_risk(user, settings) else {}
    return P.PlanInput(role=_role(user), age=risk_service.age_on(patient.date_of_birth, screening.examined_at.date()),
                       recorded=recorded, answers=answers, eyes=eyes)


RETRACTED = " (the patient later changed this answer to No)"


def _urgent_yes_rows(db: Session, screening_id: str, rules: P.IntakeRules) -> list[IntakeAnswer]:
    """EVERY 'yes' ever recorded to an urgent question, including ones the patient later changed. A warning symptom that was
    reported must reach a doctor even if the patient goes Back and changes the answer; only a doctor's acknowledgement clears it."""
    rows = db.scalars(select(IntakeAnswer).where(IntakeAnswer.screening_id == screening_id, IntakeAnswer.question_id.in_(_urgent_ids(rules)),
                                                 IntakeAnswer.status == "answered").order_by(IntakeAnswer.created_at, IntakeAnswer.id)).all()
    return [r for r in rows if r.value is True]


def _acknowledged(db: Session, screening_id: str, rules: P.IntakeRules) -> bool:
    rows = _urgent_yes_rows(db, screening_id, rules)
    if not rows:
        return True
    latest = max(r.created_at for r in rows)
    last_ack = db.scalar(select(IntakeUrgentAck.created_at).where(IntakeUrgentAck.screening_id == screening_id)
                         .order_by(IntakeUrgentAck.created_at.desc()).limit(1))
    return last_ack is not None and last_ack >= latest


def _flag_texts(rules: P.IntakeRules, rows: list[IntakeAnswer], current: dict) -> list[str]:
    text = {q["id"]: q["text"] for q in rules.questions}
    out = []
    for qid in sorted({r.question_id for r in rows}):
        cur = current.get((qid, None))
        retracted = cur is not None and cur.status == "answered" and cur.value is False
        out.append(text[qid] + (RETRACTED if retracted else ""))
    return out


def get_plan(db: Session, screening: Screening, user: User, settings: Settings, changed_fields: list[str] | None = None) -> dict:
    rules = P.default_rules()
    plan = P.build_plan(load_input(db, screening, user, settings), rules).to_dict()
    plan["screening_id"] = screening.id
    plan["changed_fields"] = changed_fields or []
    if user.role == Role.DOCTOR:
        ack = _acknowledged(db, screening.id, rules)
        if plan["urgent"] is not None:
            plan["urgent"]["acknowledged"] = ack
        elif not ack:                                    # reported, then changed to No by the patient, and no doctor has seen it yet
            rows = _urgent_yes_rows(db, screening.id, rules)
            plan["urgent"] = {"active": True, "advice": rules.data["urgent"]["advice"], "evidence": rules.data["urgent"]["evidence"],
                              "flags": [{"question_id": q, "text": t} for q, t in zip(sorted({r.question_id for r in rows}), _flag_texts(rules, rows, current_answers(db, screening.id)))],
                              "acknowledged": False, "note": "The patient reported this and later changed the answer. It stays open until a doctor marks it as seen."}
    return plan


# ---------- writing ----------

def submit_answers(db: Session, screening: Screening, user: User, request: Request | None, settings: Settings, body: AnswersIn) -> dict:
    rules = P.default_rules()
    role = _role(user)
    base = load_input(db, screening, user, settings)
    recorded, answers = dict(base.recorded), dict(base.answers)
    payload: dict = {}
    rows: list[IntakeAnswer] = []
    new_urgent: list[str] = []
    seen: set[tuple[str, str | None]] = set()

    for a in body.answers:
        key = (a.question_id, a.eye)
        if key in seen:
            raise HTTPException(422, f"{a.question_id}: answered twice in one request")
        seen.add(key)
        try:
            q, fld = P.find_question(rules, a.question_id, a.eye)
            value = P.check_answer(q, a.status, a.value)
        except P.AnswerError as exc:
            raise HTTPException(422, str(exc))
        if q["answerable_by"] == "doctor" and role != "doctor":
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Visual acuity, IOP and cup-to-disc ratio can only be entered by a doctor")
        # relevance is judged on the state after the answers above, so a parent and its follow-up can arrive together
        plan = P.build_plan(replace(base, recorded=recorded, answers=answers), rules)
        item = next((it for it in plan.items if it.question_id == q["id"] and it.eye == a.eye), None)
        if item is None:
            raise HTTPException(status.HTTP_409_CONFLICT, f"{a.question_id}: this question does not apply right now")
        mine = answers.get(key)
        if mine is not None and mine.status == a.status and mine.value == value:
            continue                                   # unchanged (e.g. the screen was re-sent after Back): no new row, no re-opened alert
        given_here = mine is not None and mine.status == "answered"           # this intake gave the value (not the clinical form)
        if a.status != "answered" and item.state == "answered":
            if not given_here:
                raise HTTPException(status.HTTP_409_CONFLICT, f"{a.question_id}: already recorded elsewhere; send a new value to change it")
            if q["store"] == "clinical":                                       # the person went Back and is now unsure: clear it, never keep a stale value
                payload[fld] = None
                recorded[fld] = None
        elif q["store"] == "clinical" and a.status == "answered":
            payload[fld] = value
            recorded[fld] = value
        if fld == "diabetes" and (payload.get("diabetes") is False or (a.status != "answered" and given_here)) and recorded.get("diabetes_duration_years") is not None:
            payload["diabetes_duration_years"] = None              # no (or unknown) diabetes -> no duration (the clinical record rejects both)
            recorded["diabetes_duration_years"] = None
        answers[key] = P.Answer(a.status, value)
        why = item.reason + (f" {item.image_reason}" if item.image_reason else "")
        rows.append(IntakeAnswer(screening_id=screening.id, question_id=q["id"], eye=a.eye, status=a.status, value=value, asked_reason=why[:300],
                                 answered_by=user.id, answered_role=role, rules_sha256=rules.sha256))
        if q["stage"] == "urgent" and value is True:
            new_urgent.append(q["id"])

    changed: list[str] = []
    if payload:
        _, changed = risk_service.save_clinical(db, screening, ClinicalIn.model_validate(payload), user, request)
    for r in rows:
        db.execute(update(IntakeAnswer).where(IntakeAnswer.screening_id == screening.id, IntakeAnswer.question_id == r.question_id,
                                              IntakeAnswer.eye.is_(None) if r.eye is None else IntakeAnswer.eye == r.eye,
                                              IntakeAnswer.is_current.is_(True)).values(is_current=False))
        db.add(r)
    db.flush()
    audit(db, request, user.id, "intake.answer", "screening", screening.id,
          {"questions": [r.question_id for r in rows], "fields": changed, "rules_sha256": rules.sha256})
    if new_urgent:
        audit(db, request, user.id, "intake.urgent_flag", "screening", screening.id, {"questions": new_urgent})
    db.commit()
    risk_service.refresh_risk(db, screening.id, user.id, "intake_updated")          # never raises; same re-assessment as the clinical form
    db.commit()
    return get_plan(db, screening, user, settings, changed)


def acknowledge_urgent(db: Session, screening: Screening, doctor: User, request: Request | None, settings: Settings, comment: str | None) -> dict:
    rules = P.default_rules()
    if not _urgent_yes_rows(db, screening.id, rules):
        raise HTTPException(status.HTTP_409_CONFLICT, "No urgent warning-symptom answers to acknowledge")
    db.add(IntakeUrgentAck(screening_id=screening.id, doctor_id=doctor.id, comment=(comment or None)))
    db.flush()
    audit(db, request, doctor.id, "intake.urgent_ack", "screening", screening.id, {})
    db.commit()
    return get_plan(db, screening, doctor, settings)


def urgent_cases(db: Session, include_acknowledged: bool = False) -> list[dict]:
    rules = P.default_rules()
    rows = db.scalars(select(IntakeAnswer).where(IntakeAnswer.question_id.in_(_urgent_ids(rules)), IntakeAnswer.status == "answered")
                      .order_by(IntakeAnswer.created_at, IntakeAnswer.id)).all()
    by_screening: dict[str, list[IntakeAnswer]] = {}
    for r in rows:
        if r.value is True:
            by_screening.setdefault(r.screening_id, []).append(r)
    out = []
    for sid, rs in by_screening.items():
        ack = _acknowledged(db, sid, rules)
        if ack and not include_acknowledged:
            continue
        s = db.get(Screening, sid)
        p = db.get(Patient, s.patient_id)
        out.append(dict(screening_id=sid, patient_id=p.id, patient_name=p.full_name, medical_record_number=p.medical_record_number,
                        flags=_flag_texts(rules, rs, current_answers(db, sid)), reported_at=max(r.created_at for r in rs), acknowledged=ack))
    return sorted(out, key=lambda c: c["reported_at"], reverse=True)


def history(db: Session, screening_id: str) -> list[IntakeAnswer]:
    return list(db.scalars(select(IntakeAnswer).where(IntakeAnswer.screening_id == screening_id)
                           .order_by(IntakeAnswer.created_at.desc(), IntakeAnswer.id.desc())).all())
