from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.config import Settings
from app.core.deps import get_current_user, get_db, get_settings_dep, require_doctor
from app.modules.auth.models import User
from app.modules.intake import plan as P
from app.modules.intake import service
from app.modules.intake.schemas import AckIn, AnswerHistoryOut, AnswersIn, PlanOut, UrgentCaseOut
from app.modules.risk.serializers import can_see_risk
from app.modules.screenings.service import get_accessible_screening

router = APIRouter(tags=["intake"])


@router.get("/screenings/{screening_id}/intake", response_model=PlanOut)
def get_intake(screening_id: str, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db),
               settings: Settings = Depends(get_settings_dep)):
    """The next questions for this screening, chosen from what is already recorded, the role of the person asking and
    (for doctors, or when policy lets patients see AI results) what the image model found. Answers go to POST .../intake/answers."""
    s = get_accessible_screening(db, user, screening_id)
    audit(db, request, user.id, "intake.view", "screening", s.id)
    db.commit()
    return service.get_plan(db, s, user, settings)


@router.post("/screenings/{screening_id}/intake/answers", response_model=PlanOut)
def answer_intake(screening_id: str, body: AnswersIn, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db),
                  settings: Settings = Depends(get_settings_dep)):
    """Record one or more answers (answered / unknown / declined). Clinical answers are written to the clinical record and the
    risk assessment is refreshed exactly as for the clinical form. Returns the updated plan."""
    s = get_accessible_screening(db, user, screening_id)
    return service.submit_answers(db, s, user, request, settings, body)


@router.get("/screenings/{screening_id}/intake/answers", response_model=list[AnswerHistoryOut])
def intake_history(screening_id: str, request: Request, doctor: User = Depends(require_doctor), db: Session = Depends(get_db)):
    """Who answered what, when, in which role, and why the question was asked (doctors only; append-only)."""
    s = get_accessible_screening(db, doctor, screening_id)
    rows = service.history(db, s.id)
    names = {u.id: u.full_name for u in db.scalars(select(User).where(User.id.in_({r.answered_by for r in rows if r.answered_by})))} if rows else {}
    audit(db, request, doctor.id, "intake.history", "screening", s.id)
    db.commit()
    return [AnswerHistoryOut(id=r.id, question_id=r.question_id, eye=r.eye, status=r.status, value=r.value, asked_reason=r.asked_reason,
                             answered_by=r.answered_by, answered_by_name=names.get(r.answered_by), answered_role=r.answered_role,
                             rules_sha256=r.rules_sha256, created_at=r.created_at, is_current=r.is_current) for r in rows]


@router.post("/screenings/{screening_id}/intake/urgent/acknowledge", response_model=PlanOut)
def acknowledge_urgent(screening_id: str, body: AckIn, request: Request, doctor: User = Depends(require_doctor), db: Session = Depends(get_db),
                       settings: Settings = Depends(get_settings_dep)):
    """A doctor confirms they have seen the patient's urgent warning-symptom answers. Append-only; a newer urgent answer re-opens the alert."""
    s = get_accessible_screening(db, doctor, screening_id)
    return service.acknowledge_urgent(db, s, doctor, request, settings, body.comment)


@router.get("/intake/urgent", response_model=list[UrgentCaseOut])
def urgent_cases(include_acknowledged: bool = Query(False), doctor: User = Depends(require_doctor), db: Session = Depends(get_db)):
    """Screenings where the patient reported an urgent warning symptom and no doctor has acknowledged it yet."""
    return service.urgent_cases(db, include_acknowledged)


@router.get("/intake/rules")
def intake_rules(user: User = Depends(get_current_user), settings: Settings = Depends(get_settings_dep)):
    """The question rules in force and their SHA-256 (doctors; patients only if policy lets them see AI results)."""
    if not can_see_risk(user, settings):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not available to patients")
    r = P.default_rules()
    return {"rules_version": r.version, "rules_sha256": r.sha256, "rules": r.data}
