from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.config import Settings
from app.core.database import utcnow
from app.core.deps import get_current_user, get_db, get_settings_dep, require_doctor
from app.modules.auth.models import User
from app.modules.patients.service import get_accessible_patient
from app.modules.risk.serializers import can_see_risk
from app.modules.trends import service
from app.modules.trends.assess import default_rules
from app.modules.trends.models import TrendReview
from app.modules.trends.schemas import AgreementOut, TrendOut, TrendReviewIn, TrendReviewOut

router = APIRouter(tags=["trends"])


@router.get("/patients/{patient_id}/trends", response_model=TrendOut)
def patient_trends(patient_id: str, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db),
                   settings: Settings = Depends(get_settings_dep)):
    """Per-eye and overall trend (improving / stable / worsening / mixed / inconclusive / insufficient_data) from the
    patient's repeated visits: image-model score, IOP, cup-to-disc ratio and visual acuity, judged against measurement noise.
    Same visibility as other AI-derived results (doctors always; patients only if OPH_PATIENT_CAN_SEE_AI_RESULTS)."""
    patient = get_accessible_patient(db, user, patient_id)
    if not can_see_risk(user, settings):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Trend analysis is not available to patients")
    a = service.compute_trends(db, patient.id)
    audit(db, request, user.id, "trends.view", "patient", patient.id, {"direction": a.direction, "rules_sha256": a.rules_sha256})
    db.commit()
    return TrendOut.model_validate({**a.to_dict(), "patient_id": patient.id, "computed_at": utcnow()})


@router.get("/trends/rules")
def trend_rules(user: User = Depends(get_current_user), settings: Settings = Depends(get_settings_dep)):
    """The rules in force (thresholds, evidence status, decision parameters) and their SHA-256."""
    if not can_see_risk(user, settings):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Not available to patients")
    r = default_rules()
    return {"rules_version": r.version, "rules_sha256": r.sha256, "rules": r.data}


@router.post("/patients/{patient_id}/trends/reviews", response_model=TrendReviewOut, status_code=status.HTTP_201_CREATED)
def review_trend(patient_id: str, body: TrendReviewIn, request: Request, doctor: User = Depends(require_doctor), db: Session = Depends(get_db)):
    """Record the doctor's own judgement of the trend. The system's direction is recomputed server-side at this moment and
    stored beside it, so agreement can be measured honestly. Append-only."""
    patient = get_accessible_patient(db, doctor, patient_id)
    a = service.compute_trends(db, patient.id)
    system_dir, n_visits, last = service.system_direction_for(a, body.scope)
    row = TrendReview(patient_id=patient.id, scope=body.scope, doctor_id=doctor.id, system_direction=system_dir,
                      doctor_direction=body.doctor_direction, comment=(body.comment or None), rules_sha256=a.rules_sha256,
                      n_visits=n_visits, last_examined_at=datetime.fromisoformat(last) if last else None)
    db.add(row)
    db.flush()
    audit(db, request, doctor.id, "trends.review", "patient", patient.id,
          {"scope": body.scope, "system": system_dir, "doctor": body.doctor_direction, "review_id": row.id})
    db.commit()
    return _review_out(row, doctor.full_name)


@router.get("/patients/{patient_id}/trends/reviews", response_model=list[TrendReviewOut])
def list_trend_reviews(patient_id: str, doctor: User = Depends(require_doctor), db: Session = Depends(get_db)):
    patient = get_accessible_patient(db, doctor, patient_id)
    rows = db.scalars(select(TrendReview).where(TrendReview.patient_id == patient.id)
                      .order_by(TrendReview.created_at.desc(), TrendReview.id.desc())).all()
    names = {u.id: u.full_name for u in db.scalars(select(User).where(User.id.in_({r.doctor_id for r in rows if r.doctor_id})))} if rows else {}
    return [_review_out(r, names.get(r.doctor_id)) for r in rows]


@router.get("/trends/agreement", response_model=AgreementOut)
def trend_agreement(doctor: User = Depends(require_doctor), db: Session = Depends(get_db)):
    """How often the system's direction matches the doctors' own judgement (raw agreement and Cohen's kappa)."""
    return AgreementOut(**service.agreement_summary(db))


def _review_out(r: TrendReview, doctor_name: str | None) -> TrendReviewOut:
    return TrendReviewOut(id=r.id, patient_id=r.patient_id, scope=r.scope, doctor_id=r.doctor_id, doctor_name=doctor_name,
                          system_direction=r.system_direction, doctor_direction=r.doctor_direction,
                          agrees=r.system_direction == r.doctor_direction, comment=r.comment, rules_sha256=r.rules_sha256,
                          n_visits=r.n_visits, created_at=r.created_at)
