"""Builds the pure function's inputs from stored screenings, and stores / summarises doctor reviews."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.modules.risk import service as risk_service
from app.modules.risk.assess import default_rules as default_risk_rules
from app.modules.screenings.models import Screening
from app.modules.trends.agreement import cohens_kappa, confusion
from app.modules.trends.assess import EYES, EyeVisit, TrendAssessment, TrendRules, assess_trends, default_rules
from app.modules.trends.models import TrendReview


def load_visits(db: Session, patient_id: str, rules: TrendRules) -> tuple[dict[str, list[EyeVisit]], str | None]:
    """Per-eye visit lists (ordered by examination date) and the patient's current risk tier (most recent visit that has one).
    Only recorded eye measurements (IOP, cup-to-disc ratio, visual acuity) feed the trend. Fundus images and their model
    scores are deliberately not loaded: the image model separates normal from abnormal, it does not measure change."""
    screenings = db.scalars(select(Screening).where(Screening.patient_id == patient_id)
                            .order_by(Screening.examined_at, Screening.created_at, Screening.id)).all()
    extras = risk_service.extras_for(db, [s.id for s in screenings])
    suffix = rules.data["eyes"]                                  # right -> od, left -> os
    out: dict[str, list[EyeVisit]] = {e: [] for e in EYES}
    current_tier: str | None = None
    for s in screenings:
        rec, risk = extras.get(s.id, (None, None))
        if risk is not None:
            current_tier = risk.tier
        for eye in EYES:
            iop = getattr(rec, f"iop_{suffix[eye]}", None) if rec else None
            cdr = getattr(rec, f"cdr_{suffix[eye]}", None) if rec else None
            va = getattr(rec, f"va_{suffix[eye]}", None) if rec else None
            if iop is None and cdr is None and va is None:
                continue
            tier = None
            if risk is not None:
                er = (risk.result or {}).get("eyes", {}).get(eye, {})
                tier = er.get("tier") if er.get("state") == "assessed" else None
            out[eye].append(EyeVisit(screening_id=s.id, examined_at=s.examined_at, iop=iop, cdr=cdr, va=va, tier=tier))
    return out, current_tier


def compute_trends(db: Session, patient_id: str, rules: TrendRules | None = None) -> TrendAssessment:
    rules = rules or default_rules()
    visits, current_tier = load_visits(db, patient_id, rules)
    return assess_trends(visits, rules, current_tier=current_tier, tier_order=list(default_risk_rules().data["tiers"]))


def system_direction_for(a: TrendAssessment, scope: str) -> tuple[str, int, str | None]:
    """(direction, number of usable visits, last examined) for 'patient' or one eye."""
    if scope == "patient":
        n = max((e.n_visits for e in a.eyes.values()), default=0)
        last = max((e.last_examined for e in a.eyes.values() if e.last_examined), default=None)
        return a.direction, n, last
    e = a.eyes[scope]
    return e.direction, e.n_visits, e.last_examined


def latest_reviews(db: Session) -> list[TrendReview]:
    """Newest review per (patient, scope)."""
    rows = db.scalars(select(TrendReview).order_by(TrendReview.created_at.desc(), TrendReview.id.desc())).all()
    seen, out = set(), []
    for r in rows:
        key = (r.patient_id, r.scope)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def agreement_summary(db: Session) -> dict:
    latest = latest_reviews(db)
    scored = [(r.system_direction, r.doctor_direction) for r in latest if r.system_direction != "insufficient_data"]
    n = len(scored)
    raw = (sum(1 for a, b in scored if a == b) / n) if n else None
    note = ("Agreement is measured on the newest doctor review per patient and scope. With few reviews, treat the numbers as indicative only."
            if n < 30 else "Agreement is measured on the newest doctor review per patient and scope.")
    return dict(n_reviews=len(latest), n_scored=n, n_insufficient=len(latest) - n, raw_agreement=raw,
                cohens_kappa=cohens_kappa(scored), matrix=confusion(scored), note=note)
