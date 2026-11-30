# """Optic disc/cup measurement: run the model, store the AI result, apply doctor reviews, summarise agreement.

# Semantics (the contract the API, UI and tests share):
#   ai_vcdr / ai_quality_status   original model output; immutable.
#   doctor_vcdr                   the doctor's own VCDR on their NEWEST review of that analysis (None if the newest review has none).
#   doctor_review_status          pending (no review) | agreed | disagreed | needs_retake  = decision of the NEWEST review.
#   agree         -> accepts the AI value; doctor_vcdr optional (their own number, kept beside the AI one).
#   disagree      -> doctor_vcdr REQUIRED; the AI value is kept, never replaced.
#   needs_retake  -> no value.
# Nothing here writes to the clinical record, the general risk assessment or trends: the two measurements are shown side by side
# and a person decides what to do with them.
# """
# from __future__ import annotations

# import json
# import logging
# from statistics import mean

# from sqlalchemy import select, update
# from sqlalchemy.orm import Session

# from app.core.audit import audit
# from app.core.database import new_id
# from app.modules.glaucoma.models import GlaucomaAnalysis, GlaucomaReview
# from app.modules.glaucoma.overlay import labels_png
# from app.modules.glaucoma.schemas import AnalysisOut, EyeOut, ReviewIn, ReviewOut
# from app.modules.risk import service as risk_service
# from app.modules.screenings.models import Eye, FundusImage, QualityStatus, Screening

# log = logging.getLogger(__name__)
# STATUS = {"agree": "agreed", "disagree": "disagreed", "needs_retake": "needs_retake"}


# # ---------------- running the model ----------------

# def run_analysis(ctx, img: FundusImage, trigger: str = "upload") -> GlaucomaAnalysis | None:
#     """Measure one image and store the result as the new current analysis (the old one stays as history).
#     Never raises: a model error is stored as status 'error'; a storage error is logged and returns None, and the
#     surrounding upload / general analysis is unaffected."""
#     eng = getattr(ctx, "glaucoma", None)
#     if eng is None or img.quality_status == QualityStatus.FAIL:
#         return None
#     aid = new_id()
#     base = dict(id=aid, image_id=img.id, trigger=trigger, created_by=getattr(ctx.user, "id", None), model_tag=eng.info.tag,
#                 model_weights_sha256=eng.info.weights_sha256, config_sha256=eng.info.config_sha256)
#     key = None
#     try:
#         res, ms = eng.analyse(ctx.storage.path(img.storage_key))
#         png = labels_png(res.disc_mask, res.cup_mask)
#         if png is not None:
#             key = f"{img.storage_key.rsplit('.', 1)[0]}.glaucoma-{aid}.png"
#             ctx.storage.save(key, png)
#         h, w = (res.disc_mask.shape if res.disc_mask is not None else (None, None))
#         row = GlaucomaAnalysis(**base, ai_quality_status=res.status, reasons=list(res.reasons), ai_vcdr=res.vcdr,
#                                features=json.loads(json.dumps(res.features, default=float)), mask_key=key,
#                                canvas_w=w, canvas_h=h, scale=res.scale, box=list(res.box) if res.box else None, inference_ms=ms)
#     except Exception:
#         log.exception("Glaucoma measurement failed for image %s", img.id)
#         if key:
#             ctx.storage.delete(key)
#             key = None
#         row = GlaucomaAnalysis(**base, ai_quality_status="error", ai_vcdr=None, features={},
#                                reasons=["The automatic measurement failed. Measure by hand or re-run it."])
#     try:
#         with ctx.db.begin_nested():           # a failure here must not roll back the general analysis in the same transaction
#             ctx.db.execute(update(GlaucomaAnalysis).where(GlaucomaAnalysis.image_id == img.id,
#                                                           GlaucomaAnalysis.is_current.is_(True)).values(is_current=False))
#             ctx.db.add(row)
#             ctx.db.flush()
#     except Exception:
#         log.exception("Could not store the glaucoma measurement for image %s", img.id)
#         if key:
#             ctx.storage.delete(key)
#         return None
#     return row


# def analyse_image(ctx, img: FundusImage) -> GlaucomaAnalysis | None:
#     """Called after upload."""
#     return run_analysis(ctx, img, "upload")


# def rerun(ctx, img: FundusImage, force: bool = False) -> tuple[GlaucomaAnalysis | None, bool, str]:
#     """Doctor-requested re-measurement. If the current analysis already came from the same weights and config, the model is
#     deterministic, so nothing is re-run and the existing analysis (with its reviews) is returned unchanged. A new analysis is
#     made only when the previous one errored, the model changed, or force=True; the old analysis and its reviews are kept."""
#     cur = current_analysis(ctx.db, img.id)
#     eng = ctx.glaucoma
#     if (cur is not None and not force and cur.ai_quality_status != "error"
#             and cur.model_weights_sha256 == eng.info.weights_sha256 and cur.config_sha256 == eng.info.config_sha256):
#         return cur, False, "Unchanged: this image was already measured with the same model. Existing reviews are kept. Use force to measure again."
#     new = run_analysis(ctx, img, "doctor_rerun")
#     if new is not None:
#         audit(ctx.db, ctx.request, getattr(ctx.user, "id", None), "glaucoma.analyze", "image", img.id,
#               {"analysis_id": new.id, "supersedes": cur.id if cur else None,
#                "superseded_reviews": len(cur.reviews) if cur else 0, "force": force})
#     return new, new is not None, "New measurement stored. The previous one and its reviews are kept as history."


# # ---------------- reading ----------------

# def current_analysis(db: Session, image_id: str) -> GlaucomaAnalysis | None:
#     return db.scalar(select(GlaucomaAnalysis).where(GlaucomaAnalysis.image_id == image_id, GlaucomaAnalysis.is_current.is_(True)))


# def previous_analyses(db: Session, image_id: str) -> list[GlaucomaAnalysis]:
#     return list(db.scalars(select(GlaucomaAnalysis).where(GlaucomaAnalysis.image_id == image_id, GlaucomaAnalysis.is_current.is_(False))
#                            .order_by(GlaucomaAnalysis.created_at.desc())))


# def _diff(doctor: float | None, ai: float | None) -> float | None:
#     return round(doctor - ai, 3) if doctor is not None and ai is not None else None


# def review_out(r: GlaucomaReview, ai_vcdr: float | None) -> ReviewOut:
#     return ReviewOut(id=r.id, decision=r.decision, doctor_vcdr=r.doctor_vcdr,
#                      vcdr_difference=_diff(r.doctor_vcdr, ai_vcdr), comment=r.comment, created_at=r.created_at,
#                      doctor_name=getattr(getattr(r, "doctor", None), "full_name", None))


# def analysis_out(a: GlaucomaAnalysis) -> AnalysisOut:
#     hist = [review_out(r, a.ai_vcdr) for r in a.reviews]
#     latest = hist[0] if hist else None
#     return AnalysisOut(id=a.id, image_id=a.image_id, is_current=a.is_current, created_at=a.created_at, trigger=a.trigger,
#                        ai_vcdr=a.ai_vcdr, ai_quality_status=a.ai_quality_status, reasons=a.reasons or [], features=a.features or {},
#                        model_tag=a.model_tag, has_masks=bool(a.mask_key),
#                        doctor_review_status=STATUS[latest.decision] if latest else "pending",
#                        doctor_vcdr=latest.doctor_vcdr if latest else None,
#                        vcdr_difference=latest.vcdr_difference if latest else None, latest_review=latest, review_history=hist)


# def eye_view(db: Session, img: FundusImage, clinical) -> EyeOut:
#     cur = current_analysis(db, img.id)
#     cdr = getattr(clinical, f"cdr_{'od' if img.eye == Eye.RIGHT else 'os'}", None) if clinical else None
#     return EyeOut(image_id=img.id, current=analysis_out(cur) if cur else None,
#                   previous=[analysis_out(a) for a in previous_analyses(db, img.id)], clinical_record_cdr=cdr)


# def screening_view(db: Session, s: Screening) -> dict[str, EyeOut | None]:
#     clinical = risk_service.get_clinical(db, s.id)
#     out: dict[str, EyeOut | None] = {"right": None, "left": None}
#     for img in s.images:
#         if img.is_current:
#             out[img.eye.value] = eye_view(db, img, clinical)
#     return out


# # ---------------- doctor review ----------------

# class ReviewError(Exception):
#     def __init__(self, status: int, msg: str):
#         self.status, self.msg = status, msg


# def add_review(db: Session, request, user, a: GlaucomaAnalysis, body: ReviewIn) -> GlaucomaReview:
#     if not a.is_current:
#         raise ReviewError(409, "This measurement has been superseded by a newer one. Review the current measurement.")
#     if body.decision == "agree" and a.ai_vcdr is None:
#         raise ReviewError(422, "There is no automatic VCDR to accept (the measurement failed). Enter your own value with 'disagree', or ask for a retake.")
#     prev = a.reviews[0] if a.reviews else None
#     r = GlaucomaReview(analysis_id=a.id, doctor_id=user.id, decision=body.decision,
#                        doctor_vcdr=body.doctor_vcdr, comment=(body.comment or "").strip() or None)
#     db.add(r)
#     db.flush()
#     audit(db, request, user.id, "glaucoma.review", "glaucoma_analysis", a.id,
#           {"review_id": r.id, "decision": body.decision, "ai_vcdr": a.ai_vcdr, "ai_quality_status": a.ai_quality_status,
#            "doctor_vcdr": body.doctor_vcdr, "difference": _diff(body.doctor_vcdr, a.ai_vcdr),
#            "replaces_review": prev.id if prev else None, "previous_decision": prev.decision if prev else None})
#     return r


# # ---------------- agreement ----------------

# def agreement(db: Session) -> dict:
#     """AI-vs-doctor summary over the newest review of every analysis (current and superseded)."""
#     rows = list(db.scalars(select(GlaucomaAnalysis)))
#     decisions = {"agree": 0, "disagree": 0, "needs_retake": 0}
#     pairs, by_status, pending = [], {}, 0
#     for a in rows:
#         if not a.reviews:
#             pending += 1
#             continue
#         r = a.reviews[0]
#         decisions[r.decision] += 1
#         by_status[a.ai_quality_status] = by_status.get(a.ai_quality_status, 0) + 1
#         if r.doctor_vcdr is not None and a.ai_vcdr is not None:
#             pairs.append((a.ai_vcdr, r.doctor_vcdr))
#     paired = None
#     if pairs:
#         d = [dv - av for av, dv in pairs]
#         paired = {"n": len(pairs), "mean_abs_difference": round(mean(abs(x) for x in d), 3),
#                   "mean_signed_difference_doctor_minus_ai": round(mean(d), 3),
#                   "within_0.05": sum(abs(x) <= 0.05 for x in d), "within_0.10": sum(abs(x) <= 0.10 for x in d),
#                   "max_abs_difference": round(max(abs(x) for x in d), 3)}
#     return {"analyses_total": len(rows), "pending": pending, "decisions": decisions, "paired": paired, "by_ai_status": by_status,
#             "caveats": ["Doctors are not required to enter a VCDR when they agree, so the paired values are a self-selected subset, not a random sample.",
#                         "The doctor value is a person's estimate, not a reference standard; this table shows agreement, not accuracy.",
#                         "No threshold here is clinically validated."]}



"""Optic disc/cup measurement: run the model, store the AI result, apply doctor reviews, summarise agreement.

Semantics (the contract the API, UI and tests share):
  ai_vcdr / ai_quality_status   original model output; immutable.
  doctor_vcdr                   the doctor's own VCDR on their NEWEST review of that analysis (None if the newest review has none).
  doctor_review_status          pending (no review) | agreed | disagreed | needs_retake  = decision of the NEWEST review.
  agree         -> accepts the AI value; doctor_vcdr optional (their own number, kept beside the AI one).
  disagree      -> doctor_vcdr REQUIRED; the AI value is kept, never replaced.
  needs_retake  -> no value.
Nothing here writes to the clinical record, the general risk assessment or trends: the two measurements are shown side by side
and a person decides what to do with them.
"""
from __future__ import annotations

import json
import logging
from statistics import mean

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.database import new_id
from app.modules.glaucoma.models import GlaucomaAnalysis, GlaucomaReview
from app.modules.glaucoma.overlay import labels_png
from app.modules.glaucoma.schemas import AnalysisOut, EyeOut, ReviewIn, ReviewOut
from app.modules.risk import service as risk_service
from app.modules.screenings.models import Eye, FundusImage, QualityStatus, Screening

log = logging.getLogger(__name__)
STATUS = {"agree": "agreed", "disagree": "disagreed", "needs_retake": "needs_retake"}


# ---------------- running the model ----------------

def run_analysis(ctx, img: FundusImage, trigger: str = "upload") -> GlaucomaAnalysis | None:
    """Measure one image and store the result as the new current analysis (the old one stays as history).
    Never raises: a model error is stored as status 'error'; a storage error is logged and returns None, and the
    surrounding upload / general analysis is unaffected."""
    eng = getattr(ctx, "glaucoma", None)
    if eng is None or img.quality_status == QualityStatus.FAIL:
        return None
    aid = new_id()
    base = dict(id=aid, image_id=img.id, trigger=trigger, created_by=getattr(ctx.user, "id", None), model_tag=eng.info.tag,
                model_weights_sha256=eng.info.weights_sha256, config_sha256=eng.info.config_sha256)
    key = None
    lat = None
    try:
        res, ms = eng.analyse(ctx.storage.path(img.storage_key))
        png = labels_png(res.disc_mask, res.cup_mask)
        if png is not None:
            key = f"{img.storage_key.rsplit('.', 1)[0]}.glaucoma-{aid}.png"
            ctx.storage.save(key, png)
        h, w = (res.disc_mask.shape if res.disc_mask is not None else (None, None))
        try:                                           # eye-side estimate from the disc outline; must never affect the measurement
            from app.modules.imaging.laterality import laterality_from_disc_mask
            lat = (laterality_from_disc_mask(res.disc_mask, res.scale, ctx.storage.path(img.storage_key), ctx.settings.quality)
                   if res.disc_mask is not None else None)
        except Exception:
            log.exception("Laterality estimate failed for image %s", img.id)
            lat = None
        row = GlaucomaAnalysis(**base, ai_quality_status=res.status, reasons=list(res.reasons), ai_vcdr=res.vcdr,
                               features=json.loads(json.dumps(res.features, default=float)), mask_key=key,
                               canvas_w=w, canvas_h=h, scale=res.scale, box=list(res.box) if res.box else None, inference_ms=ms)
    except Exception:
        log.exception("Glaucoma measurement failed for image %s", img.id)
        if key:
            ctx.storage.delete(key)
            key = None
        row = GlaucomaAnalysis(**base, ai_quality_status="error", ai_vcdr=None, features={},
                               reasons=["The automatic measurement failed. Measure by hand or re-run it."])
    row.laterality = lat                                        # plain attribute (not a DB column), read by the upload flow
    try:
        with ctx.db.begin_nested():           # a failure here must not roll back the general analysis in the same transaction
            ctx.db.execute(update(GlaucomaAnalysis).where(GlaucomaAnalysis.image_id == img.id,
                                                          GlaucomaAnalysis.is_current.is_(True)).values(is_current=False))
            ctx.db.add(row)
            ctx.db.flush()
    except Exception:
        log.exception("Could not store the glaucoma measurement for image %s", img.id)
        if key:
            ctx.storage.delete(key)
        return None
    return row


def analyse_image(ctx, img: FundusImage) -> GlaucomaAnalysis | None:
    """Called after upload."""
    return run_analysis(ctx, img, "upload")


def rerun(ctx, img: FundusImage, force: bool = False) -> tuple[GlaucomaAnalysis | None, bool, str]:
    """Doctor-requested re-measurement. If the current analysis already came from the same weights and config, the model is
    deterministic, so nothing is re-run and the existing analysis (with its reviews) is returned unchanged. A new analysis is
    made only when the previous one errored, the model changed, or force=True; the old analysis and its reviews are kept."""
    cur = current_analysis(ctx.db, img.id)
    eng = ctx.glaucoma
    if (cur is not None and not force and cur.ai_quality_status != "error"
            and cur.model_weights_sha256 == eng.info.weights_sha256 and cur.config_sha256 == eng.info.config_sha256):
        return cur, False, "Unchanged: this image was already measured with the same model. Existing reviews are kept. Use force to measure again."
    new = run_analysis(ctx, img, "doctor_rerun")
    if new is not None:
        audit(ctx.db, ctx.request, getattr(ctx.user, "id", None), "glaucoma.analyze", "image", img.id,
              {"analysis_id": new.id, "supersedes": cur.id if cur else None,
               "superseded_reviews": len(cur.reviews) if cur else 0, "force": force})
    return new, new is not None, "New measurement stored. The previous one and its reviews are kept as history."


# ---------------- reading ----------------

def current_analysis(db: Session, image_id: str) -> GlaucomaAnalysis | None:
    return db.scalar(select(GlaucomaAnalysis).where(GlaucomaAnalysis.image_id == image_id, GlaucomaAnalysis.is_current.is_(True)))


def previous_analyses(db: Session, image_id: str) -> list[GlaucomaAnalysis]:
    return list(db.scalars(select(GlaucomaAnalysis).where(GlaucomaAnalysis.image_id == image_id, GlaucomaAnalysis.is_current.is_(False))
                           .order_by(GlaucomaAnalysis.created_at.desc())))


def _diff(doctor: float | None, ai: float | None) -> float | None:
    return round(doctor - ai, 3) if doctor is not None and ai is not None else None


def review_out(r: GlaucomaReview, ai_vcdr: float | None) -> ReviewOut:
    return ReviewOut(id=r.id, decision=r.decision, doctor_vcdr=r.doctor_vcdr,
                     vcdr_difference=_diff(r.doctor_vcdr, ai_vcdr), comment=r.comment, created_at=r.created_at,
                     doctor_name=getattr(getattr(r, "doctor", None), "full_name", None))


def analysis_out(a: GlaucomaAnalysis) -> AnalysisOut:
    hist = [review_out(r, a.ai_vcdr) for r in a.reviews]
    latest = hist[0] if hist else None
    return AnalysisOut(id=a.id, image_id=a.image_id, is_current=a.is_current, created_at=a.created_at, trigger=a.trigger,
                       ai_vcdr=a.ai_vcdr, ai_quality_status=a.ai_quality_status, reasons=a.reasons or [], features=a.features or {},
                       model_tag=a.model_tag, has_masks=bool(a.mask_key),
                       doctor_review_status=STATUS[latest.decision] if latest else "pending",
                       doctor_vcdr=latest.doctor_vcdr if latest else None,
                       vcdr_difference=latest.vcdr_difference if latest else None, latest_review=latest, review_history=hist)


def eye_view(db: Session, img: FundusImage, clinical) -> EyeOut:
    cur = current_analysis(db, img.id)
    cdr = getattr(clinical, f"cdr_{'od' if img.eye == Eye.RIGHT else 'os'}", None) if clinical else None
    return EyeOut(image_id=img.id, current=analysis_out(cur) if cur else None,
                  previous=[analysis_out(a) for a in previous_analyses(db, img.id)], clinical_record_cdr=cdr)


def screening_view(db: Session, s: Screening) -> dict[str, EyeOut | None]:
    clinical = risk_service.get_clinical(db, s.id)
    out: dict[str, EyeOut | None] = {"right": None, "left": None}
    for img in s.images:
        if img.is_current:
            out[img.eye.value] = eye_view(db, img, clinical)
    return out


# ---------------- doctor review ----------------

class ReviewError(Exception):
    def __init__(self, status: int, msg: str):
        self.status, self.msg = status, msg


def add_review(db: Session, request, user, a: GlaucomaAnalysis, body: ReviewIn) -> GlaucomaReview:
    if not a.is_current:
        raise ReviewError(409, "This measurement has been superseded by a newer one. Review the current measurement.")
    if body.decision == "agree" and a.ai_vcdr is None:
        raise ReviewError(422, "There is no automatic VCDR to accept (the measurement failed). Enter your own value with 'disagree', or ask for a retake.")
    prev = a.reviews[0] if a.reviews else None
    r = GlaucomaReview(analysis_id=a.id, doctor_id=user.id, decision=body.decision,
                       doctor_vcdr=body.doctor_vcdr, comment=(body.comment or "").strip() or None)
    db.add(r)
    db.flush()
    audit(db, request, user.id, "glaucoma.review", "glaucoma_analysis", a.id,
          {"review_id": r.id, "decision": body.decision, "ai_vcdr": a.ai_vcdr, "ai_quality_status": a.ai_quality_status,
           "doctor_vcdr": body.doctor_vcdr, "difference": _diff(body.doctor_vcdr, a.ai_vcdr),
           "replaces_review": prev.id if prev else None, "previous_decision": prev.decision if prev else None})
    return r


# ---------------- agreement ----------------

def agreement(db: Session) -> dict:
    """AI-vs-doctor summary over the newest review of every analysis (current and superseded)."""
    rows = list(db.scalars(select(GlaucomaAnalysis)))
    decisions = {"agree": 0, "disagree": 0, "needs_retake": 0}
    pairs, by_status, pending = [], {}, 0
    for a in rows:
        if not a.reviews:
            pending += 1
            continue
        r = a.reviews[0]
        decisions[r.decision] += 1
        by_status[a.ai_quality_status] = by_status.get(a.ai_quality_status, 0) + 1
        if r.doctor_vcdr is not None and a.ai_vcdr is not None:
            pairs.append((a.ai_vcdr, r.doctor_vcdr))
    paired = None
    if pairs:
        d = [dv - av for av, dv in pairs]
        paired = {"n": len(pairs), "mean_abs_difference": round(mean(abs(x) for x in d), 3),
                  "mean_signed_difference_doctor_minus_ai": round(mean(d), 3),
                  "within_0.05": sum(abs(x) <= 0.05 for x in d), "within_0.10": sum(abs(x) <= 0.10 for x in d),
                  "max_abs_difference": round(max(abs(x) for x in d), 3)}
    return {"analyses_total": len(rows), "pending": pending, "decisions": decisions, "paired": paired, "by_ai_status": by_status,
            "caveats": ["Doctors are not required to enter a VCDR when they agree, so the paired values are a self-selected subset, not a random sample.",
                        "The doctor value is a person's estimate, not a reference standard; this table shows agreement, not accuracy.",
                        "No threshold here is clinically validated."]}
