"""Optic disc/cup measurement API. Every endpoint is doctor-only (patients never see these values)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from PIL import Image
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.deps import get_db, get_storage, require_doctor
from app.modules.auth.models import User
from app.modules.glaucoma import service
from app.modules.glaucoma.models import GlaucomaAnalysis
from app.modules.glaucoma.overlay import render
from app.modules.glaucoma.schemas import AgreementOut, AnalysisOut, GlaucomaScreeningOut, RerunOut, ReviewIn, ReviewOut
from app.modules.screenings import service as scr
from app.modules.screenings.models import FundusImage

router = APIRouter(tags=["glaucoma-measurement"])


def _need_engine(request: Request):
    if request.app.state.glaucoma_engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The optic disc/cup measurement model is not installed on this server")


def _analysis_for_image(db: Session, user: User, image_id: str, analysis_id: str | None) -> tuple[FundusImage, GlaucomaAnalysis]:
    img = scr.get_accessible_image(db, user, image_id)
    a = db.get(GlaucomaAnalysis, analysis_id) if analysis_id else service.current_analysis(db, img.id)
    if a is None or a.image_id != img.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No measurement for this image")
    return img, a


@router.get("/screenings/{screening_id}/glaucoma", response_model=GlaucomaScreeningOut)
def screening_measurements(screening_id: str, request: Request, doctor: User = Depends(require_doctor), db: Session = Depends(get_db)):
    """Per eye: the AI measurement, the doctor's measurement and review status (kept separate), and earlier measurements."""
    s = scr.get_accessible_screening(db, doctor, screening_id)
    out = service.screening_view(db, s)
    audit(db, request, doctor.id, "glaucoma.view", "screening", s.id)
    db.commit()
    return GlaucomaScreeningOut(screening_id=s.id, model_available=request.app.state.glaucoma_engine is not None, eyes=out)


@router.get("/images/{image_id}/glaucoma/overlay")
def overlay(image_id: str, request: Request, analysis_id: str | None = None, crop: bool = Query(True, description="Crop to the analysed optic-disc area"),
            max_side: int | None = Query(900, ge=64, le=2048), doctor: User = Depends(require_doctor), db: Session = Depends(get_db),
            storage=Depends(get_storage)):
    """JPEG of the photo with the AI disc (green) and cup (yellow) outlines. Defaults to the current analysis."""
    img, a = _analysis_for_image(db, doctor, image_id, analysis_id)
    if not a.mask_key:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This measurement has no outlines")
    try:
        with Image.open(storage.path(img.storage_key)) as photo:
            jpg = render(photo, storage.path(a.mask_key).read_bytes(), a.scale or 1.0, a.box, crop=crop, max_side=max_side)
    except FileNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The stored image or mask file is missing")
    audit(db, request, doctor.id, "glaucoma.overlay", "image", img.id, {"analysis_id": a.id})
    db.commit()
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})


@router.get("/images/{image_id}/glaucoma/masks")
def masks(image_id: str, analysis_id: str | None = None, doctor: User = Depends(require_doctor), db: Session = Depends(get_db), storage=Depends(get_storage)):
    """The AI segmentation as a PNG label map (0 background, 1 optic disc, 2 optic cup), at the analysis resolution."""
    _, a = _analysis_for_image(db, doctor, image_id, analysis_id)
    if not a.mask_key:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This measurement has no masks")
    try:
        data = storage.path(a.mask_key).read_bytes()
    except FileNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The mask file is missing")
    return Response(data, media_type="image/png", headers={"Cache-Control": "private, no-store", "X-Mask-Scale": str(a.scale), "X-Mask-Legend": "0=background,1=disc,2=cup"})


@router.post("/images/{image_id}/glaucoma/analyze", response_model=RerunOut)
def rerun(image_id: str, request: Request, force: bool = Query(False, description="Measure again even if nothing changed"),
          doctor: User = Depends(require_doctor), db: Session = Depends(get_db), storage=Depends(get_storage)):
    """Re-measure one image. Existing analyses and doctor reviews are never deleted or re-attached; see service.rerun."""
    _need_engine(request)
    img = scr.get_accessible_image(db, doctor, image_id)
    ctx = scr.Ctx(db=db, settings=request.app.state.settings, storage=storage, engine=request.app.state.engine, user=doctor,
                  request=request, glaucoma=request.app.state.glaucoma_engine)
    a, created, reason = service.rerun(ctx, img, force)
    if a is None:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "The measurement could not be stored (another one may have been saved at the same time). Reload and try again.")
    if not created:
        audit(db, request, doctor.id, "glaucoma.analyze", "image", img.id, {"analysis_id": a.id, "unchanged": True})
    db.commit()
    db.refresh(a)
    return RerunOut(created=created, reason=reason, analysis=service.analysis_out(a))


@router.post("/glaucoma/analyses/{analysis_id}/reviews", response_model=ReviewOut, status_code=status.HTTP_201_CREATED)
def review(analysis_id: str, body: ReviewIn, request: Request, doctor: User = Depends(require_doctor), db: Session = Depends(get_db)):
    """Accept (agree), correct (disagree + doctor_vcdr) or reject (needs_retake) the AI measurement. Append-only: a newer
    review replaces the earlier one as the current state, and the earlier one stays in the history."""
    a = db.get(GlaucomaAnalysis, analysis_id)
    if a is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Measurement not found")
    scr.get_accessible_image(db, doctor, a.image_id)
    try:
        r = service.add_review(db, request, doctor, a, body)
    except service.ReviewError as e:
        db.rollback()
        raise HTTPException(e.status, e.msg)
    db.commit()
    db.refresh(r)
    return service.review_out(r, a.ai_vcdr)


@router.get("/glaucoma/agreement", response_model=AgreementOut)
def agreement(doctor: User = Depends(require_doctor), db: Session = Depends(get_db)):
    """How often doctors accept/correct the AI VCDR, and the size of the differences where both values exist."""
    return service.agreement(db)
