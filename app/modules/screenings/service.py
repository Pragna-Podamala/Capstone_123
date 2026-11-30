# # """Upload -> quality check -> inference -> persist. Orchestration lives here; routers stay thin."""
# # from __future__ import annotations

# # import hashlib
# # import logging
# # from dataclasses import dataclass
# # from datetime import datetime, timedelta, timezone

# # import numpy as np
# # from fastapi import HTTPException, Request, UploadFile, status
# # from sqlalchemy import func, select, update
# # from sqlalchemy.orm import Session, selectinload

# # from app.core.audit import audit
# # from app.core.config import Settings
# # from app.core.database import new_id, utcnow
# # from app.modules.auth.models import Role, User
# # from app.modules.imaging.quality import assess_quality, finalize
# # from app.modules.imaging.storage import ImageStorage
# # from app.modules.imaging.validation import DecodedUpload, decode_upload
# # from app.modules.inference.protocol import RISK_TARGET, Explainer, GradCamResult, ImageModel
# # from app.modules.patients.models import Patient
# # from app.modules.reviews.models import DoctorReview
# # from app.modules.glaucoma import service as glaucoma_service
# # from app.modules.risk import service as risk_service
# # from app.modules.risk.schemas import ClinicalIn
# # from app.modules.screenings.models import (AnalysisStatus, Eye, FundusImage, Prediction, QualityStatus, Screening)

# # log = logging.getLogger(__name__)

# # _LABELS = {Eye.LEFT: "left_image", Eye.RIGHT: "right_image"}


# # @dataclass
# # class Ctx:
# #     db: Session
# #     settings: Settings
# #     storage: ImageStorage
# #     engine: ImageModel | None
# #     user: User
# #     request: Request | None = None
# #     glaucoma: object | None = None        # optional optic disc/cup measurement engine


# # # ---------- loading with access control ----------

# # def _eager():
# #     return selectinload(Screening.images).selectinload(FundusImage.predictions).selectinload(Prediction.reviews).selectinload(DoctorReview.doctor)


# # def get_accessible_screening(db: Session, user: User, screening_id: str) -> Screening:
# #     s = db.scalar(select(Screening).where(Screening.id == screening_id).options(_eager()))
# #     if s is not None and user.role == Role.PATIENT:
# #         owner = db.scalar(select(Patient.user_id).where(Patient.id == s.patient_id))
# #         if owner != user.id:
# #             s = None
# #     if s is None:
# #         raise HTTPException(status.HTTP_404_NOT_FOUND, "Screening not found")
# #     return s


# # def get_accessible_image(db: Session, user: User, image_id: str) -> FundusImage:
# #     img = db.scalar(select(FundusImage).where(FundusImage.id == image_id).options(
# #         selectinload(FundusImage.predictions).selectinload(Prediction.reviews).selectinload(DoctorReview.doctor)))
# #     if img is not None and user.role == Role.PATIENT:
# #         owner = db.scalar(select(Patient.user_id).join(Screening, Screening.patient_id == Patient.id).where(Screening.id == img.screening_id))
# #         if owner != user.id:
# #             img = None
# #     if img is None:
# #         raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found")
# #     return img


# # def list_screenings(db: Session, patient_id: str, offset: int, limit: int) -> tuple[list[Screening], int]:
# #     base = select(Screening).where(Screening.patient_id == patient_id)
# #     total = db.scalar(select(func.count()).select_from(base.subquery())) or 0
# #     rows = db.scalars(base.order_by(Screening.examined_at.desc(), Screening.created_at.desc(), Screening.id).offset(offset).limit(limit).options(_eager())).all()
# #     return list(rows), total


# # # ---------- ingest ----------

# # def _ingest(ctx: Ctx, screening: Screening, eye: Eye, dec: DecodedUpload) -> FundusImage:
# #     """Store one decoded upload and run the quality check. Does not commit."""
# #     image_id = new_id()
# #     sha = hashlib.sha256(dec.data).hexdigest()
# #     report = assess_quality(dec.image, ctx.settings.quality)

# #     prior_eyes = ctx.db.scalars(select(FundusImage.eye).join(Screening, Screening.id == FundusImage.screening_id)
# #                                 .where(Screening.patient_id == screening.patient_id, FundusImage.sha256 == sha)).all()
# #     if prior_eyes:
# #         if any(e != eye for e in prior_eyes):
# #             report["issues"].append({"code": "identical_file_used_for_other_eye", "severity": "warn",
# #                                      "message": "This exact file was already uploaded for the other eye of this patient. Check the left/right labels."})
# #         else:
# #             report["issues"].append({"code": "duplicate_upload", "severity": "warn",
# #                                      "message": "This exact file was already uploaded for this patient and eye."})
# #         finalize(report)

# #     # a new image for the same eye in the same screening is a retake: it supersedes the older one (kept as history)
# #     ctx.db.execute(update(FundusImage).where(FundusImage.screening_id == screening.id, FundusImage.eye == eye,
# #                                              FundusImage.is_current.is_(True)).values(is_current=False))
# #     key = f"{screening.patient_id}/{screening.id}/{image_id}.{dec.extension}"
# #     ctx.storage.save(key, dec.data)
# #     img = FundusImage(id=image_id, screening_id=screening.id, eye=eye, is_current=True, storage_key=key,
# #                       original_filename=(dec.filename or None) and dec.filename[:255], content_type=dec.content_type,
# #                       size_bytes=len(dec.data), sha256=sha, width=dec.image.size[0], height=dec.image.size[1],
# #                       uploaded_by=ctx.user.id, quality_status=QualityStatus(report["status"]), quality_report=report,
# #                       analysis_status=AnalysisStatus.PENDING)
# #     ctx.db.add(img)
# #     ctx.db.flush()
# #     return img


# # def _analyze(ctx: Ctx, img: FundusImage) -> None:
# #     """Everything that runs after an upload: the general screening model, then the optional optic disc/cup measurement.
# #     The measurement is independent of the general result (it never blocks it and is skipped when its weights are absent)."""
# #     _analyze_general(ctx, img)
# #     glaucoma_service.analyse_image(ctx, img)


# # def _analyze_general(ctx: Ctx, img: FundusImage) -> None:
# #     """Run the general (ConvNeXt) model on one image and store the prediction. Never raises: failures are recorded on the image."""
# #     if img.quality_status == QualityStatus.FAIL:
# #         img.analysis_status, img.analysis_error = AnalysisStatus.SKIPPED_QUALITY, None
# #         return
# #     if ctx.engine is None:
# #         img.analysis_status, img.analysis_error = AnalysisStatus.PENDING, "model_unavailable"
# #         return
# #     try:
# #         res = ctx.engine.predict_one(ctx.storage.path(img.storage_key))
# #     except Exception:
# #         log.exception("Inference failed for image %s", img.id)
# #         img.analysis_status, img.analysis_error = AnalysisStatus.FAILED, "inference_error"
# #         return
# #     info = ctx.engine.info
# #     pred = Prediction(
# #         image_id=img.id, model_tag=info.tag, model_weights_sha256=info.weights_sha256, model_meta=info.meta,
# #         risk_prob=res.risk_prob, risk_abnormal_maxf1=res.risk_abnormal_maxf1, risk_abnormal_screening=res.risk_abnormal_screening,
# #         risk_confidence=res.risk_confidence, needs_review=res.needs_review, flagged_diseases=res.flagged_diseases,
# #         disease_probs=res.disease_probs, crop_ok=res.crop_ok, warnings=res.warnings, inference_ms=res.inference_ms,
# #         embedding=np.asarray(res.embedding, dtype=np.float32).tobytes())
# #     ctx.db.add(pred)
# #     img.analysis_status, img.analysis_error = AnalysisStatus.COMPLETED, None
# #     ctx.db.flush()


# # def _decode_all(settings: Settings, uploads: dict[Eye, UploadFile]) -> dict[Eye, DecodedUpload]:
# #     return {eye: decode_upload(f, settings.max_upload_bytes, settings.max_image_pixels, _LABELS[eye]) for eye, f in uploads.items()}


# # def _cleanup(ctx: Ctx, keys: list[str]) -> None:
# #     for k in keys:
# #         try:
# #             ctx.storage.delete(k)
# #         except Exception:
# #             log.exception("Could not remove orphaned file %s", k)


# # def resolve_examined_at(user: User, patient: Patient, value: datetime | None) -> datetime:
# #     """Visit date for a new/corrected screening. Only doctors may set it (back-dating historical visits); a naive value is
# #     read as UTC; it may not be in the future or before the patient's date of birth. None -> now."""
# #     if value is None:
# #         return utcnow()
# #     if user.role != Role.DOCTOR:
# #         raise HTTPException(status.HTTP_403_FORBIDDEN, "Only a doctor can set the examination date")
# #     if value.tzinfo is None:
# #         value = value.replace(tzinfo=timezone.utc)
# #     value = value.astimezone(timezone.utc)
# #     if value > utcnow() + timedelta(days=1):
# #         raise HTTPException(422, "examined_at cannot be in the future")
# #     if value.date() < patient.date_of_birth:
# #         raise HTTPException(422, "examined_at cannot be before the patient's date of birth")
# #     return value


# # def set_examined_at(ctx: Ctx, screening: Screening, value: datetime) -> Screening:
# #     """Correct the visit date of an existing screening (doctor only). Re-assesses risk because the patient's age at the visit changes."""
# #     patient = ctx.db.get(Patient, screening.patient_id)
# #     old = screening.examined_at
# #     screening.examined_at = resolve_examined_at(ctx.user, patient, value)
# #     audit(ctx.db, ctx.request, ctx.user.id, "screening.set_examined_at", "screening", screening.id,
# #           {"old": old.isoformat() if old else None, "new": screening.examined_at.isoformat()})
# #     ctx.db.commit()
# #     risk_service.refresh_risk(ctx.db, screening.id, ctx.user.id, "manual")
# #     ctx.db.commit()
# #     return get_accessible_screening(ctx.db, ctx.user, screening.id)


# # def create_screening(ctx: Ctx, patient: Patient, uploads: dict[Eye, UploadFile], clinical: ClinicalIn | None = None,
# #                      examined_at: datetime | None = None) -> Screening:
# #     uploads = {e: f for e, f in uploads.items() if f is not None}
# #     if not uploads:
# #         raise HTTPException(status.HTTP_400_BAD_REQUEST, "Provide left_image and/or right_image")
# #     visit = resolve_examined_at(ctx.user, patient, examined_at)
# #     decoded = _decode_all(ctx.settings, uploads)  # validate everything BEFORE writing anything

# #     # Phase 1: durably store screening + images + quality reports (no model involved).
# #     keys: list[str] = []
# #     try:
# #         screening = Screening(patient_id=patient.id, created_by=ctx.user.id, examined_at=visit)
# #         ctx.db.add(screening)
# #         ctx.db.flush()
# #         for eye in (Eye.LEFT, Eye.RIGHT):
# #             if eye in decoded:
# #                 keys.append(_ingest(ctx, screening, eye, decoded[eye]).storage_key)
# #         if clinical is not None:                       # same transaction as the screening: both stored or neither
# #             risk_service.save_clinical(ctx.db, screening, clinical, ctx.user, ctx.request)
# #         ctx.db.commit()
# #     except Exception:
# #         ctx.db.rollback()
# #         _cleanup(ctx, keys)
# #         raise

# #     # Phase 2: model inference. Images are already safe; a failure here leaves them 'pending'/'failed' and re-analysable.
# #     images = list(ctx.db.scalars(select(FundusImage).where(FundusImage.screening_id == screening.id).order_by(FundusImage.eye)))
# #     for img in images:
# #         _analyze(ctx, img)
# #     risk_service.refresh_risk(ctx.db, screening.id, ctx.user.id, "screening_created")   # image output + clinical -> Low/Moderate/High
# #     audit(ctx.db, ctx.request, ctx.user.id, "screening.create", "screening", screening.id,
# #           {"patient_id": patient.id, "images": [{"id": i.id, "eye": i.eye.value, "quality": i.quality_status.value,
# #                                                   "analysis": i.analysis_status.value} for i in images]})
# #     ctx.db.commit()
# #     return get_accessible_screening(ctx.db, ctx.user, screening.id)


# # def add_image(ctx: Ctx, screening: Screening, eye: Eye, upload: UploadFile) -> FundusImage:
# #     dec = decode_upload(upload, ctx.settings.max_upload_bytes, ctx.settings.max_image_pixels, "image")
# #     keys: list[str] = []
# #     try:
# #         img = _ingest(ctx, screening, eye, dec)
# #         keys.append(img.storage_key)
# #         ctx.db.commit()
# #     except Exception:
# #         ctx.db.rollback()
# #         _cleanup(ctx, keys)
# #         raise
# #     img = get_accessible_image(ctx.db, ctx.user, img.id)
# #     _analyze(ctx, img)
# #     risk_service.refresh_risk(ctx.db, screening.id, ctx.user.id, "image_added")
# #     audit(ctx.db, ctx.request, ctx.user.id, "image.upload", "image", img.id,
# #           {"screening_id": screening.id, "eye": eye.value, "quality": img.quality_status.value, "analysis": img.analysis_status.value})
# #     ctx.db.commit()
# #     return get_accessible_image(ctx.db, ctx.user, img.id)


# # def reanalyze(ctx: Ctx, img: FundusImage) -> FundusImage:
# #     """Doctor-triggered re-run (e.g. model was unavailable, or a new model version was installed)."""
# #     if img.quality_status == QualityStatus.FAIL:
# #         raise HTTPException(status.HTTP_409_CONFLICT, "Image failed the quality check; ask for a retake instead")
# #     if ctx.engine is None:
# #         raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not available")
# #     _analyze_general(ctx, img)     # general model only: re-running it must not touch optic disc/cup measurements or their reviews
# #     risk_service.refresh_risk(ctx.db, img.screening_id, ctx.user.id, "reanalysis")
# #     audit(ctx.db, ctx.request, ctx.user.id, "image.reanalyze", "image", img.id, {"analysis": img.analysis_status.value})
# #     ctx.db.commit()
# #     return get_accessible_image(ctx.db, ctx.user, img.id)


# # def gradcam(ctx: Ctx, img: FundusImage, target: str) -> tuple[Prediction, GradCamResult]:
# #     """Attention map for the image's latest prediction. Doctor-only (enforced by the router).

# #     Refuses when the map would not describe the stored prediction: no completed analysis, a failed crop step, or the loaded
# #     weights differ from the ones that produced the prediction (re-run the analysis first)."""
# #     if ctx.engine is None:
# #         raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not available")
# #     if not isinstance(ctx.engine, Explainer):
# #         raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "The installed model does not support attention maps")
# #     latest = img.predictions[0] if img.predictions else None
# #     if latest is None or img.analysis_status != AnalysisStatus.COMPLETED:
# #         raise HTTPException(status.HTTP_409_CONFLICT, "This image has no completed analysis")
# #     if not latest.crop_ok:
# #         raise HTTPException(status.HTTP_409_CONFLICT, "No fundus region was found in this image; an attention map would be meaningless")
# #     if latest.model_weights_sha256 != ctx.engine.info.weights_sha256:
# #         raise HTTPException(status.HTTP_409_CONFLICT, "This prediction was made with a different model version; re-run the analysis first")
# #     allowed = [RISK_TARGET, *ctx.engine.info.core_classes]
# #     if target not in allowed:
# #         raise HTTPException(status.HTTP_400_BAD_REQUEST, f"target must be one of: {', '.join(allowed)} (only validated classes are offered)")
# #     try:
# #         res = ctx.engine.explain_one(ctx.storage.path(img.storage_key), target)
# #     except Exception:
# #         log.exception("Grad-CAM failed for image %s", img.id)
# #         raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Could not generate the attention map")
# #     audit(ctx.db, ctx.request, ctx.user.id, "image.gradcam", "image", img.id, {"prediction_id": latest.id, "target": target})
# #     ctx.db.commit()
# #     return latest, res



# """Upload -> quality check -> inference -> persist. Orchestration lives here; routers stay thin."""
# from __future__ import annotations

# import hashlib
# import logging
# from dataclasses import dataclass
# from datetime import datetime, timedelta, timezone

# import numpy as np
# from fastapi import HTTPException, Request, UploadFile, status
# from sqlalchemy import func, select, update
# from sqlalchemy.orm import Session, selectinload

# from app.core.audit import audit
# from app.core.config import Settings
# from app.core.database import new_id, utcnow
# from app.modules.auth.models import Role, User
# from app.modules.imaging.laterality import estimate_laterality, mismatch_issue
# from app.modules.imaging.quality import assess_quality, finalize
# from app.modules.imaging.storage import ImageStorage
# from app.modules.imaging.validation import DecodedUpload, decode_upload
# from app.modules.inference.protocol import RISK_TARGET, Explainer, GradCamResult, ImageModel
# from app.modules.patients.models import Patient
# from app.modules.reviews.models import DoctorReview
# from app.modules.glaucoma import service as glaucoma_service
# from app.modules.risk import service as risk_service
# from app.modules.risk.schemas import ClinicalIn
# from app.modules.screenings.models import (AnalysisStatus, Eye, FundusImage, Prediction, QualityStatus, Screening)

# log = logging.getLogger(__name__)

# _LABELS = {Eye.LEFT: "left_image", Eye.RIGHT: "right_image"}


# @dataclass
# class Ctx:
#     db: Session
#     settings: Settings
#     storage: ImageStorage
#     engine: ImageModel | None
#     user: User
#     request: Request | None = None
#     glaucoma: object | None = None        # optional optic disc/cup measurement engine


# # ---------- loading with access control ----------

# def _eager():
#     return selectinload(Screening.images).selectinload(FundusImage.predictions).selectinload(Prediction.reviews).selectinload(DoctorReview.doctor)


# def get_accessible_screening(db: Session, user: User, screening_id: str) -> Screening:
#     s = db.scalar(select(Screening).where(Screening.id == screening_id).options(_eager()))
#     if s is not None and user.role == Role.PATIENT:
#         owner = db.scalar(select(Patient.user_id).where(Patient.id == s.patient_id))
#         if owner != user.id:
#             s = None
#     if s is None:
#         raise HTTPException(status.HTTP_404_NOT_FOUND, "Screening not found")
#     return s


# def get_accessible_image(db: Session, user: User, image_id: str) -> FundusImage:
#     img = db.scalar(select(FundusImage).where(FundusImage.id == image_id).options(
#         selectinload(FundusImage.predictions).selectinload(Prediction.reviews).selectinload(DoctorReview.doctor)))
#     if img is not None and user.role == Role.PATIENT:
#         owner = db.scalar(select(Patient.user_id).join(Screening, Screening.patient_id == Patient.id).where(Screening.id == img.screening_id))
#         if owner != user.id:
#             img = None
#     if img is None:
#         raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found")
#     return img


# def list_screenings(db: Session, patient_id: str, offset: int, limit: int) -> tuple[list[Screening], int]:
#     base = select(Screening).where(Screening.patient_id == patient_id)
#     total = db.scalar(select(func.count()).select_from(base.subquery())) or 0
#     rows = db.scalars(base.order_by(Screening.examined_at.desc(), Screening.created_at.desc(), Screening.id).offset(offset).limit(limit).options(_eager())).all()
#     return list(rows), total


# # ---------- ingest ----------

# def _ingest(ctx: Ctx, screening: Screening, eye: Eye, dec: DecodedUpload) -> FundusImage:
#     """Store one decoded upload and run the quality check. Does not commit."""
#     image_id = new_id()
#     sha = hashlib.sha256(dec.data).hexdigest()
#     report = assess_quality(dec.image, ctx.settings.quality)

#     if ctx.settings.quality.laterality_check and report["status"] != "fail":
#         lat = estimate_laterality(dec.image, ctx.settings.quality)
#         report["metrics"].update(estimated_eye=lat["eye"], laterality_confidence=lat["confidence"], disc_offset=lat["disc_offset"])
#         warn = mismatch_issue(eye.value, lat, ctx.settings.quality)
#         if warn:
#             report["issues"].append(warn)
#             finalize(report)

#     prior_eyes = ctx.db.scalars(select(FundusImage.eye).join(Screening, Screening.id == FundusImage.screening_id)
#                                 .where(Screening.patient_id == screening.patient_id, FundusImage.sha256 == sha)).all()
#     if prior_eyes:
#         if any(e != eye for e in prior_eyes):
#             report["issues"].append({"code": "identical_file_used_for_other_eye", "severity": "warn",
#                                      "message": "This exact file was already uploaded for the other eye of this patient. Check the left/right labels."})
#         else:
#             report["issues"].append({"code": "duplicate_upload", "severity": "warn",
#                                      "message": "This exact file was already uploaded for this patient and eye."})
#         finalize(report)

#     # a new image for the same eye in the same screening is a retake: it supersedes the older one (kept as history)
#     ctx.db.execute(update(FundusImage).where(FundusImage.screening_id == screening.id, FundusImage.eye == eye,
#                                              FundusImage.is_current.is_(True)).values(is_current=False))
#     key = f"{screening.patient_id}/{screening.id}/{image_id}.{dec.extension}"
#     ctx.storage.save(key, dec.data)
#     img = FundusImage(id=image_id, screening_id=screening.id, eye=eye, is_current=True, storage_key=key,
#                       original_filename=(dec.filename or None) and dec.filename[:255], content_type=dec.content_type,
#                       size_bytes=len(dec.data), sha256=sha, width=dec.image.size[0], height=dec.image.size[1],
#                       uploaded_by=ctx.user.id, quality_status=QualityStatus(report["status"]), quality_report=report,
#                       analysis_status=AnalysisStatus.PENDING)
#     ctx.db.add(img)
#     ctx.db.flush()
#     return img


# def _analyze(ctx: Ctx, img: FundusImage) -> None:
#     """Everything that runs after an upload: the general screening model, then the optional optic disc/cup measurement.
#     The measurement is independent of the general result (it never blocks it and is skipped when its weights are absent)."""
#     _analyze_general(ctx, img)
#     glaucoma_service.analyse_image(ctx, img)


# def _analyze_general(ctx: Ctx, img: FundusImage) -> None:
#     """Run the general (ConvNeXt) model on one image and store the prediction. Never raises: failures are recorded on the image."""
#     if img.quality_status == QualityStatus.FAIL:
#         img.analysis_status, img.analysis_error = AnalysisStatus.SKIPPED_QUALITY, None
#         return
#     if ctx.engine is None:
#         img.analysis_status, img.analysis_error = AnalysisStatus.PENDING, "model_unavailable"
#         return
#     try:
#         res = ctx.engine.predict_one(ctx.storage.path(img.storage_key))
#     except Exception:
#         log.exception("Inference failed for image %s", img.id)
#         img.analysis_status, img.analysis_error = AnalysisStatus.FAILED, "inference_error"
#         return
#     info = ctx.engine.info
#     pred = Prediction(
#         image_id=img.id, model_tag=info.tag, model_weights_sha256=info.weights_sha256, model_meta=info.meta,
#         risk_prob=res.risk_prob, risk_abnormal_maxf1=res.risk_abnormal_maxf1, risk_abnormal_screening=res.risk_abnormal_screening,
#         risk_confidence=res.risk_confidence, needs_review=res.needs_review, flagged_diseases=res.flagged_diseases,
#         disease_probs=res.disease_probs, crop_ok=res.crop_ok, warnings=res.warnings, inference_ms=res.inference_ms,
#         embedding=np.asarray(res.embedding, dtype=np.float32).tobytes())
#     ctx.db.add(pred)
#     img.analysis_status, img.analysis_error = AnalysisStatus.COMPLETED, None
#     ctx.db.flush()


# def _decode_all(settings: Settings, uploads: dict[Eye, UploadFile]) -> dict[Eye, DecodedUpload]:
#     return {eye: decode_upload(f, settings.max_upload_bytes, settings.max_image_pixels, _LABELS[eye]) for eye, f in uploads.items()}


# def _cleanup(ctx: Ctx, keys: list[str]) -> None:
#     for k in keys:
#         try:
#             ctx.storage.delete(k)
#         except Exception:
#             log.exception("Could not remove orphaned file %s", k)


# def resolve_examined_at(user: User, patient: Patient, value: datetime | None) -> datetime:
#     """Visit date for a new/corrected screening. Only doctors may set it (back-dating historical visits); a naive value is
#     read as UTC; it may not be in the future or before the patient's date of birth. None -> now."""
#     if value is None:
#         return utcnow()
#     if user.role != Role.DOCTOR:
#         raise HTTPException(status.HTTP_403_FORBIDDEN, "Only a doctor can set the examination date")
#     if value.tzinfo is None:
#         value = value.replace(tzinfo=timezone.utc)
#     value = value.astimezone(timezone.utc)
#     if value > utcnow() + timedelta(days=1):
#         raise HTTPException(422, "examined_at cannot be in the future")
#     if value.date() < patient.date_of_birth:
#         raise HTTPException(422, "examined_at cannot be before the patient's date of birth")
#     return value


# def set_examined_at(ctx: Ctx, screening: Screening, value: datetime) -> Screening:
#     """Correct the visit date of an existing screening (doctor only). Re-assesses risk because the patient's age at the visit changes."""
#     patient = ctx.db.get(Patient, screening.patient_id)
#     old = screening.examined_at
#     screening.examined_at = resolve_examined_at(ctx.user, patient, value)
#     audit(ctx.db, ctx.request, ctx.user.id, "screening.set_examined_at", "screening", screening.id,
#           {"old": old.isoformat() if old else None, "new": screening.examined_at.isoformat()})
#     ctx.db.commit()
#     risk_service.refresh_risk(ctx.db, screening.id, ctx.user.id, "manual")
#     ctx.db.commit()
#     return get_accessible_screening(ctx.db, ctx.user, screening.id)


# def create_screening(ctx: Ctx, patient: Patient, uploads: dict[Eye, UploadFile], clinical: ClinicalIn | None = None,
#                      examined_at: datetime | None = None) -> Screening:
#     uploads = {e: f for e, f in uploads.items() if f is not None}
#     if not uploads:
#         raise HTTPException(status.HTTP_400_BAD_REQUEST, "Provide left_image and/or right_image")
#     visit = resolve_examined_at(ctx.user, patient, examined_at)
#     decoded = _decode_all(ctx.settings, uploads)  # validate everything BEFORE writing anything

#     # Phase 1: durably store screening + images + quality reports (no model involved).
#     keys: list[str] = []
#     try:
#         screening = Screening(patient_id=patient.id, created_by=ctx.user.id, examined_at=visit)
#         ctx.db.add(screening)
#         ctx.db.flush()
#         for eye in (Eye.LEFT, Eye.RIGHT):
#             if eye in decoded:
#                 keys.append(_ingest(ctx, screening, eye, decoded[eye]).storage_key)
#         if clinical is not None:                       # same transaction as the screening: both stored or neither
#             risk_service.save_clinical(ctx.db, screening, clinical, ctx.user, ctx.request)
#         ctx.db.commit()
#     except Exception:
#         ctx.db.rollback()
#         _cleanup(ctx, keys)
#         raise

#     # Phase 2: model inference. Images are already safe; a failure here leaves them 'pending'/'failed' and re-analysable.
#     images = list(ctx.db.scalars(select(FundusImage).where(FundusImage.screening_id == screening.id).order_by(FundusImage.eye)))
#     for img in images:
#         _analyze(ctx, img)
#     risk_service.refresh_risk(ctx.db, screening.id, ctx.user.id, "screening_created")   # image output + clinical -> Low/Moderate/High
#     audit(ctx.db, ctx.request, ctx.user.id, "screening.create", "screening", screening.id,
#           {"patient_id": patient.id, "images": [{"id": i.id, "eye": i.eye.value, "quality": i.quality_status.value,
#                                                   "analysis": i.analysis_status.value} for i in images]})
#     ctx.db.commit()
#     return get_accessible_screening(ctx.db, ctx.user, screening.id)


# def add_image(ctx: Ctx, screening: Screening, eye: Eye, upload: UploadFile) -> FundusImage:
#     dec = decode_upload(upload, ctx.settings.max_upload_bytes, ctx.settings.max_image_pixels, "image")
#     keys: list[str] = []
#     try:
#         img = _ingest(ctx, screening, eye, dec)
#         keys.append(img.storage_key)
#         ctx.db.commit()
#     except Exception:
#         ctx.db.rollback()
#         _cleanup(ctx, keys)
#         raise
#     img = get_accessible_image(ctx.db, ctx.user, img.id)
#     _analyze(ctx, img)
#     risk_service.refresh_risk(ctx.db, screening.id, ctx.user.id, "image_added")
#     audit(ctx.db, ctx.request, ctx.user.id, "image.upload", "image", img.id,
#           {"screening_id": screening.id, "eye": eye.value, "quality": img.quality_status.value, "analysis": img.analysis_status.value})
#     ctx.db.commit()
#     return get_accessible_image(ctx.db, ctx.user, img.id)


# def reanalyze(ctx: Ctx, img: FundusImage) -> FundusImage:
#     """Doctor-triggered re-run (e.g. model was unavailable, or a new model version was installed)."""
#     if img.quality_status == QualityStatus.FAIL:
#         raise HTTPException(status.HTTP_409_CONFLICT, "Image failed the quality check; ask for a retake instead")
#     if ctx.engine is None:
#         raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not available")
#     _analyze_general(ctx, img)     # general model only: re-running it must not touch optic disc/cup measurements or their reviews
#     risk_service.refresh_risk(ctx.db, img.screening_id, ctx.user.id, "reanalysis")
#     audit(ctx.db, ctx.request, ctx.user.id, "image.reanalyze", "image", img.id, {"analysis": img.analysis_status.value})
#     ctx.db.commit()
#     return get_accessible_image(ctx.db, ctx.user, img.id)


# def gradcam(ctx: Ctx, img: FundusImage, target: str) -> tuple[Prediction, GradCamResult]:
#     """Attention map for the image's latest prediction. Doctor-only (enforced by the router).

#     Refuses when the map would not describe the stored prediction: no completed analysis, a failed crop step, or the loaded
#     weights differ from the ones that produced the prediction (re-run the analysis first)."""
#     if ctx.engine is None:
#         raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not available")
#     if not isinstance(ctx.engine, Explainer):
#         raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "The installed model does not support attention maps")
#     latest = img.predictions[0] if img.predictions else None
#     if latest is None or img.analysis_status != AnalysisStatus.COMPLETED:
#         raise HTTPException(status.HTTP_409_CONFLICT, "This image has no completed analysis")
#     if not latest.crop_ok:
#         raise HTTPException(status.HTTP_409_CONFLICT, "No fundus region was found in this image; an attention map would be meaningless")
#     if latest.model_weights_sha256 != ctx.engine.info.weights_sha256:
#         raise HTTPException(status.HTTP_409_CONFLICT, "This prediction was made with a different model version; re-run the analysis first")
#     allowed = [RISK_TARGET, *ctx.engine.info.core_classes]
#     if target not in allowed:
#         raise HTTPException(status.HTTP_400_BAD_REQUEST, f"target must be one of: {', '.join(allowed)} (only validated classes are offered)")
#     try:
#         res = ctx.engine.explain_one(ctx.storage.path(img.storage_key), target)
#     except Exception:
#         log.exception("Grad-CAM failed for image %s", img.id)
#         raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Could not generate the attention map")
#     audit(ctx.db, ctx.request, ctx.user.id, "image.gradcam", "image", img.id, {"prediction_id": latest.id, "target": target})
#     ctx.db.commit()
#     return latest, res




"""Upload -> quality check -> inference -> persist. Orchestration lives here; routers stay thin."""
from __future__ import annotations

import copy
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image
from fastapi import HTTPException, Request, UploadFile, status
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, selectinload

from app.core.audit import audit
from app.core.config import Settings
from app.core.database import new_id, utcnow
from app.modules.auth.models import Role, User
from app.modules.imaging.laterality import estimate_laterality, mismatch_issue
from app.modules.imaging.quality import assess_quality, finalize, non_fundus_reason
from app.modules.imaging.storage import ImageStorage
from app.modules.imaging.validation import DecodedUpload, decode_upload
from app.modules.inference.protocol import RISK_TARGET, Explainer, GradCamResult, ImageModel
from app.modules.patients.models import Patient
from app.modules.reviews.models import DoctorReview
from app.modules.glaucoma import service as glaucoma_service
from app.modules.risk import service as risk_service
from app.modules.risk.schemas import ClinicalIn
from app.modules.screenings.models import (AnalysisStatus, Eye, FundusImage, Prediction, QualityStatus, Screening)

log = logging.getLogger(__name__)

_LABELS = {Eye.LEFT: "left_image", Eye.RIGHT: "right_image"}


@dataclass
class Ctx:
    db: Session
    settings: Settings
    storage: ImageStorage
    engine: ImageModel | None
    user: User
    request: Request | None = None
    glaucoma: object | None = None        # optional optic disc/cup measurement engine


# ---------- loading with access control ----------

def _eager():
    return selectinload(Screening.images).selectinload(FundusImage.predictions).selectinload(Prediction.reviews).selectinload(DoctorReview.doctor)


def get_accessible_screening(db: Session, user: User, screening_id: str) -> Screening:
    s = db.scalar(select(Screening).where(Screening.id == screening_id).options(_eager()))
    if s is not None and user.role == Role.PATIENT:
        owner = db.scalar(select(Patient.user_id).where(Patient.id == s.patient_id))
        if owner != user.id:
            s = None
    if s is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Screening not found")
    return s


def get_accessible_image(db: Session, user: User, image_id: str) -> FundusImage:
    img = db.scalar(select(FundusImage).where(FundusImage.id == image_id).options(
        selectinload(FundusImage.predictions).selectinload(Prediction.reviews).selectinload(DoctorReview.doctor)))
    if img is not None and user.role == Role.PATIENT:
        owner = db.scalar(select(Patient.user_id).join(Screening, Screening.patient_id == Patient.id).where(Screening.id == img.screening_id))
        if owner != user.id:
            img = None
    if img is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found")
    return img


def list_screenings(db: Session, patient_id: str, offset: int, limit: int) -> tuple[list[Screening], int]:
    base = select(Screening).where(Screening.patient_id == patient_id)
    total = db.scalar(select(func.count()).select_from(base.subquery())) or 0
    rows = db.scalars(base.order_by(Screening.examined_at.desc(), Screening.created_at.desc(), Screening.id).offset(offset).limit(limit).options(_eager())).all()
    return list(rows), total


# ---------- ingest ----------

def _ingest(ctx: Ctx, screening: Screening, eye: Eye, dec: DecodedUpload, report: dict | None = None) -> FundusImage:
    """Store one decoded upload and run the quality check (or reuse the report from reject_non_fundus). Does not commit."""
    image_id = new_id()
    sha = hashlib.sha256(dec.data).hexdigest()
    report = report if report is not None else assess_quality(dec.image, ctx.settings.quality)

    prior_eyes = ctx.db.scalars(select(FundusImage.eye).join(Screening, Screening.id == FundusImage.screening_id)
                                .where(Screening.patient_id == screening.patient_id, FundusImage.sha256 == sha)).all()
    if prior_eyes:
        if any(e != eye for e in prior_eyes):
            report["issues"].append({"code": "identical_file_used_for_other_eye", "severity": "warn",
                                     "message": "This exact file was already uploaded for the other eye of this patient. Check the left/right labels."})
        else:
            report["issues"].append({"code": "duplicate_upload", "severity": "warn",
                                     "message": "This exact file was already uploaded for this patient and eye."})
        finalize(report)

    # a new image for the same eye in the same screening is a retake: it supersedes the older one (kept as history)
    ctx.db.execute(update(FundusImage).where(FundusImage.screening_id == screening.id, FundusImage.eye == eye,
                                             FundusImage.is_current.is_(True)).values(is_current=False))
    key = f"{screening.patient_id}/{screening.id}/{image_id}.{dec.extension}"
    ctx.storage.save(key, dec.data)
    img = FundusImage(id=image_id, screening_id=screening.id, eye=eye, is_current=True, storage_key=key,
                      original_filename=(dec.filename or None) and dec.filename[:255], content_type=dec.content_type,
                      size_bytes=len(dec.data), sha256=sha, width=dec.image.size[0], height=dec.image.size[1],
                      uploaded_by=ctx.user.id, quality_status=QualityStatus(report["status"]), quality_report=report,
                      analysis_status=AnalysisStatus.PENDING)
    ctx.db.add(img)
    ctx.db.flush()
    return img


def _analyze(ctx: Ctx, img: FundusImage) -> None:
    """Everything that runs after an upload: the general screening model, then the optional optic disc/cup measurement.
    The measurement is independent of the general result (it never blocks it and is skipped when its weights are absent)."""
    _analyze_general(ctx, img)
    ga = glaucoma_service.analyse_image(ctx, img)
    _check_laterality(ctx, img, ga)


def _check_laterality(ctx: Ctx, img: FundusImage, ga) -> None:
    """Does the picture look like the eye it is labelled as? Warning only. Prefers the optic-disc model's disc position;
    falls back to a brightness heuristic when that model is not installed. Never raises."""
    t = ctx.settings.quality
    if not t.laterality_check or img.quality_status == QualityStatus.FAIL:
        return
    try:
        lat = getattr(ga, "laterality", None)
        if lat is None:                       # no estimate from the disc model (not installed / disc not found): heuristic fallback
            with Image.open(ctx.storage.path(img.storage_key)) as im:
                lat = estimate_laterality(im, t)
            lat["source"] = "image heuristic"
        report = copy.deepcopy(img.quality_report)
        report["metrics"].update(estimated_eye=lat["eye"], laterality_confidence=lat["confidence"], disc_offset=lat["disc_offset"],
                                 laterality_source=lat.get("source"))
        warn = mismatch_issue(img.eye.value, lat, t)
        if warn and not any(i["code"] == warn["code"] for i in report["issues"]):
            report["issues"].append(warn)
            finalize(report)
        img.quality_report = report                                             # re-assign: in-place JSON edits are not tracked
        img.quality_status = QualityStatus(report["status"])
        ctx.db.flush()
    except Exception:
        log.exception("Laterality check failed for image %s", img.id)


def _analyze_general(ctx: Ctx, img: FundusImage) -> None:
    """Run the general (ConvNeXt) model on one image and store the prediction. Never raises: failures are recorded on the image."""
    if img.quality_status == QualityStatus.FAIL:
        img.analysis_status, img.analysis_error = AnalysisStatus.SKIPPED_QUALITY, None
        return
    if ctx.engine is None:
        img.analysis_status, img.analysis_error = AnalysisStatus.PENDING, "model_unavailable"
        return
    try:
        res = ctx.engine.predict_one(ctx.storage.path(img.storage_key))
    except Exception:
        log.exception("Inference failed for image %s", img.id)
        img.analysis_status, img.analysis_error = AnalysisStatus.FAILED, "inference_error"
        return
    info = ctx.engine.info
    pred = Prediction(
        image_id=img.id, model_tag=info.tag, model_weights_sha256=info.weights_sha256, model_meta=info.meta,
        risk_prob=res.risk_prob, risk_abnormal_maxf1=res.risk_abnormal_maxf1, risk_abnormal_screening=res.risk_abnormal_screening,
        risk_confidence=res.risk_confidence, needs_review=res.needs_review, flagged_diseases=res.flagged_diseases,
        disease_probs=res.disease_probs, crop_ok=res.crop_ok, warnings=res.warnings, inference_ms=res.inference_ms,
        embedding=np.asarray(res.embedding, dtype=np.float32).tobytes())
    ctx.db.add(pred)
    img.analysis_status, img.analysis_error = AnalysisStatus.COMPLETED, None
    ctx.db.flush()


_EYE_NAME = {Eye.LEFT: "Left eye", Eye.RIGHT: "Right eye"}


def reject_non_fundus(ctx: Ctx, decoded: dict[Eye, DecodedUpload], named: bool = True) -> dict[Eye, dict]:
    """Refuse uploads that are not retinal photographs (charts, screenshots, posters, blank frames) with HTTP 422, BEFORE the
    database or the image folder is touched, so nothing from a rejected request is stored. Applies to doctors and patients alike
    (both use the same endpoints). A genuine fundus photo of poor quality is NOT rejected here: it is stored and flagged for retake.
    Returns the quality report per eye so that _ingest does not have to compute it again."""
    reports = {eye: assess_quality(dec.image, ctx.settings.quality) for eye, dec in decoded.items()}
    if not ctx.settings.quality.reject_non_fundus:
        return reports
    problems = []
    for eye, rep in reports.items():
        reason = non_fundus_reason(rep)
        if reason:
            problems.append(f"{_EYE_NAME[eye]}: {reason}" if named else reason)
    if problems:
        log.info("Rejected upload by user %s: not a fundus photograph (%s)", ctx.user.id, "; ".join(problems))
        raise HTTPException(422, " ".join(problems) + " Nothing was saved.")
    return reports


def _decode_all(settings: Settings, uploads: dict[Eye, UploadFile]) -> dict[Eye, DecodedUpload]:
    return {eye: decode_upload(f, settings.max_upload_bytes, settings.max_image_pixels, _LABELS[eye]) for eye, f in uploads.items()}


def _cleanup(ctx: Ctx, keys: list[str]) -> None:
    for k in keys:
        try:
            ctx.storage.delete(k)
        except Exception:
            log.exception("Could not remove orphaned file %s", k)


def resolve_examined_at(user: User, patient: Patient, value: datetime | None) -> datetime:
    """Visit date for a new/corrected screening. Only doctors may set it (back-dating historical visits); a naive value is
    read as UTC; it may not be in the future or before the patient's date of birth. None -> now."""
    if value is None:
        return utcnow()
    if user.role != Role.DOCTOR:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only a doctor can set the examination date")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    value = value.astimezone(timezone.utc)
    if value > utcnow() + timedelta(days=1):
        raise HTTPException(422, "examined_at cannot be in the future")
    if value.date() < patient.date_of_birth:
        raise HTTPException(422, "examined_at cannot be before the patient's date of birth")
    return value


def set_examined_at(ctx: Ctx, screening: Screening, value: datetime) -> Screening:
    """Correct the visit date of an existing screening (doctor only). Re-assesses risk because the patient's age at the visit changes."""
    patient = ctx.db.get(Patient, screening.patient_id)
    old = screening.examined_at
    screening.examined_at = resolve_examined_at(ctx.user, patient, value)
    audit(ctx.db, ctx.request, ctx.user.id, "screening.set_examined_at", "screening", screening.id,
          {"old": old.isoformat() if old else None, "new": screening.examined_at.isoformat()})
    ctx.db.commit()
    risk_service.refresh_risk(ctx.db, screening.id, ctx.user.id, "manual")
    ctx.db.commit()
    return get_accessible_screening(ctx.db, ctx.user, screening.id)


def create_screening(ctx: Ctx, patient: Patient, uploads: dict[Eye, UploadFile], clinical: ClinicalIn | None = None,
                     examined_at: datetime | None = None) -> Screening:
    uploads = {e: f for e, f in uploads.items() if f is not None}
    if not uploads:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Provide left_image and/or right_image")
    visit = resolve_examined_at(ctx.user, patient, examined_at)
    decoded = _decode_all(ctx.settings, uploads)  # validate everything BEFORE writing anything
    reports = reject_non_fundus(ctx, decoded)     # ...including 'is this a fundus photo at all?' (422, nothing stored)

    # Phase 1: durably store screening + images + quality reports (no model involved).
    keys: list[str] = []
    try:
        screening = Screening(patient_id=patient.id, created_by=ctx.user.id, examined_at=visit)
        ctx.db.add(screening)
        ctx.db.flush()
        for eye in (Eye.LEFT, Eye.RIGHT):
            if eye in decoded:
                keys.append(_ingest(ctx, screening, eye, decoded[eye], reports[eye]).storage_key)
        if clinical is not None:                       # same transaction as the screening: both stored or neither
            risk_service.save_clinical(ctx.db, screening, clinical, ctx.user, ctx.request)
        ctx.db.commit()
    except Exception:
        ctx.db.rollback()
        _cleanup(ctx, keys)
        raise

    # Phase 2: model inference. Images are already safe; a failure here leaves them 'pending'/'failed' and re-analysable.
    images = list(ctx.db.scalars(select(FundusImage).where(FundusImage.screening_id == screening.id).order_by(FundusImage.eye)))
    for img in images:
        _analyze(ctx, img)
    risk_service.refresh_risk(ctx.db, screening.id, ctx.user.id, "screening_created")   # image output + clinical -> Low/Moderate/High
    audit(ctx.db, ctx.request, ctx.user.id, "screening.create", "screening", screening.id,
          {"patient_id": patient.id, "images": [{"id": i.id, "eye": i.eye.value, "quality": i.quality_status.value,
                                                  "analysis": i.analysis_status.value} for i in images]})
    ctx.db.commit()
    return get_accessible_screening(ctx.db, ctx.user, screening.id)


def add_image(ctx: Ctx, screening: Screening, eye: Eye, upload: UploadFile) -> FundusImage:
    dec = decode_upload(upload, ctx.settings.max_upload_bytes, ctx.settings.max_image_pixels, "image")
    report = reject_non_fundus(ctx, {eye: dec}, named=False)[eye]     # 422 before anything is stored; the current image is left untouched
    keys: list[str] = []
    try:
        img = _ingest(ctx, screening, eye, dec, report)
        keys.append(img.storage_key)
        ctx.db.commit()
    except Exception:
        ctx.db.rollback()
        _cleanup(ctx, keys)
        raise
    img = get_accessible_image(ctx.db, ctx.user, img.id)
    _analyze(ctx, img)
    risk_service.refresh_risk(ctx.db, screening.id, ctx.user.id, "image_added")
    audit(ctx.db, ctx.request, ctx.user.id, "image.upload", "image", img.id,
          {"screening_id": screening.id, "eye": eye.value, "quality": img.quality_status.value, "analysis": img.analysis_status.value})
    ctx.db.commit()
    return get_accessible_image(ctx.db, ctx.user, img.id)


def reanalyze(ctx: Ctx, img: FundusImage) -> FundusImage:
    """Doctor-triggered re-run (e.g. model was unavailable, or a new model version was installed)."""
    if img.quality_status == QualityStatus.FAIL:
        raise HTTPException(status.HTTP_409_CONFLICT, "Image failed the quality check; ask for a retake instead")
    if ctx.engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not available")
    _analyze_general(ctx, img)     # general model only: re-running it must not touch optic disc/cup measurements or their reviews
    risk_service.refresh_risk(ctx.db, img.screening_id, ctx.user.id, "reanalysis")
    audit(ctx.db, ctx.request, ctx.user.id, "image.reanalyze", "image", img.id, {"analysis": img.analysis_status.value})
    ctx.db.commit()
    return get_accessible_image(ctx.db, ctx.user, img.id)


def gradcam(ctx: Ctx, img: FundusImage, target: str) -> tuple[Prediction, GradCamResult]:
    """Attention map for the image's latest prediction. Doctor-only (enforced by the router).

    Refuses when the map would not describe the stored prediction: no completed analysis, a failed crop step, or the loaded
    weights differ from the ones that produced the prediction (re-run the analysis first)."""
    if ctx.engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not available")
    if not isinstance(ctx.engine, Explainer):
        raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "The installed model does not support attention maps")
    latest = img.predictions[0] if img.predictions else None
    if latest is None or img.analysis_status != AnalysisStatus.COMPLETED:
        raise HTTPException(status.HTTP_409_CONFLICT, "This image has no completed analysis")
    if not latest.crop_ok:
        raise HTTPException(status.HTTP_409_CONFLICT, "No fundus region was found in this image; an attention map would be meaningless")
    if latest.model_weights_sha256 != ctx.engine.info.weights_sha256:
        raise HTTPException(status.HTTP_409_CONFLICT, "This prediction was made with a different model version; re-run the analysis first")
    allowed = [RISK_TARGET, *ctx.engine.info.core_classes]
    if target not in allowed:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"target must be one of: {', '.join(allowed)} (only validated classes are offered)")
    try:
        res = ctx.engine.explain_one(ctx.storage.path(img.storage_key), target)
    except Exception:
        log.exception("Grad-CAM failed for image %s", img.id)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Could not generate the attention map")
    audit(ctx.db, ctx.request, ctx.user.id, "image.gradcam", "image", img.id, {"prediction_id": latest.id, "target": target})
    ctx.db.commit()
    return latest, res

