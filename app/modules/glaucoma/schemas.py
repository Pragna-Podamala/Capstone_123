from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

NOTE = ("Research prototype. Automatic optic disc/cup outlines and a vertical cup-to-disc ratio (VCDR) for a clinician to "
        "check. This is a measurement, not a diagnosis, and it has not been clinically validated. Neither the automatic "
        "value nor a doctor-entered value is treated as confirmed ground truth.")


class ReviewIn(BaseModel):
    decision: Literal["agree", "disagree", "needs_retake"]
    doctor_vcdr: float | None = Field(None, ge=0.0, le=1.0, allow_inf_nan=False, description="The doctor's own VCDR measurement")
    comment: str | None = Field(None, max_length=2000)

    @model_validator(mode="after")
    def _rules(self):
        if self.decision == "disagree" and self.doctor_vcdr is None:
            raise ValueError("doctor_vcdr is required when you disagree (it is your corrected measurement)")
        if self.decision == "needs_retake" and self.doctor_vcdr is not None:
            raise ValueError("doctor_vcdr must be empty when the image needs a retake")
        return self


class ReviewOut(BaseModel):
    id: str
    decision: str
    doctor_vcdr: float | None
    vcdr_difference: float | None = Field(None, description="doctor_vcdr - ai_vcdr (both present)")
    comment: str | None
    doctor_name: str | None
    created_at: datetime


class AnalysisOut(BaseModel):
    id: str
    image_id: str
    is_current: bool
    created_at: datetime
    trigger: str
    # --- AI (immutable) ---
    ai_vcdr: float | None
    ai_quality_status: str                      # ok | review | fail | error
    reasons: list[str]
    features: dict
    model_tag: str
    has_masks: bool
    # --- doctor (from the newest review) ---
    doctor_review_status: Literal["pending", "agreed", "disagreed", "needs_retake"]
    doctor_vcdr: float | None
    vcdr_difference: float | None
    latest_review: ReviewOut | None
    review_history: list[ReviewOut]


class EyeOut(BaseModel):
    image_id: str
    current: AnalysisOut | None
    previous: list[AnalysisOut] = []            # superseded measurements of this image, with their reviews kept
    clinical_record_cdr: float | None = Field(None, description="Doctor-entered on the Clinical tab. Separate field; may not be vertical; not linked to the values above.")


class GlaucomaScreeningOut(BaseModel):
    screening_id: str
    model_available: bool
    eyes: dict[str, EyeOut | None]
    note: str = NOTE


class RerunOut(BaseModel):
    created: bool
    reason: str
    analysis: AnalysisOut


class AgreementOut(BaseModel):
    analyses_total: int
    pending: int
    decisions: dict[str, int]
    paired: dict | None
    by_ai_status: dict[str, int]
    caveats: list[str]
