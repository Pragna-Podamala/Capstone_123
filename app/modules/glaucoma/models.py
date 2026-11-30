"""Optic disc/cup measurement records.

glaucoma_analyses  one row per automatic measurement of one image. The AI values (ai_vcdr, ai_quality_status, reasons,
                   features) are written once and never changed (enforced below). A newer measurement of the same image
                   supersedes the old one (is_current) but the old row and its reviews are kept as history.
glaucoma_reviews   append-only doctor decisions on one analysis, with the doctor's own optional VCDR measurement.
Neither value is ground truth: the AI value is a model output, the doctor value is a person's estimate.
"""
from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Index, Integer, String, Text, event, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base, UTCDateTime, new_id, utcnow
from app.modules.auth.models import User  # noqa: F401  (relationship target)


class GlaucomaDecision(str, enum.Enum):
    AGREE = "agree"                  # doctor accepts the AI value as it is
    DISAGREE = "disagree"            # doctor rejects it and supplies their own VCDR (required)
    NEEDS_RETAKE = "needs_retake"    # outline/image unusable; no value


class GlaucomaAnalysis(Base):
    __tablename__ = "glaucoma_analyses"
    __table_args__ = (
        Index("ix_glaucoma_analyses_image", "image_id", "created_at"),
        # at most one current analysis per image, enforced by the database
        Index("uq_glaucoma_one_current_per_image", "image_id", unique=True,
              sqlite_where=text("is_current = 1"), postgresql_where=text("is_current")),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    image_id: Mapped[str] = mapped_column(ForeignKey("fundus_images.id", ondelete="RESTRICT"), index=True)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True)
    trigger: Mapped[str] = mapped_column(String(16), default="upload")     # upload | doctor_rerun
    created_by: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    # ---- AI output: immutable ----
    ai_quality_status: Mapped[str] = mapped_column(String(10))            # ok | review | fail | error
    reasons: Mapped[list] = mapped_column(JSON, default=list)             # plain-language reasons for review/fail/error
    ai_vcdr: Mapped[float | None] = mapped_column(Float)                  # None when status is fail/error
    features: Mapped[dict] = mapped_column(JSON, default=dict)            # numbers behind the status (areas, ratios, ...)

    # ---- provenance ----
    mask_key: Mapped[str | None] = mapped_column(String(200))             # label PNG in image storage (0 bg / 1 disc / 2 cup)
    canvas_w: Mapped[int | None] = mapped_column(Integer)
    canvas_h: Mapped[int | None] = mapped_column(Integer)
    scale: Mapped[float | None] = mapped_column(Float)
    box: Mapped[list | None] = mapped_column(JSON)
    model_tag: Mapped[str] = mapped_column(String(64))
    model_weights_sha256: Mapped[str] = mapped_column(String(64))
    config_sha256: Mapped[str] = mapped_column(String(64))
    inference_ms: Mapped[int | None] = mapped_column(Integer)

    reviews: Mapped[list["GlaucomaReview"]] = relationship(
        back_populates="analysis", order_by="GlaucomaReview.created_at.desc()", lazy="selectin")


class GlaucomaReview(Base):
    __tablename__ = "glaucoma_reviews"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("glaucoma_analyses.id", ondelete="RESTRICT"), index=True)
    doctor_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    decision: Mapped[str] = mapped_column(String(16))              # agree | disagree | needs_retake (GlaucomaDecision)
    doctor_vcdr: Mapped[float | None] = mapped_column(Float)              # the doctor's own measurement, if given
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    analysis: Mapped[GlaucomaAnalysis] = relationship(back_populates="reviews")
    doctor: Mapped["User | None"] = relationship("User", lazy="selectin")


_AI_FIELDS = ("ai_vcdr", "ai_quality_status", "reasons", "features")


@event.listens_for(GlaucomaAnalysis, "before_update")
def _ai_values_are_immutable(mapper, connection, target):
    from sqlalchemy import inspect as sa_inspect
    st = sa_inspect(target)
    for f in _AI_FIELDS:
        if st.attrs[f].history.has_changes():
            raise ValueError(f"glaucoma_analyses.{f} is the original AI output and can never be modified; create a new analysis instead")


@event.listens_for(GlaucomaReview, "before_update")
@event.listens_for(GlaucomaReview, "before_delete")
def _reviews_are_append_only(mapper, connection, target):
    raise ValueError("glaucoma_reviews is append-only; add a new review instead")


def check_legacy_schema(db_engine) -> None:
    """The first draft of this module (never part of OphthaScreen releases) used different column names. create_all cannot alter
    an existing table, so fail early with a clear instruction instead of obscure SQL errors later."""
    from sqlalchemy import inspect as sa_inspect
    insp = sa_inspect(db_engine)
    if not insp.has_table("glaucoma_analyses"):
        return
    cols = {c["name"] for c in insp.get_columns("glaucoma_analyses")}
    if "ai_vcdr" not in cols:
        raise RuntimeError("This database has the draft 'glaucoma_analyses' table (columns vcdr/status). Back up the file, then drop the "
                           "tables 'glaucoma_reviews' and 'glaucoma_analyses' (they only hold derived measurements) and restart.")
