"""Stored answers of the adaptive intake. Append-only: a changed answer is a new row; the newest (is_current) row wins.

Answers to clinical questions are ALSO written into ClinicalRecord (the one source the risk rules read). This table keeps
what the clinical record cannot: who answered, when, in which role, why the question was asked, under which rules hash,
'not sure' / 'prefer not to say' (distinct from 'never asked'), and the answers that are history only (not risk inputs).
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, Boolean, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, UTCDateTime, new_id, utcnow


class IntakeAnswer(Base):
    __tablename__ = "intake_answers"
    __table_args__ = (Index("ix_intake_answers_current", "screening_id", "question_id", "eye", "is_current"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    screening_id: Mapped[str] = mapped_column(ForeignKey("screenings.id", ondelete="RESTRICT"), index=True)
    question_id: Mapped[str] = mapped_column(String(64))
    eye: Mapped[str | None] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(16))                 # answered | unknown | declined
    value: Mapped[object | None] = mapped_column(JSON)
    asked_reason: Mapped[str | None] = mapped_column(String(300))   # why it was asked at that moment (may mention the image: doctors only)
    answered_by: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    answered_role: Mapped[str] = mapped_column(String(16))
    rules_sha256: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True)


class IntakeUrgentAck(Base):
    """A doctor's acknowledgement of the urgent warning-symptom answers of one screening. Append-only."""
    __tablename__ = "intake_urgent_acks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    screening_id: Mapped[str] = mapped_column(ForeignKey("screenings.id", ondelete="RESTRICT"), index=True)
    doctor_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
