"""Doctor's own judgement of a patient's trend, stored next to what the system computed at that moment.
Append-only (a correction is a new row). Used to measure how often the system and clinicians agree."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, UTCDateTime, new_id, utcnow


class TrendReview(Base):
    __tablename__ = "trend_reviews"
    __table_args__ = (Index("ix_trend_reviews_patient_scope", "patient_id", "scope"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    patient_id: Mapped[str] = mapped_column(ForeignKey("patients.id", ondelete="RESTRICT"), index=True)
    scope: Mapped[str] = mapped_column(String(16))                  # patient | right | left
    doctor_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    system_direction: Mapped[str] = mapped_column(String(20))       # what the rules said at that moment (computed server-side)
    doctor_direction: Mapped[str] = mapped_column(String(20))
    comment: Mapped[str | None] = mapped_column(Text)
    rules_sha256: Mapped[str] = mapped_column(String(64))
    n_visits: Mapped[int] = mapped_column(Integer, default=0)
    last_examined_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
