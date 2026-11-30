from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Direction = Literal["improving", "stable", "worsening", "mixed", "inconclusive", "insufficient_data"]
DoctorDirection = Literal["improving", "stable", "worsening", "mixed", "inconclusive"]
Scope = Literal["patient", "right", "left"]


class SignalTrendOut(BaseModel):
    signal: str
    label: str
    unit: str
    state: str
    confidence: str | None
    n_points: int
    span_days: float | None
    first_value: float | None
    last_value: float | None
    net_change: float | None
    change: float | None
    slope_per_year: float | None
    fit_first: float | None
    fit_last: float | None
    mdc: float
    mdc_status: str
    evidence: str
    method: str
    p_value: float | None
    pair_agreement: float | None
    residual_sd: float | None
    reason: str
    points: list[dict[str, Any]]
    excluded: list[dict[str, Any]]


class EyeTrendOut(BaseModel):
    eye: str
    direction: Direction
    confidence: str | None
    n_visits: int
    first_examined: str | None
    last_examined: str | None
    summary: str
    signals: dict[str, SignalTrendOut]
    tiers: list[dict[str, Any]]
    tier_change: str
    deciding_signals: list[str]


class TrendOut(BaseModel):
    patient_id: str
    computed_at: datetime
    rules_version: str
    rules_sha256: str
    rules_status: str
    direction: Direction
    driven_by: str | None
    current_tier: str | None
    summary: str
    eyes: dict[str, EyeTrendOut]
    notes: list[str]
    warnings: list[str]
    disclaimer: str
    evidence_legend: dict[str, str]


class TrendReviewIn(BaseModel):
    scope: Scope = "patient"
    doctor_direction: DoctorDirection
    comment: str | None = Field(None, max_length=2000)


class TrendReviewOut(BaseModel):
    id: str
    patient_id: str
    scope: Scope
    doctor_id: str | None
    doctor_name: str | None = None
    system_direction: Direction
    doctor_direction: DoctorDirection
    agrees: bool
    comment: str | None
    rules_sha256: str
    n_visits: int
    created_at: datetime


class AgreementOut(BaseModel):
    n_reviews: int                       # latest review per (patient, scope)
    n_scored: int                        # excluding cases where the system had insufficient data
    n_insufficient: int
    raw_agreement: float | None
    cohens_kappa: float | None
    matrix: dict[str, dict[str, int]]    # system label -> doctor label -> count
    note: str
