from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["answered", "unknown", "declined"]


class AnswerIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: str = Field(max_length=64)
    eye: Literal["right", "left"] | None = None
    status: Status = "answered"
    value: Any = None


class AnswersIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answers: list[AnswerIn] = Field(min_length=1, max_length=25)


class OptionOut(BaseModel):
    value: str
    label: str


class ItemOut(BaseModel):
    question_id: str
    eye: str | None
    field: str | None
    stage: str
    text: str
    help: str | None
    type: str
    options: list[OptionOut]
    unit: str | None
    min: float | None
    max: float | None
    answerable_by: str
    can_answer: bool
    state: str
    value: Any
    source: str | None
    required_by_risk: bool
    unknown_allowed: bool
    reason: str
    image_reason: str | None
    boosted: bool
    evidence: str


class UrgentOut(BaseModel):
    active: bool
    advice: str
    evidence: str
    flags: list[dict[str, str]]
    acknowledged: bool | None = None          # only filled for doctors
    note: str | None = None


class ProgressOut(BaseModel):
    answered: int
    unknown: int
    pending: int
    total: int
    percent: int


class PlanOut(BaseModel):
    screening_id: str
    rules_version: str
    rules_sha256: str
    rules_status: str
    role: str
    next: list[ItemOut]
    items: list[ItemOut]
    progress: ProgressOut
    complete: bool
    complete_for_role: bool
    awaiting_other_role: int
    urgent: UrgentOut | None
    risk_gaps: list[str]
    changed_fields: list[str] = []
    disclaimer: str


class AnswerHistoryOut(BaseModel):
    id: str
    question_id: str
    eye: str | None
    status: str
    value: Any
    asked_reason: str | None
    answered_by: str | None
    answered_by_name: str | None = None
    answered_role: str
    rules_sha256: str
    created_at: datetime
    is_current: bool


class AckIn(BaseModel):
    comment: str | None = Field(None, max_length=2000)


class UrgentCaseOut(BaseModel):
    screening_id: str
    patient_id: str
    patient_name: str
    medical_record_number: str | None
    flags: list[str]
    reported_at: datetime
    acknowledged: bool
