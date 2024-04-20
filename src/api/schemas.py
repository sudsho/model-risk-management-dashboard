"""Pydantic v2 request / response schemas for the MRM API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class Health(BaseModel):
    status: str
    db: bool


class ModelIn(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    owner: str
    business_use_case: str
    tier: str = "tier_3"
    pii_scope: str = "none"
    retention_days: int = 1825


class ModelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    owner: str
    business_use_case: str
    tier: str
    status: str
    pii_scope: str
    created_at: Optional[datetime] = None


class TierAssessmentIn(BaseModel):
    answers: dict[str, bool]


class TierAssessmentOut(BaseModel):
    tier: str
    score: int
    label: str
    required_signoffs: list[str]
    challenger_required: bool
    review_cadence_months: int


class ValidationIn(BaseModel):
    model_version_id: int
    validator: str
    report: dict[str, Any]


class ValidationOut(BaseModel):
    id: int
    model_version_id: int
    validator: Optional[str]
    status: str
    overall_verdict: Optional[str] = None


class ChallengerIn(BaseModel):
    y_true: list[int]
    champion_score: list[float]
    challenger_score: list[float]
    cutoff: float = 0.5


class DriftIn(BaseModel):
    model_id: int
    reference_records: list[dict[str, Any]]
    current_records: list[dict[str, Any]]
    reference_scores: Optional[list[float]] = None
    current_scores: Optional[list[float]] = None


class SignoffIn(BaseModel):
    validation_id: int
    to_status: str
    role: str
    approver: str
    decision: str = "approve"
    comment: Optional[str] = None
