"""Model inventory: register and list models with SR 11-7 metadata.

Every production or candidate model must land here first. The registry
is the single source of truth for tier, ownership, PII scope, retention.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Iterable, Optional

from sqlalchemy import select

from .store import Model, ModelVersion, session_scope


@dataclass
class ModelMetadata:
    name: str
    owner: str
    business_use_case: str
    tier: str = "tier_3"
    pii_scope: str = "none"
    retention_days: int = 1825

    def as_dict(self) -> dict:
        return asdict(self)


def register_model(engine, meta: ModelMetadata) -> int:
    """Insert a new model. Returns model id.

    Duplicate name raises. The caller (usually a validator) is expected
    to have run tier assessment before calling this.
    """
    with session_scope(engine) as s:
        existing = s.execute(select(Model).where(Model.name == meta.name)).scalar()
        if existing:
            raise ValueError(f"model '{meta.name}' already registered (id={existing.id})")
        row = Model(
            name=meta.name,
            owner=meta.owner,
            business_use_case=meta.business_use_case,
            tier=meta.tier,
            pii_scope=meta.pii_scope,
            retention_days=meta.retention_days,
            status="draft",
            created_at=datetime.utcnow(),
        )
        s.add(row)
        s.flush()
        return row.id


def register_version(
    engine,
    model_id: int,
    version: str,
    mlflow_run_id: Optional[str] = None,
    artifact_uri: Optional[str] = None,
    training_data_ref: Optional[str] = None,
) -> int:
    with session_scope(engine) as s:
        row = ModelVersion(
            model_id=model_id,
            version=version,
            mlflow_run_id=mlflow_run_id,
            artifact_uri=artifact_uri,
            training_data_ref=training_data_ref,
        )
        s.add(row)
        s.flush()
        return row.id


def list_models(engine, tier: Optional[str] = None) -> list[dict]:
    with session_scope(engine) as s:
        q = select(Model)
        if tier:
            q = q.where(Model.tier == tier)
        rows = s.execute(q).scalars().all()
        return [
            {
                "id": r.id,
                "name": r.name,
                "owner": r.owner,
                "tier": r.tier,
                "status": r.status,
                "pii_scope": r.pii_scope,
                "business_use_case": r.business_use_case,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]


def list_versions(engine, model_id: int) -> list[dict]:
    with session_scope(engine) as s:
        rows = s.execute(
            select(ModelVersion).where(ModelVersion.model_id == model_id)
        ).scalars().all()
        return [
            {
                "id": r.id,
                "version": r.version,
                "mlflow_run_id": r.mlflow_run_id,
                "artifact_uri": r.artifact_uri,
                "trained_at": r.trained_at.isoformat() if r.trained_at else None,
            }
            for r in rows
        ]


def set_status(engine, model_id: int, status: str) -> None:
    if status not in {"draft", "under_review", "approved", "production", "retired"}:
        raise ValueError(f"bad status {status!r}")
    with session_scope(engine) as s:
        row = s.get(Model, model_id)
        if not row:
            raise LookupError(f"no model with id {model_id}")
        row.status = status
