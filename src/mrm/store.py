"""Postgres schema for the MRM registry.

Tables:
  models          one row per registered model (business identity)
  model_versions  one row per trained artifact of a model
  validations     validation report attached to a version
  signoffs        approvals recorded against a validation
  drift_reports   Evidently reports on production traffic
  alerts          drift or performance alerts raised
  audit_events    append-only trail of validator/reviewer actions
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator

from sqlalchemy import (
    Column, DateTime, Enum, ForeignKey, Integer, JSON, String, Text,
    UniqueConstraint, create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker


class Base(DeclarativeBase):
    pass


class Model(Base):
    __tablename__ = "models"
    id = Column(Integer, primary_key=True)
    name = Column(String(128), unique=True, nullable=False)
    owner = Column(String(128), nullable=False)
    business_use_case = Column(Text, nullable=False)
    tier = Column(String(16), nullable=False, default="tier_3")
    pii_scope = Column(String(64), default="none")
    retention_days = Column(Integer, default=1825)  # 5 years default
    status = Column(String(32), default="draft")
    created_at = Column(DateTime, default=datetime.utcnow)

    versions = relationship("ModelVersion", back_populates="model",
                            cascade="all, delete-orphan")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id = Column(Integer, primary_key=True)
    model_id = Column(Integer, ForeignKey("models.id"), nullable=False)
    version = Column(String(32), nullable=False)
    mlflow_run_id = Column(String(64))
    artifact_uri = Column(Text)
    training_data_ref = Column(Text)
    trained_at = Column(DateTime, default=datetime.utcnow)

    model = relationship("Model", back_populates="versions")
    validations = relationship("Validation", back_populates="version",
                               cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("model_id", "version", name="uq_model_version"),
    )


class Validation(Base):
    __tablename__ = "validations"
    id = Column(Integer, primary_key=True)
    version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=False)
    validator = Column(String(128))
    report = Column(JSON, nullable=False)
    status = Column(String(32), default="draft")
    created_at = Column(DateTime, default=datetime.utcnow)

    version = relationship("ModelVersion", back_populates="validations")


class Signoff(Base):
    __tablename__ = "signoffs"
    id = Column(Integer, primary_key=True)
    validation_id = Column(Integer, ForeignKey("validations.id"), nullable=False)
    role = Column(String(64), nullable=False)
    approver = Column(String(128), nullable=False)
    decision = Column(String(16), nullable=False)  # approve/reject/defer
    comment = Column(Text)
    signed_at = Column(DateTime, default=datetime.utcnow)


class DriftReport(Base):
    __tablename__ = "drift_reports"
    id = Column(Integer, primary_key=True)
    model_id = Column(Integer, ForeignKey("models.id"), nullable=False)
    window_start = Column(DateTime, nullable=False)
    window_end = Column(DateTime, nullable=False)
    report = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True)
    model_id = Column(Integer, ForeignKey("models.id"), nullable=False)
    severity = Column(String(16), nullable=False)  # info/warn/critical
    category = Column(String(64), nullable=False)  # feature_drift/pred_drift/...
    message = Column(Text, nullable=False)
    payload = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    resolved_at = Column(DateTime)


class AuditEvent(Base):
    """Append-only. Never update, never delete."""
    __tablename__ = "audit_events"
    id = Column(Integer, primary_key=True)
    actor = Column(String(128), nullable=False)
    action = Column(String(64), nullable=False)
    subject_type = Column(String(64), nullable=False)
    subject_id = Column(Integer, nullable=False)
    payload = Column(JSON)
    prev_hash = Column(String(64))
    row_hash = Column(String(64))
    created_at = Column(DateTime, default=datetime.utcnow)


def get_engine(url: str | None = None):
    url = url or os.getenv("MRM_DB_URL", "sqlite:///mrm.db")
    return create_engine(url, future=True)


def init_db(engine) -> None:
    Base.metadata.create_all(engine)


@contextmanager
def session_scope(engine) -> Iterator[Session]:
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()
