"""Validator sign-off workflow.

State machine:

  draft
    -> submitted_for_validation      (owner submits)
        -> under_validator_review    (validator picks up)
            -> validator_approved     (validator OKs)
                -> stakeholder_approved   (business stakeholder OKs)
                    -> production          (deployed)
            -> rejected                (validator rejects, back to draft)

We keep it small on purpose. The audit_trail module records every
transition; nothing here mutates state without going through advance().
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import select

from .store import Signoff, Validation, session_scope


ALLOWED_TRANSITIONS = {
    "draft": {"submitted_for_validation"},
    "submitted_for_validation": {"under_validator_review", "draft"},
    "under_validator_review": {"validator_approved", "rejected"},
    "validator_approved": {"stakeholder_approved", "rejected"},
    "stakeholder_approved": {"production", "rejected"},
    "rejected": {"draft"},
    "production": {"retired"},
    "retired": set(),
}


class WorkflowError(ValueError):
    pass


def _current_status(session, validation_id: int) -> str:
    row = session.get(Validation, validation_id)
    if not row:
        raise LookupError(f"validation {validation_id} not found")
    return row.status
