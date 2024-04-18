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


def advance(
    engine,
    validation_id: int,
    to_status: str,
    role: str,
    approver: str,
    decision: str = "approve",
    comment: str | None = None,
) -> str:
    """Move a validation to a new status and record a signoff.

    Raises WorkflowError if the transition is illegal.
    """
    if decision not in {"approve", "reject", "defer"}:
        raise WorkflowError(f"bad decision {decision!r}")

    with session_scope(engine) as s:
        v = s.get(Validation, validation_id)
        if not v:
            raise LookupError(f"validation {validation_id} not found")
        allowed = ALLOWED_TRANSITIONS.get(v.status, set())
        if to_status not in allowed:
            raise WorkflowError(
                f"illegal transition {v.status!r} -> {to_status!r}"
            )
        v.status = to_status
        s.add(
            Signoff(
                validation_id=validation_id,
                role=role,
                approver=approver,
                decision=decision,
                comment=comment,
                signed_at=datetime.utcnow(),
            )
        )
    return to_status


def signoff_history(engine, validation_id: int) -> list[dict]:
    with session_scope(engine) as s:
        rows = s.execute(
            select(Signoff).where(Signoff.validation_id == validation_id)
                          .order_by(Signoff.signed_at.asc())
        ).scalars().all()
        return [
            {
                "id": r.id,
                "role": r.role,
                "approver": r.approver,
                "decision": r.decision,
                "comment": r.comment,
                "signed_at": r.signed_at.isoformat() if r.signed_at else None,
            }
            for r in rows
        ]


def submit_for_validation(engine, validation_id: int, owner: str) -> str:
    return advance(
        engine, validation_id, "submitted_for_validation",
        role="model_owner", approver=owner,
    )


def validator_approve(engine, validation_id: int, validator: str, comment: str | None = None) -> str:
    return advance(
        engine, validation_id, "validator_approved",
        role="validator", approver=validator, comment=comment,
    )


def stakeholder_approve(engine, validation_id: int, stakeholder: str, comment: str | None = None) -> str:
    return advance(
        engine, validation_id, "stakeholder_approved",
        role="stakeholder", approver=stakeholder, comment=comment,
    )


def promote_to_production(engine, validation_id: int, approver: str) -> str:
    return advance(
        engine, validation_id, "production",
        role="release_manager", approver=approver,
    )
