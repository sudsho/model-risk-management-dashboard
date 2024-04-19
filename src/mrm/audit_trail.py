"""Append-only, hash-chained audit log.

Every row's row_hash = sha256(prev_hash || canonical_json(payload)).
On write we look up the last row and set prev_hash accordingly. Tamper
attempts are detectable by re-walking the chain.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional

from sqlalchemy import select

from .store import AuditEvent, session_scope


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()


def _hash(prev: str | None, payload: dict) -> str:
    h = hashlib.sha256()
    h.update((prev or "").encode())
    h.update(_canonical(payload))
    return h.hexdigest()


def append(
    engine,
    actor: str,
    action: str,
    subject_type: str,
    subject_id: int,
    payload: Optional[dict] = None,
) -> int:
    payload = payload or {}
    with session_scope(engine) as s:
        last = s.execute(
            select(AuditEvent).order_by(AuditEvent.id.desc()).limit(1)
        ).scalar()
        prev = last.row_hash if last else None
        row_hash = _hash(prev, payload)
        row = AuditEvent(
            actor=actor,
            action=action,
            subject_type=subject_type,
            subject_id=subject_id,
            payload=payload,
            prev_hash=prev,
            row_hash=row_hash,
        )
        s.add(row)
        s.flush()
        return row.id
