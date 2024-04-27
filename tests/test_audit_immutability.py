from sqlalchemy import update

from src.mrm.audit_trail import append, read, verify_chain
from src.mrm.store import AuditEvent, session_scope


def test_chain_ok_after_appends(engine):
    for i in range(5):
        append(engine, actor="alice", action="model.create",
               subject_type="model", subject_id=i,
               payload={"i": i, "note": "seeded"})
    ok, bad = verify_chain(engine)
    assert ok is True and bad is None
    events = read(engine, limit=10)
    assert len(events) == 5
    assert events[0]["row_hash"] != events[-1]["row_hash"]


def test_tampering_breaks_chain(engine):
    append(engine, actor="alice", action="signoff.approve",
           subject_type="validation", subject_id=1, payload={"role": "validator"})
    append(engine, actor="bob", action="signoff.approve",
           subject_type="validation", subject_id=1, payload={"role": "stakeholder"})

    # Now tamper: rewrite an existing row's payload without recomputing hash.
    with session_scope(engine) as s:
        s.execute(update(AuditEvent).where(AuditEvent.id == 1).values(
            payload={"role": "attacker"}))
    ok, bad = verify_chain(engine)
    assert ok is False
    assert bad == 1
