import pytest

from src.mrm.inventory import ModelMetadata, register_model, register_version
from src.mrm.signoff import (
    WorkflowError,
    advance,
    promote_to_production,
    signoff_history,
    stakeholder_approve,
    submit_for_validation,
    validator_approve,
)
from src.mrm.store import Validation, session_scope


def _seed_validation(engine):
    mid = register_model(engine, ModelMetadata(name="m", owner="o", business_use_case="uc"))
    vid = register_version(engine, mid, "1.0.0")
    with session_scope(engine) as s:
        v = Validation(version_id=vid, validator="alice", report={}, status="draft")
        s.add(v)
        s.flush()
        return v.id


def test_happy_path(engine):
    vid = _seed_validation(engine)
    assert submit_for_validation(engine, vid, owner="jane") == "submitted_for_validation"
    assert advance(engine, vid, "under_validator_review", role="validator", approver="alice") == "under_validator_review"
    assert validator_approve(engine, vid, "alice") == "validator_approved"
    assert stakeholder_approve(engine, vid, "bob") == "stakeholder_approved"
    assert promote_to_production(engine, vid, "carol") == "production"
    hist = signoff_history(engine, vid)
    assert len(hist) == 5
    assert hist[-1]["role"] == "release_manager"


def test_illegal_transition(engine):
    vid = _seed_validation(engine)
    with pytest.raises(WorkflowError):
        validator_approve(engine, vid, "alice")  # cannot approve from draft


def test_bad_decision(engine):
    vid = _seed_validation(engine)
    submit_for_validation(engine, vid, owner="jane")
    with pytest.raises(WorkflowError):
        advance(engine, vid, "under_validator_review", role="validator",
                approver="alice", decision="thumbsup")
