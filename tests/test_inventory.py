from src.mrm.inventory import ModelMetadata, list_models, register_model, register_version, set_status
from src.mrm.tiering import assess


def test_register_and_list(engine):
    mid = register_model(
        engine,
        ModelMetadata(
            name="credit_scorecard_v1",
            owner="risk-modeling",
            business_use_case="approve/deny credit card applications",
            tier="tier_1",
            pii_scope="ssn+income",
        ),
    )
    rows = list_models(engine)
    assert len(rows) == 1
    assert rows[0]["id"] == mid
    assert rows[0]["tier"] == "tier_1"


def test_register_duplicate_raises(engine):
    register_model(
        engine,
        ModelMetadata(name="m1", owner="o", business_use_case="uc"),
    )
    import pytest
    with pytest.raises(ValueError):
        register_model(
            engine,
            ModelMetadata(name="m1", owner="o", business_use_case="uc"),
        )


def test_register_version_and_status(engine):
    mid = register_model(
        engine,
        ModelMetadata(name="m2", owner="o", business_use_case="uc"),
    )
    vid = register_version(engine, model_id=mid, version="1.0.0",
                           mlflow_run_id="abc123")
    assert vid > 0
    set_status(engine, mid, "under_review")
    assert list_models(engine)[0]["status"] == "under_review"


def test_tier_assessment_high_materiality():
    r = assess({
        "drives_credit_decision": True,
        "drives_pricing": False,
        "regulatory_capital": False,
        "customer_facing": True,
        "monetary_impact_gt_1m": True,
        "pii_scope": True,
        "automated_action": True,
    })
    # 3 + 2 + 2 + 1 + 1 = 9 -> tier_1
    assert r.tier == "tier_1"
    assert r.challenger_required is True
    assert "validator" in r.required_signoffs
