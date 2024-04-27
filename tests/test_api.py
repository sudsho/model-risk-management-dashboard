import os
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path):
    db = tmp_path / "api.db"
    os.environ["MRM_DB_URL"] = f"sqlite:///{db}"
    # reset engine cache
    from src.api import main as api_main
    api_main._engine = None
    return TestClient(api_main.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["db"] is True


def test_create_and_list_models(client):
    r = client.post("/models", json={
        "name": "credit_v1",
        "owner": "risk",
        "business_use_case": "credit card approvals",
        "tier": "tier_1",
    })
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "credit_v1"

    r = client.get("/models")
    assert r.status_code == 200
    assert len(r.json()) == 1


def test_tier_endpoint(client):
    r = client.post("/tier", json={"answers": {
        "drives_credit_decision": True,
        "regulatory_capital": True,
        "customer_facing": True,
    }})
    assert r.status_code == 200
    body = r.json()
    assert body["tier"] in {"tier_1", "tier_2", "tier_3"}


def test_challenger_endpoint(client):
    rng = np.random.default_rng(9)
    y = rng.binomial(1, 0.1, 400).tolist()
    a = rng.uniform(size=400).tolist()
    b = rng.uniform(size=400).tolist()
    r = client.post("/challenger", json={
        "y_true": y, "champion_score": a, "challenger_score": b, "cutoff": 0.5,
    })
    assert r.status_code == 200
    body = r.json()
    assert "auc_lift" in body and "verdict" in body


def test_audit_read(client):
    client.post("/models", json={
        "name": "m_audit", "owner": "o",
        "business_use_case": "u", "tier": "tier_3",
    })
    r = client.get("/audit")
    assert r.status_code == 200
    assert r.json()["chain_ok"] is True
