import numpy as np
import pandas as pd

from src.mrm.drift import _fallback_drift, data_quality, prediction_drift

TH = {
    "drift": {
        "feature_drift_share": {"warn_min": 0.30, "critical_min": 0.50},
        "prediction_drift_wasserstein": {"warn_min": 0.10, "critical_min": 0.20},
        "data_quality_missing_rate": {"warn_min": 0.05, "critical_min": 0.15},
    }
}


def test_no_drift_when_distributions_match():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 2000), "b": rng.normal(5, 2, 2000)})
    cur = pd.DataFrame({"a": rng.normal(0, 1, 2000), "b": rng.normal(5, 2, 2000)})
    _, summary = _fallback_drift(ref, cur, TH)
    assert summary.verdict == "pass"


def test_drift_flagged_when_shifted():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 2000), "b": rng.normal(0, 1, 2000)})
    cur = pd.DataFrame({"a": rng.normal(3, 1, 2000), "b": rng.normal(3, 1, 2000)})
    _, summary = _fallback_drift(ref, cur, TH)
    assert summary.verdict in {"warn", "fail"}
    assert summary.share_drifted >= 0.5


def test_prediction_drift_wasserstein():
    rng = np.random.default_rng(3)
    ref = pd.Series(rng.uniform(0, 0.3, 1000))
    cur = pd.Series(rng.uniform(0.4, 0.7, 1000))
    out = prediction_drift(ref, cur, TH)
    assert out["wasserstein"] > 0.2
    assert out["verdict"] == "fail"


def test_data_quality_missing_flag():
    df = pd.DataFrame({"a": [1, None, None, 4, 5], "b": [1, 2, 3, 4, 5]})
    out = data_quality(df, TH)
    assert out["missing_rate"] > 0
