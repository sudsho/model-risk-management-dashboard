import numpy as np

from src.mrm.validation import (
    ValidationReport,
    benchmark,
    discrimination,
    performance_stability,
    sensitivity,
)

TH = {
    "performance": {
        "auc": {"warn_min": 0.72, "critical_min": 0.68},
        "ks": {"warn_min": 0.30, "critical_min": 0.25},
        "brier": {"warn_max": 0.20, "critical_max": 0.24},
    }
}


def _synthetic(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.1, size=n)
    score = 1 / (1 + np.exp(-(1.5 * y + rng.normal(0, 1, size=n))))
    bucket = rng.integers(0, 4, size=n)
    return y, score, bucket


def test_performance_stability_pass():
    y, score, bucket = _synthetic()
    r = performance_stability(y, score, bucket, TH)
    assert r["overall_auc"] > 0.7
    assert r["verdict"] in {"pass", "warn"}


def test_discrimination_returns_calibration():
    y, score, _ = _synthetic()
    r = discrimination(y, score, TH)
    assert "calibration_deciles" in r
    assert len(r["calibration_deciles"]) == 10
    assert r["auc"] > 0.7


def test_sensitivity_smoke():
    import pandas as pd
    y, score, _ = _synthetic(500)
    df = pd.DataFrame({"a": np.random.rand(500), "b": np.random.rand(500)})
    r = sensitivity(lambda x: np.ones(len(x)) * 0.5, df, ["a", "b"], shift=0.1)
    assert set(r["per_feature"]) == {"a", "b"}


def test_benchmark_lift():
    y, score, _ = _synthetic()
    r = benchmark(y, score, np.full_like(score, score.mean()))
    assert r["lift"] > 0


def test_overall_verdict_worst_wins():
    rep = ValidationReport(
        model_version_id=1,
        performance_stability={"verdict": "pass"},
        discrimination={"verdict": "warn"},
        sensitivity={"verdict": "fail"},
        benchmark={"verdict": "pass"},
    )
    assert rep.overall_verdict() == "fail"
