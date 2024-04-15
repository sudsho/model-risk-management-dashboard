"""Drift detection with Evidently.

Feature drift, prediction drift, and data quality checks. Runs against
a reference window (train or last-approved production window) and a
current window (recent production traffic).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

try:
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    from evidently.report import Report
    HAVE_EVIDENTLY = True
except Exception:
    HAVE_EVIDENTLY = False


@dataclass
class DriftSummary:
    n_features: int
    n_drifted: int
    share_drifted: float
    verdict: str


def feature_drift(
    reference: pd.DataFrame, current: pd.DataFrame, thresholds: dict
) -> tuple[dict, DriftSummary]:
    """Run Evidently DataDriftPreset. Returns raw report dict + summary."""
    if not HAVE_EVIDENTLY:
        return _fallback_drift(reference, current, thresholds)

    rep = Report(metrics=[DataDriftPreset()])
    rep.run(reference_data=reference, current_data=current)
    raw = rep.as_dict()

    summary = _summarize(raw, thresholds)
    return raw, summary


def _fallback_drift(
    reference: pd.DataFrame, current: pd.DataFrame, thresholds: dict
) -> tuple[dict, DriftSummary]:
    """Naive KS test per numeric feature when Evidently isn't available.
    Kept so tests can run without pulling the full dep."""
    from scipy.stats import ks_2samp

    per_feat = {}
    drifted = 0
    for c in reference.columns:
        if c not in current.columns:
            continue
        if not pd.api.types.is_numeric_dtype(reference[c]):
            continue
        stat = ks_2samp(reference[c].dropna(), current[c].dropna())
        p = float(stat.pvalue)
        d = bool(p < 0.05)
        per_feat[c] = {"p_value": p, "drifted": d}
        drifted += int(d)
    total = len(per_feat) or 1
    share = drifted / total
    warn = thresholds["drift"]["feature_drift_share"]["warn_min"]
    crit = thresholds["drift"]["feature_drift_share"]["critical_min"]
    verdict = "pass"
    if share >= crit:
        verdict = "fail"
    elif share >= warn:
        verdict = "warn"
    raw = {"per_feature": per_feat}
    return raw, DriftSummary(total, drifted, share, verdict)


def _summarize(raw: dict[str, Any], thresholds: dict) -> DriftSummary:
    # Evidently structure: metrics[0].result.number_of_drifted_columns
    try:
        m0 = raw["metrics"][0]["result"]
        n = int(m0.get("number_of_columns") or 0)
        d = int(m0.get("number_of_drifted_columns") or 0)
    except Exception:
        n, d = 0, 0
    share = d / n if n else 0.0
    warn = thresholds["drift"]["feature_drift_share"]["warn_min"]
    crit = thresholds["drift"]["feature_drift_share"]["critical_min"]
    verdict = "pass"
    if share >= crit:
        verdict = "fail"
    elif share >= warn:
        verdict = "warn"
    return DriftSummary(n, d, share, verdict)


def prediction_drift(
    ref_scores: pd.Series, cur_scores: pd.Series, thresholds: dict
) -> dict:
    """1-D Wasserstein distance between reference and current score dists."""
    from scipy.stats import wasserstein_distance
    w = float(wasserstein_distance(ref_scores.dropna(), cur_scores.dropna()))
    warn = thresholds["drift"]["prediction_drift_wasserstein"]["warn_min"]
    crit = thresholds["drift"]["prediction_drift_wasserstein"]["critical_min"]
    verdict = "pass"
    if w >= crit:
        verdict = "fail"
    elif w >= warn:
        verdict = "warn"
    return {"wasserstein": w, "verdict": verdict}


def data_quality(current: pd.DataFrame, thresholds: dict) -> dict:
    """Missing-rate + duplicate check."""
    n = len(current) or 1
    missing = float(current.isna().mean().mean())
    dup_rate = float(current.duplicated().sum() / n)
    warn = thresholds["drift"]["data_quality_missing_rate"]["warn_min"]
    crit = thresholds["drift"]["data_quality_missing_rate"]["critical_min"]
    verdict = "pass"
    if missing >= crit:
        verdict = "fail"
    elif missing >= warn:
        verdict = "warn"
    return {
        "missing_rate": missing,
        "duplicate_rate": dup_rate,
        "verdict": verdict,
    }
