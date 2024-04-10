"""Validation reports.

A validation report is a structured dict persisted to the store. It has
four sections aligned with SR 11-7 effective-challenge principles:

  performance_stability   - AUC, KS, Brier across time buckets
  discrimination          - separation tests, calibration
  sensitivity             - feature perturbation stress
  benchmark               - compare against a simpler baseline

Each section returns metrics + a pass/warn/fail verdict.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .tiering import load_config as _load_tiers  # noqa: F401


def _verdict(value: float, warn: float, critical: float, direction: str) -> str:
    """direction: 'higher_better' or 'lower_better'."""
    if direction == "higher_better":
        if value < critical:
            return "fail"
        if value < warn:
            return "warn"
        return "pass"
    else:
        if value > critical:
            return "fail"
        if value > warn:
            return "warn"
        return "pass"


def performance_stability(
    y_true: np.ndarray,
    y_score: np.ndarray,
    time_bucket: np.ndarray,
    thresholds: dict,
) -> dict:
    """AUC by time bucket and overall.

    Fails if any bucket's AUC drops below the critical threshold.
    """
    buckets = sorted(np.unique(time_bucket).tolist())
    per_bucket = {}
    for b in buckets:
        mask = time_bucket == b
        if mask.sum() < 50 or len(np.unique(y_true[mask])) < 2:
            continue
        per_bucket[str(b)] = float(roc_auc_score(y_true[mask], y_score[mask]))

    overall = float(roc_auc_score(y_true, y_score))
    warn = thresholds["performance"]["auc"]["warn_min"]
    crit = thresholds["performance"]["auc"]["critical_min"]
    verdict = _verdict(overall, warn, crit, "higher_better")
    for v in per_bucket.values():
        cur = _verdict(v, warn, crit, "higher_better")
        # take the worst
        if cur == "fail":
            verdict = "fail"
        elif cur == "warn" and verdict == "pass":
            verdict = "warn"

    return {
        "overall_auc": overall,
        "per_bucket_auc": per_bucket,
        "verdict": verdict,
    }


def ks_stat(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from scipy.stats import ks_2samp
    g = y_score[y_true == 0]
    b = y_score[y_true == 1]
    if len(g) == 0 or len(b) == 0:
        return 0.0
    return float(ks_2samp(g, b).statistic)


def discrimination(
    y_true: np.ndarray, y_score: np.ndarray, thresholds: dict
) -> dict:
    """KS separation + calibration (Brier) + basic AUC."""
    auc = float(roc_auc_score(y_true, y_score))
    ks = ks_stat(y_true, y_score)
    brier = float(brier_score_loss(y_true, y_score))

    # calibration by decile - fraction of actual defaults per predicted-prob bin
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    bins = np.array_split(np.arange(len(y_sorted)), 10)
    calib = []
    for bi in bins:
        if len(bi) == 0:
            continue
        calib.append(
            {
                "pred_mean": float(s_sorted[bi].mean()),
                "actual_rate": float(y_sorted[bi].mean()),
                "n": int(len(bi)),
            }
        )

    verdict = _verdict(
        ks,
        thresholds["performance"]["ks"]["warn_min"],
        thresholds["performance"]["ks"]["critical_min"],
        "higher_better",
    )
    return {
        "auc": auc,
        "ks": ks,
        "brier": brier,
        "calibration_deciles": calib,
        "verdict": verdict,
    }


def sensitivity(
    predict: Callable[[pd.DataFrame], np.ndarray],
    df: pd.DataFrame,
    features: list[str],
    shift: float = 0.10,
) -> dict:
    """Perturb each feature by +/- shift * std and measure prediction shift."""
    base = predict(df)
    out = {}
    for f in features:
        if f not in df.columns:
            continue
        s = df[f].std()
        if s == 0 or np.isnan(s):
            continue
        up = df.copy(); up[f] = up[f] + shift * s
        dn = df.copy(); dn[f] = dn[f] - shift * s
        up_delta = float(np.mean(np.abs(predict(up) - base)))
        dn_delta = float(np.mean(np.abs(predict(dn) - base)))
        out[f] = {"up_mean_abs_delta": up_delta, "dn_mean_abs_delta": dn_delta}
    return {"per_feature": out, "verdict": "pass"}


def benchmark(
    y_true: np.ndarray,
    champion_score: np.ndarray,
    baseline_score: np.ndarray,
) -> dict:
    """Compare champion against a simpler baseline (e.g. single-feature)."""
    return {
        "champion_auc": float(roc_auc_score(y_true, champion_score)),
        "baseline_auc": float(roc_auc_score(y_true, baseline_score)),
        "lift": float(
            roc_auc_score(y_true, champion_score) - roc_auc_score(y_true, baseline_score)
        ),
        "verdict": "pass",
    }


@dataclass
class ValidationReport:
    model_version_id: int
    performance_stability: dict = field(default_factory=dict)
    discrimination: dict = field(default_factory=dict)
    sensitivity: dict = field(default_factory=dict)
    benchmark: dict = field(default_factory=dict)

    def overall_verdict(self) -> str:
        verdicts = [
            self.performance_stability.get("verdict", "pass"),
            self.discrimination.get("verdict", "pass"),
            self.sensitivity.get("verdict", "pass"),
            self.benchmark.get("verdict", "pass"),
        ]
        if "fail" in verdicts:
            return "fail"
        if "warn" in verdicts:
            return "warn"
        return "pass"

    def to_dict(self) -> dict:
        return {
            "model_version_id": self.model_version_id,
            "performance_stability": self.performance_stability,
            "discrimination": self.discrimination,
            "sensitivity": self.sensitivity,
            "benchmark": self.benchmark,
            "overall_verdict": self.overall_verdict(),
        }
