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
