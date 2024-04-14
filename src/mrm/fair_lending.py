"""HMDA fair-lending stub: disparate impact by protected class.

Very simple 4/5-rule check. Full ECOA/HMDA compliance is out of scope;
this exists so the dashboard can surface a fair-lending panel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DisparateImpactResult:
    reference_group: str
    per_group_approval: dict
    disparate_impact: dict  # group -> ratio vs reference
    verdict: str


def disparate_impact(
    df: pd.DataFrame,
    protected_col: str,
    approved_col: str,
    reference_value,
    warn_threshold: float = 0.80,
) -> DisparateImpactResult:
    """approved_col is 0/1. Higher = approved."""
    approvals = {}
    for grp, sub in df.groupby(protected_col):
        approvals[str(grp)] = float(sub[approved_col].mean())

    ref_rate = approvals.get(str(reference_value))
    if ref_rate is None or ref_rate == 0:
        return DisparateImpactResult(
            reference_group=str(reference_value),
            per_group_approval=approvals,
            disparate_impact={},
            verdict="warn",
        )

    ratios = {g: r / ref_rate for g, r in approvals.items()}
    verdict = "pass"
    for g, r in ratios.items():
        if g == str(reference_value):
            continue
        if r < warn_threshold - 0.05:
            verdict = "fail"
            break
        if r < warn_threshold:
            verdict = "warn"

    return DisparateImpactResult(
        reference_group=str(reference_value),
        per_group_approval=approvals,
        disparate_impact=ratios,
        verdict=verdict,
    )
