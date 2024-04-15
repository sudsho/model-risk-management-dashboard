"""Scheduled drift runner.

Meant to be called from a cron/K8s CronJob. Pulls the reference window
(what the model was validated against), pulls the current window from
the last N days, runs the three drift checks, and persists the report.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml

from .drift import data_quality, feature_drift, prediction_drift
from .store import DriftReport, session_scope


def load_thresholds(path: str = "configs/thresholds.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_once(
    engine,
    model_id: int,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    reference_scores: pd.Series | None = None,
    current_scores: pd.Series | None = None,
    thresholds_path: str = "configs/thresholds.yaml",
) -> dict:
    """Run drift + persist and return the summary."""
    th = load_thresholds(thresholds_path)
    _, feat_summary = feature_drift(reference_df, current_df, th)

    report = {
        "feature_drift": {
            "n_features": feat_summary.n_features,
            "n_drifted": feat_summary.n_drifted,
            "share_drifted": feat_summary.share_drifted,
            "verdict": feat_summary.verdict,
        },
        "data_quality": data_quality(current_df, th),
    }
    if reference_scores is not None and current_scores is not None:
        report["prediction_drift"] = prediction_drift(
            reference_scores, current_scores, th
        )

    # persist
    with session_scope(engine) as s:
        row = DriftReport(
            model_id=model_id,
            window_start=datetime.utcnow() - timedelta(days=1),
            window_end=datetime.utcnow(),
            report=report,
        )
        s.add(row)

    return report


if __name__ == "__main__":
    # quick smoke run
    from .store import get_engine, init_db
    eng = get_engine()
    init_db(eng)
    ref = pd.DataFrame({"a": range(1000), "b": [0.1] * 1000})
    cur = pd.DataFrame({"a": range(1000, 2000), "b": [0.5] * 1000})
    out = run_once(eng, model_id=1, reference_df=ref, current_df=cur)
    print(json.dumps(out, indent=2, default=str))
