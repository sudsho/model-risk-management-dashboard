"""Threshold breach alerts.

Turns a drift report into alerts and dispatches them to configured
channels. The channel stubs are intentionally minimal; wire real
integrations later.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

from .store import Alert, session_scope

log = logging.getLogger(__name__)


SEVERITY_ORDER = {"info": 0, "warn": 1, "critical": 2}


@dataclass
class AlertPayload:
    model_id: int
    category: str
    severity: str
    message: str
    details: dict


def evaluate(drift_report: dict, model_id: int) -> list[AlertPayload]:
    """Turn a drift report into a list of alerts."""
    out: list[AlertPayload] = []
    fd = drift_report.get("feature_drift", {})
    if fd.get("verdict") in ("warn", "fail"):
        sev = "critical" if fd["verdict"] == "fail" else "warn"
        out.append(
            AlertPayload(
                model_id=model_id,
                category="feature_drift",
                severity=sev,
                message=(
                    f"feature drift {fd.get('n_drifted')}/{fd.get('n_features')} "
                    f"columns (share={fd.get('share_drifted'):.2f})"
                ),
                details=fd,
            )
        )
    pd_ = drift_report.get("prediction_drift", {})
    if pd_.get("verdict") in ("warn", "fail"):
        sev = "critical" if pd_["verdict"] == "fail" else "warn"
        out.append(
            AlertPayload(
                model_id=model_id,
                category="prediction_drift",
                severity=sev,
                message=f"prediction drift wasserstein={pd_.get('wasserstein'):.3f}",
                details=pd_,
            )
        )
    dq = drift_report.get("data_quality", {})
    if dq.get("verdict") in ("warn", "fail"):
        sev = "critical" if dq["verdict"] == "fail" else "warn"
        out.append(
            AlertPayload(
                model_id=model_id,
                category="data_quality",
                severity=sev,
                message=f"missing-rate {dq.get('missing_rate'):.3f}",
                details=dq,
            )
        )
    return out
