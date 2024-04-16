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


# ---- channel stubs ----

def _post_slack(text: str, webhook: str | None = None) -> bool:
    webhook = webhook or os.getenv("SLACK_WEBHOOK_URL", "")
    if not webhook:
        log.info("slack disabled (no SLACK_WEBHOOK_URL)")
        return False
    try:
        import httpx
        r = httpx.post(webhook, json={"text": text}, timeout=5.0)
        return r.status_code < 400
    except Exception as e:
        log.warning("slack post failed: %s", e)
        return False


def _post_pagerduty(payload: AlertPayload, routing_key: str | None = None) -> bool:
    routing_key = routing_key or os.getenv("PAGERDUTY_ROUTING_KEY", "")
    if not routing_key or payload.severity != "critical":
        return False
    try:
        import httpx
        r = httpx.post(
            "https://events.pagerduty.com/v2/enqueue",
            json={
                "routing_key": routing_key,
                "event_action": "trigger",
                "payload": {
                    "summary": payload.message,
                    "source": f"model-{payload.model_id}",
                    "severity": "error",
                    "custom_details": payload.details,
                },
            },
            timeout=5.0,
        )
        return r.status_code < 400
    except Exception as e:
        log.warning("pagerduty post failed: %s", e)
        return False


def _log_email(payload: AlertPayload) -> None:
    to = os.getenv("ALERT_EMAIL_TO", "")
    if not to:
        return
    # real SMTP dispatch is intentionally left out for this repo.
    log.info("email (stub) to=%s subject=[MRM] %s", to, payload.message)


def dispatch(engine, alerts: list[AlertPayload]) -> int:
    """Persist alerts and send them to configured channels."""
    n_sent = 0
    with session_scope(engine) as s:
        for a in alerts:
            s.add(
                Alert(
                    model_id=a.model_id,
                    severity=a.severity,
                    category=a.category,
                    message=a.message,
                    payload=a.details,
                )
            )
    for a in alerts:
        text = f"[{a.severity.upper()}] model={a.model_id} {a.category}: {a.message}"
        if _post_slack(text):
            n_sent += 1
        if _post_pagerduty(a):
            n_sent += 1
        _log_email(a)
    return n_sent
