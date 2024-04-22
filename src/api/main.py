"""FastAPI entrypoint for the MRM dashboard.

Endpoints roughly follow the SR 11-7 lifecycle:
  /models          register and list models
  /tier            score an assessment questionnaire
  /validate        record a validation report
  /challenger      run champion vs challenger comparison
  /signoff         advance the workflow state
  /drift           run drift + return alerts
  /audit           read the audit trail
  /health          liveness + db reachability
"""
from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException

from ..mrm import audit_trail, challenger, drift_runner, fair_lending, inventory, signoff, tiering
from ..mrm.alerts import dispatch, evaluate
from ..mrm.store import Validation, get_engine, init_db, session_scope
from . import schemas as S

log = logging.getLogger("mrm.api")

app = FastAPI(
    title="MRM Dashboard API",
    version="0.1.0",
    description="SR 11-7 aligned Model Risk Management registry.",
)

_engine = None


def engine():
    global _engine
    if _engine is None:
        _engine = get_engine(os.getenv("MRM_DB_URL"))
        init_db(_engine)
    return _engine


@app.get("/health", response_model=S.Health)
def health(eng=Depends(engine)):
    try:
        with session_scope(eng):
            pass
        db_ok = True
    except Exception:
        db_ok = False
    return S.Health(status="ok" if db_ok else "degraded", db=db_ok)


# ---- inventory ----

@app.post("/models", response_model=S.ModelOut)
def create_model(body: S.ModelIn, eng=Depends(engine)):
    try:
        mid = inventory.register_model(
            eng,
            inventory.ModelMetadata(
                name=body.name,
                owner=body.owner,
                business_use_case=body.business_use_case,
                tier=body.tier,
                pii_scope=body.pii_scope,
                retention_days=body.retention_days,
            ),
        )
    except ValueError as e:
        raise HTTPException(409, str(e))
    audit_trail.append(
        eng, actor=body.owner, action="model.create",
        subject_type="model", subject_id=mid, payload=body.model_dump(),
    )
    rows = inventory.list_models(eng)
    row = next(r for r in rows if r["id"] == mid)
    return S.ModelOut(**row)


@app.get("/models", response_model=list[S.ModelOut])
def list_models(tier: str | None = None, eng=Depends(engine)):
    return [S.ModelOut(**r) for r in inventory.list_models(eng, tier=tier)]


# ---- tier ----

@app.post("/tier", response_model=S.TierAssessmentOut)
def tier_assess(body: S.TierAssessmentIn):
    res = tiering.assess(body.answers)
    return S.TierAssessmentOut(
        tier=res.tier, score=res.score, label=res.label,
        required_signoffs=res.required_signoffs,
        challenger_required=res.challenger_required,
        review_cadence_months=res.review_cadence_months,
    )


# ---- validation ----

@app.post("/validate", response_model=S.ValidationOut)
def submit_validation(body: S.ValidationIn, eng=Depends(engine)):
    with session_scope(eng) as s:
        v = Validation(
            version_id=body.model_version_id,
            validator=body.validator,
            report=body.report,
            status="draft",
        )
        s.add(v)
        s.flush()
        vid = v.id
    audit_trail.append(
        eng, actor=body.validator, action="validation.create",
        subject_type="validation", subject_id=vid, payload={"summary": "created"},
    )
    return S.ValidationOut(
        id=vid, model_version_id=body.model_version_id,
        validator=body.validator, status="draft",
        overall_verdict=body.report.get("overall_verdict"),
    )


# ---- challenger ----

@app.post("/challenger")
def run_challenger(body: S.ChallengerIn):
    y = np.asarray(body.y_true, dtype=int)
    a = np.asarray(body.champion_score, dtype=float)
    b = np.asarray(body.challenger_score, dtype=float)
    if not (len(y) == len(a) == len(b)):
        raise HTTPException(400, "y_true, champion_score, challenger_score length mismatch")
    rep = challenger.compare(y, a, b, cutoff=body.cutoff)
    return rep.to_dict()


# ---- signoff ----

@app.post("/signoff", response_model=S.ValidationOut)
def do_signoff(body: S.SignoffIn, eng=Depends(engine)):
    try:
        new_status = signoff.advance(
            eng,
            validation_id=body.validation_id,
            to_status=body.to_status,
            role=body.role,
            approver=body.approver,
            decision=body.decision,
            comment=body.comment,
        )
    except signoff.WorkflowError as e:
        raise HTTPException(400, str(e))
    audit_trail.append(
        eng, actor=body.approver, action=f"signoff.{body.decision}",
        subject_type="validation", subject_id=body.validation_id,
        payload={"role": body.role, "to_status": body.to_status},
    )
    with session_scope(eng) as s:
        v = s.get(Validation, body.validation_id)
        return S.ValidationOut(
            id=v.id, model_version_id=v.version_id,
            validator=v.validator, status=new_status,
            overall_verdict=(v.report or {}).get("overall_verdict"),
        )


# ---- drift ----

@app.post("/drift")
def run_drift(body: S.DriftIn, eng=Depends(engine)):
    ref = pd.DataFrame(body.reference_records)
    cur = pd.DataFrame(body.current_records)
    ref_s = pd.Series(body.reference_scores) if body.reference_scores else None
    cur_s = pd.Series(body.current_scores) if body.current_scores else None
    report = drift_runner.run_once(
        eng, model_id=body.model_id,
        reference_df=ref, current_df=cur,
        reference_scores=ref_s, current_scores=cur_s,
    )
    alerts = evaluate(report, body.model_id)
    dispatch(eng, alerts)
    return {"report": report, "alerts_raised": len(alerts)}


# ---- fair lending (hmda stub) ----

@app.post("/fair-lending/disparate-impact")
def disparate_impact(
    records: list[dict[str, Any]],
    protected_col: str,
    approved_col: str,
    reference_value: str,
):
    df = pd.DataFrame(records)
    if df.empty:
        raise HTTPException(400, "no records")
    res = fair_lending.disparate_impact(
        df, protected_col=protected_col, approved_col=approved_col,
        reference_value=reference_value,
    )
    return {
        "reference_group": res.reference_group,
        "per_group_approval": res.per_group_approval,
        "disparate_impact": res.disparate_impact,
        "verdict": res.verdict,
    }


# ---- audit ----

@app.get("/audit")
def read_audit(limit: int = 100, eng=Depends(engine)):
    return {
        "events": audit_trail.read(eng, limit=limit),
        "chain_ok": audit_trail.verify_chain(eng)[0],
    }
