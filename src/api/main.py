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

from ..mrm import audit_trail, challenger, drift_runner, inventory, signoff, tiering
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
