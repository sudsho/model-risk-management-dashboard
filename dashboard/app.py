"""Streamlit MRM dashboard.

Panels:
  1. Inventory table (with tier + status)
  2. Validation report viewer
  3. Champion vs challenger comparison
  4. Drift trend over time
  5. Sign-off queue

Runs against the same Postgres store the API writes to.
"""
from __future__ import annotations

import os

import streamlit as st

from src.mrm import inventory
from src.mrm.store import get_engine, init_db

st.set_page_config(
    page_title="Model Risk Management",
    page_icon="M",
    layout="wide",
)

st.title("Model Risk Management Dashboard")
st.caption("SR 11-7 aligned inventory, validation, challenger, drift, and sign-off")

engine = get_engine(os.getenv("MRM_DB_URL"))
init_db(engine)

section = st.sidebar.radio(
    "Section",
    ("Inventory", "Validation reports", "Challenger vs champion",
     "Drift trend", "Sign-off queue"),
)

if section == "Inventory":
    st.header("Model inventory")
    tier_filter = st.selectbox("Tier filter", ("all", "tier_1", "tier_2", "tier_3"))
    rows = inventory.list_models(
        engine, tier=None if tier_filter == "all" else tier_filter
    )
    if not rows:
        st.info("No models registered yet.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Registered", len(rows))
        col2.metric("Tier 1", sum(r["tier"] == "tier_1" for r in rows))
        col3.metric("In production",
                    sum(r["status"] == "production" for r in rows))
        st.dataframe(rows, use_container_width=True)


elif section == "Validation reports":
    st.header("Validation reports")
    from sqlalchemy import select
    from src.mrm.store import Validation, session_scope

    with session_scope(engine) as s:
        vrows = s.execute(select(Validation).order_by(Validation.id.desc())).scalars().all()
        vlist = [
            {
                "id": v.id,
                "version_id": v.version_id,
                "validator": v.validator,
                "status": v.status,
                "created_at": v.created_at.isoformat() if v.created_at else None,
            }
            for v in vrows
        ]
    if not vlist:
        st.info("No validations recorded yet.")
    else:
        st.dataframe(vlist, use_container_width=True)
        pick = st.number_input("View report id", min_value=1, step=1, value=vlist[0]["id"])
        with session_scope(engine) as s:
            v = s.get(Validation, int(pick))
            if v:
                st.subheader(f"Validation {v.id}")
                st.json(v.report or {})


elif section == "Challenger vs champion":
    st.header("Challenger vs champion")
    import numpy as np
    import plotly.graph_objects as go
    from src.mrm.challenger import compare

    st.write("Upload holdout results or use synthetic sample.")
    if st.button("Run on synthetic sample"):
        rng = np.random.default_rng(11)
        y = rng.binomial(1, 0.08, size=2000)
        base = rng.normal(0, 1, 2000)
        champ = 1 / (1 + np.exp(-(0.9 * y + 0.4 * base)))
        chal = 1 / (1 + np.exp(-(1.2 * y + 0.3 * base + rng.normal(0, 0.2, 2000))))
        rep = compare(y, champ, chal)
        m1, m2, m3 = st.columns(3)
        m1.metric("Champion AUC", f"{rep.champion_auc:.4f}")
        m2.metric("Challenger AUC", f"{rep.challenger_auc:.4f}",
                  delta=f"{rep.auc_lift:+.4f}")
        m3.metric("p-value", f"{rep.p_value:.3f}")

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Champion", x=["AUC", "KS"],
                             y=[rep.champion_auc, rep.champion_ks]))
        fig.add_trace(go.Bar(name="Challenger", x=["AUC", "KS"],
                             y=[rep.challenger_auc, rep.challenger_ks]))
        fig.update_layout(barmode="group", title="Discrimination")
        st.plotly_chart(fig, use_container_width=True)

        st.write("Business KPI")
        st.write({
            "approval_rate_champion": rep.approval_rate_champion,
            "approval_rate_challenger": rep.approval_rate_challenger,
            "expected_loss_champion": rep.expected_loss_champion,
            "expected_loss_challenger": rep.expected_loss_challenger,
            "verdict": rep.verdict,
        })


elif section == "Drift trend":
    st.header("Drift trend")
    import plotly.express as px
    from sqlalchemy import select
    from src.mrm.store import DriftReport, session_scope

    with session_scope(engine) as s:
        drows = s.execute(select(DriftReport).order_by(DriftReport.created_at.asc())).scalars().all()
        points = [
            {
                "created_at": d.created_at,
                "share_drifted": (d.report or {}).get("feature_drift", {}).get("share_drifted", 0),
                "wasserstein": (d.report or {}).get("prediction_drift", {}).get("wasserstein", 0),
                "missing_rate": (d.report or {}).get("data_quality", {}).get("missing_rate", 0),
                "model_id": d.model_id,
            }
            for d in drows
        ]
    if not points:
        st.info("No drift reports yet. POST to /drift or run drift_runner.")
    else:
        fig = px.line(points, x="created_at", y=["share_drifted", "wasserstein", "missing_rate"],
                      color_discrete_sequence=px.colors.qualitative.Safe,
                      title="Drift metrics over time")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(points, use_container_width=True)


elif section == "Sign-off queue":
    st.header("Sign-off queue")
    from sqlalchemy import select
    from src.mrm.store import Validation, session_scope

    with session_scope(engine) as s:
        pending = s.execute(
            select(Validation).where(
                Validation.status.in_((
                    "submitted_for_validation",
                    "under_validator_review",
                    "validator_approved",
                ))
            )
        ).scalars().all()
        rows = [
            {
                "id": v.id, "version_id": v.version_id,
                "validator": v.validator, "status": v.status,
                "created_at": v.created_at.isoformat() if v.created_at else None,
            }
            for v in pending
        ]
    if not rows:
        st.success("Nothing pending. All caught up.")
    else:
        st.warning(f"{len(rows)} validation(s) awaiting action")
        st.dataframe(rows, use_container_width=True)
