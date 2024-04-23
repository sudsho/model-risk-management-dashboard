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
