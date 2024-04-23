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
    rows = inventory.list_models(engine)
    if not rows:
        st.info("No models registered yet.")
    else:
        st.dataframe(rows, use_container_width=True)
