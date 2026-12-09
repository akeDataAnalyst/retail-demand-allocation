"""Four-part luxury decision trade-off summary panel."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.shock_simulator import build_tradeoff_summary


def render_tradeoff_panel(
    active_df: pd.DataFrame,
    baseline_df: pd.DataFrame | None = None,
    tourism_change_pct: float = -0.40,
    mall_footfall_change_pct: float = -0.30,
) -> pd.DataFrame:
    """
    Render the four-dimension luxury planning trade-off scorecard:
    1. Sales Opportunity vs. Unmet Demand
    2. Exclusivity & Over-Exposure Risk
    3. Inventory Holding & Sleeping Stock Cost
    4. LDC & Cross-Border Customs Feasibility
    """
    st.subheader("Luxury Planning Trade-Offs")
    if active_df.empty:
        st.info("Select data rows to inspect luxury planning trade-offs.")
        return pd.DataFrame()

    work = active_df.copy()
    if "final_allocated_units" in work.columns:
        work["allocated_units"] = work["final_allocated_units"]

    tradeoff_df = build_tradeoff_summary(
        shock_df=work,
        baseline_df=baseline_df,
        tourism_change_pct=tourism_change_pct,
        mall_footfall_change_pct=mall_footfall_change_pct,
    )

    cols = st.columns(2)
    for idx, row in enumerate(tradeoff_df.itertuples(index=False)):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div style="background-color:#111827;border:1px solid #1F2937;border-radius:8px;padding:14px;margin-bottom:12px;">
                    <div style="font-weight:700;color:#F9FAFB;font-size:0.98rem;margin-bottom:6px;">{row.tradeoff_dimension}</div>
                    <div style="color:#34D399;font-size:0.90rem;margin-bottom:4px;"><strong>Metric:</strong> {row.key_metric}</div>
                    <div style="color:#D1D5DB;font-size:0.86rem;margin-bottom:4px;"><strong>Impact:</strong> {row.scenario_impact}</div>
                    <div style="color:#9CA3AF;font-size:0.85rem;"><strong>Action:</strong> {row.planning_action}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    return tradeoff_df