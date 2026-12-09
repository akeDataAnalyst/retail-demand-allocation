"""Executive KPI cards and demand-vs-supply visual panel."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.kpis import compute_allocation_concentration_by_store, compute_supply_and_allocation_kpis


def render_kpi_overview(
    df: pd.DataFrame,
    forecast_accuracy_val: float | None = None,
    wmape_val: float | None = None,
    bias_val: float | None = None,
) -> Dict[str, float]:
    """Render top executive KPI metrics and store-level unconstrained vs. allocated chart."""
    kpis = compute_supply_and_allocation_kpis(
        df=df,
        forecast_col="policy_forecast_demand" if "policy_forecast_demand" in df.columns else "forecast_p50",
        allocated_col="final_allocated_units" if "final_allocated_units" in df.columns else "allocated_units",
    )

    acc_display = f"{forecast_accuracy_val * 100:.1f}%" if forecast_accuracy_val is not None and pd.notna(forecast_accuracy_val) else "N/A"
    wmape_display = f"{wmape_val * 100:.1f}%" if wmape_val is not None and pd.notna(wmape_val) else "N/A"
    bias_display = f"{bias_val * 100:+.1f}%" if bias_val is not None and pd.notna(bias_val) else "N/A"

    tourism_share = (
        float(df["tourist_sales_share"].mean())
        if "tourist_sales_share" in df.columns and len(df) > 0
        else 0.0
    )

    row1 = st.columns(5)
    row1[0].metric("Forecast Accuracy (1 - WMAPE)", acc_display, help=f"WMAPE: {wmape_display} | Bias: {bias_display}")
    row1[1].metric("Unconstrained Demand", f"{kpis['unconstrained_demand']:,.0f} u")
    row1[2].metric("Constrained Supply Coverage", f"{kpis['constrained_supply_coverage'] * 100:.1f}%")
    row1[3].metric("Unmet Constrained Demand", f"{kpis['unmet_constrained_demand']:,.0f} u")
    row1[4].metric("Client Demand Coverage", f"{kpis['client_demand_coverage'] * 100:.1f}%")

    row2 = st.columns(4)
    icon_avail = f"{kpis['icon_availability_rate'] * 100:.1f}%" if pd.notna(kpis["icon_availability_rate"]) else "N/A"
    max_conc = f"{kpis['max_allocation_concentration'] * 100:.1f}%" if pd.notna(kpis["max_allocation_concentration"]) else "N/A"
    row2[0].metric("Icon Availability Rate", icon_avail, help="Measured against policy target availability, not raw sales maximization")
    row2[1].metric("Over-Exposure Risk Rate", f"{kpis['over_exposure_risk_rate'] * 100:.1f}%", delta=f"{kpis['over_exposure_units']:,.0f} cap excess u", delta_color="inverse")
    row2[2].metric("Max Store Concentration", max_conc)
    row2[3].metric("Avg Tourism Sales Share", f"{tourism_share * 100:.1f}%")

    if not df.empty and "store_id" in df.columns:
        alloc_col = "final_allocated_units" if "final_allocated_units" in df.columns else "allocated_units"
        unconstrained_col = "unconstrained_demand" if "unconstrained_demand" in df.columns else "policy_forecast_demand"
        label_col = "store_name" if "store_name" in df.columns else "store_id"

        chart_df = (
            df.groupby([label_col], as_index=False)
            .agg(
                unconstrained=(unconstrained_col, "sum"),
                constrained_supply=("constrained_supply", "sum") if "constrained_supply" in df.columns else (alloc_col, "sum"),
                allocated=(alloc_col, "sum"),
                ldc_holdback=("ldc_holdback_units", "sum") if "ldc_holdback_units" in df.columns else (alloc_col, lambda s: 0.0),
            )
            .sort_values("unconstrained", ascending=True)
        )

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Unconstrained Demand",
                y=chart_df[label_col],
                x=chart_df["unconstrained"],
                orientation="h",
                marker_color="#475569",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Constrained Supply",
                y=chart_df[label_col],
                x=chart_df["constrained_supply"],
                orientation="h",
                marker_color="#D97706",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Policy Allocation",
                y=chart_df[label_col],
                x=chart_df["allocated"],
                orientation="h",
                marker_color="#10B981",
            )
        )
        fig.update_layout(
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#111827",
            height=340,
            margin=dict(l=10, r=20, t=36, b=20),
            title="Demand vs. Constrained Supply & Policy Allocation by Boutique",
            xaxis_title="Units",
            yaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        conc_table = compute_allocation_concentration_by_store(df, allocated_col=alloc_col)
        with st.expander("View Store Allocation Concentration & Icon Share"):
            st.dataframe(conc_table, use_container_width=True, hide_index=True)

    return kpis