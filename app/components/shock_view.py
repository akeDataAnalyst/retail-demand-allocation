"""Geopolitical and tourism shock simulator panel."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.kpis import compute_shock_kpis
from src.shock_simulator import DEFAULT_RESILIENT_METIERS, simulate_tourism_shock


def render_shock_simulator(
    base_df: pd.DataFrame,
    policy_cfg: Dict,
    scenarios_cfg: Dict,
) -> pd.DataFrame:
    """
    Render interactive geopolitical/tourism shock simulator (-40% tourism / -30% mall traffic
    default or custom sliders) and compare baseline vs. shock-adjusted forecasts & allocations.
    """
    if base_df.empty:
        st.warning("No records available for shock simulation under current filters.")
        return base_df

    scenarios_map = scenarios_cfg.get("scenarios", {}) if scenarios_cfg else {}
    preset_keys = list(scenarios_map.keys()) if scenarios_map else ["geopolitical_tourism_shock"]

    default_preset = "geopolitical_tourism_shock" if "geopolitical_tourism_shock" in preset_keys else preset_keys[0]
    selected_preset = st.selectbox(
        "Scenario Preset",
        options=preset_keys,
        index=preset_keys.index(default_preset),
        format_func=lambda k: scenarios_map.get(k, {}).get("name", k),
        key="shock_preset_select",
    )
    preset_cfg = scenarios_map.get(selected_preset, {})

    c1, c2, c3 = st.columns(3)
    tourism_pct = c1.slider(
        "Tourism Arrivals Change (%)",
        min_value=-60,
        max_value=40,
        value=int(round(float(preset_cfg.get("tourism_change_pct", -0.40)) * 100)),
        step=5,
        key="shock_tourism_slider",
    )
    footfall_pct = c2.slider(
        "Mall Footfall Change (%)",
        min_value=-50,
        max_value=35,
        value=int(round(float(preset_cfg.get("mall_footfall_change_pct", -0.30)) * 100)),
        step=5,
        key="shock_footfall_slider",
    )
    resilience_mult = c3.slider(
        "Local VIP Resilience Multiplier",
        min_value=0.75,
        max_value=1.35,
        value=float(preset_cfg.get("local_vip_resilience_multiplier", 1.05)),
        step=0.05,
        key="shock_resilience_slider",
    )

    rebalance_local = st.checkbox(
        "Reallocate scarce demand & supply toward resilient local-client categories & stores",
        value=bool(preset_cfg.get("reallocate_to_local_categories", True)),
        key="shock_rebalance_toggle",
    )

    custom_scenario = {
        "name": preset_cfg.get("name", "Custom Scenario"),
        "tourism_change_pct": tourism_pct / 100.0,
        "mall_footfall_change_pct": footfall_pct / 100.0,
        "flight_capacity_change_pct": (tourism_pct * 0.875) / 100.0,
        "local_vip_resilience_multiplier": resilience_mult,
        "reallocate_to_local_categories": rebalance_local,
        "resilient_metiers": preset_cfg.get("resilient_metiers", DEFAULT_RESILIENT_METIERS),
    }

    shock_df, _ = simulate_tourism_shock(
        df=base_df,
        policy_cfg=policy_cfg,
        scenario_cfg=custom_scenario,
        rebalance_supply_to_resilient=rebalance_local,
    )

    shock_summary = compute_shock_kpis(
        df=shock_df,
        baseline_forecast_col="forecast_p50",
        shock_forecast_col="shock_adjusted_forecast",
        price_col="unit_price_aed",
    )
    if not shock_summary.empty:
        s_row = shock_summary.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Baseline P50 Demand", f"{s_row['baseline_forecast_units']:,.0f} u")
        m2.metric("Shock-Adjusted Forecast", f"{s_row['shock_adjusted_forecast_units']:,.0f} u")
        m3.metric("Downside Exposure (Units)", f"{s_row['demand_downside_exposure_units']:,.0f} u", delta=f"{s_row['demand_downside_exposure_pct'] * 100:+.1f}%", delta_color="inverse")
        m4.metric("Downside Exposure (AED)", f"AED {s_row['demand_downside_exposure_aed']:,.0f}")

    if "store_id" in shock_df.columns:
        label_col = "store_name" if "store_name" in shock_df.columns else "store_id"
        store_comp = (
            shock_df.groupby(label_col, as_index=False)
            .agg(
                baseline_p50=("forecast_p50", "sum"),
                shock_forecast=("shock_adjusted_forecast", "sum"),
                shock_allocated=("allocated_units", "sum"),
            )
            .sort_values("baseline_p50", ascending=True)
        )

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Baseline P50 Demand",
                y=store_comp[label_col],
                x=store_comp["baseline_p50"],
                orientation="h",
                marker_color="#64748B",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Shock-Adjusted Demand",
                y=store_comp[label_col],
                x=store_comp["shock_forecast"],
                orientation="h",
                marker_color="#EF4444",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Rebalanced Allocation",
                y=store_comp[label_col],
                x=store_comp["shock_allocated"],
                orientation="h",
                marker_color="#38BDF8",
            )
        )
        fig.update_layout(
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#111827",
            height=330,
            margin=dict(l=10, r=20, t=36, b=20),
            title="Baseline vs. Shock-Adjusted Demand & Rebalanced Allocation by Store",
            xaxis_title="Units",
            yaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

    return shock_df