"""
Main Streamlit application:
Gulf Tourism-Sensitive Demand Forecasting & Scarcity-Aware Allocation Planner.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app.components import (
    render_allocation_matrix,
    render_kpi_overview,
    render_shock_simulator,
    render_tradeoff_panel,
)
from src.allocator import allocate_scarcity_plan, load_policy_config
from src.data_generator import generate_gulf_luxury_dataset, load_yaml_config
from src.features import build_forecast_features
from src.forecaster import evaluate_forecast_accuracy, generate_multi_model_forecasts
from src.shock_simulator import load_scenarios_config


st.set_page_config(
    page_title="Demand & Scarcity Allocation Planner",
    page_icon="👜",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp { background-color: #0B0F17; color: #F9FAFB; }
        [data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1F2937; }
        [data-testid="stMetricValue"] { color: #F9FAFB; font-weight: 700; }
        [data-testid="stMetricLabel"] { color: #9CA3AF; }
        .dev-footer {
            color: #9CA3AF;
            font-size: 0.85rem;
            padding-top: 12px;
            border-top: 1px solid #1F2937;
            margin-top: 24px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading & preparing Gulf luxury planning dataset...")
def load_or_build_planning_data(root_path_str: str, policy_cfg: dict) -> pd.DataFrame:
    """Load processed parquet data if present; otherwise run generator -> features -> forecaster -> allocator."""
    root = Path(root_path_str)
    proc_dir = root / "data" / "processed"
    alloc_path = proc_dir / "allocations_weekly_demand.parquet"
    forecast_path = proc_dir / "forecasts_weekly_demand.parquet"

    if alloc_path.exists():
        df = pd.read_parquet(alloc_path)
    elif forecast_path.exists():
        f_df = pd.read_parquet(forecast_path)
        df, _ = allocate_scarcity_plan(f_df, policy_cfg=policy_cfg)
    else:
        stores_df, skus_df, macro_df, demand_df, supply_df = generate_gulf_luxury_dataset(
            project_root=root,
            weeks=156,
            start_date="2022-01-03",
            seed=42,
            save_outputs=True,
        )
        feat_df = build_forecast_features(
            fact_demand=demand_df,
            fact_supply=supply_df,
            dim_store=stores_df,
            dim_sku=skus_df,
            fact_macro=macro_df,
        )
        f_df, _ = generate_multi_model_forecasts(feat_df, train_cutoff_date="2024-06-03")
        df, _ = allocate_scarcity_plan(f_df, policy_cfg=policy_cfg)

    df = df.reset_index(drop=True)
    df["week_start"] = pd.to_datetime(df["week_start"])
    if "store_name" not in df.columns and "store_id" in df.columns:
        stores_cfg = load_yaml_config(root / "config" / "stores.yaml")
        name_map = {s["store_id"]: s["store_name"] for s in stores_cfg.get("stores", [])}
        df["store_name"] = df["store_id"].map(name_map).fillna(df["store_id"])

    return df


def main() -> None:
    policy_cfg = load_policy_config(PROJECT_ROOT / "config" / "scarcity_policy.yaml")
    scenarios_cfg = load_scenarios_config(PROJECT_ROOT / "config" / "scenarios.yaml")

    df = load_or_build_planning_data(str(PROJECT_ROOT), policy_cfg)

    st.title("Gulf Demand Forecasting & Scarcity-Aware Allocation Planner")
    st.caption(
        "Network: Dubai Mall, Mall of the Emirates, Abu Dhabi, Kuwait, Doha & Bahrain | Supplied via Dubai LDC"
    )

    # Sidebar controls
    st.sidebar.header("Planning Controls")

    store_options = (
        ["All Stores"] + sorted(df["store_name"].dropna().unique().tolist())
        if "store_name" in df.columns
        else ["All Stores"]
    )
    selected_store = st.sidebar.selectbox("Boutique / Store", store_options, index=0)

    metier_options = (
        ["All Métiers"] + sorted(df["metier"].dropna().unique().tolist())
        if "metier" in df.columns
        else ["All Métiers"]
    )
    selected_metier = st.sidebar.selectbox("Métier", metier_options, index=0)

    family_pool = df if selected_metier == "All Métiers" else df[df["metier"] == selected_metier]
    family_options = (
        ["All Product Families"] + sorted(family_pool["product_family"].dropna().unique().tolist())
        if "product_family" in family_pool.columns
        else ["All Product Families"]
    )
    selected_family = st.sidebar.selectbox("Product Family", family_options, index=0)

    tier_options = (
        ["All Tiers"] + sorted(df["scarcity_tier"].dropna().unique().tolist())
        if "scarcity_tier" in df.columns
        else ["All Tiers"]
    )
    selected_tier = st.sidebar.selectbox("Scarcity Tier", tier_options, index=0)

    horizon_weeks = st.sidebar.select_slider("Planning Horizon (Weeks)", options=[4, 8, 12], value=4)

    # Filter horizon from latest available week
    max_wk = df["week_start"].max()
    min_horizon_wk = max_wk - pd.Timedelta(weeks=horizon_weeks - 1)
    filtered = df[(df["week_start"] >= min_horizon_wk) & (df["week_start"] <= max_wk)].copy()

    if selected_store != "All Stores" and "store_name" in filtered.columns:
        filtered = filtered[filtered["store_name"] == selected_store]
    if selected_metier != "All Métiers" and "metier" in filtered.columns:
        filtered = filtered[filtered["metier"] == selected_metier]
    if selected_family != "All Product Families" and "product_family" in filtered.columns:
        filtered = filtered[filtered["product_family"] == selected_family]
    if selected_tier != "All Tiers" and "scarcity_tier" in filtered.columns:
        filtered = filtered[filtered["scarcity_tier"] == selected_tier]

    filtered = filtered.reset_index(drop=True)

    # Forecast accuracy summary on available actuals/forecasts
    acc_val = None
    wmape_val = None
    bias_val = None
    if not filtered.empty and "target_demand" in filtered.columns and "forecast_p50" in filtered.columns:
        acc_df = evaluate_forecast_accuracy(
            filtered,
            actual_col="target_demand",
            forecast_cols=["forecast_p50"],
        )
        if not acc_df.empty:
            acc_val = acc_df.iloc[0]["forecast_accuracy"]
            wmape_val = acc_df.iloc[0]["wmape"]
            bias_val = acc_df.iloc[0]["forecast_bias"]

    tab1, tab2, tab3, tab4 = st.tabs([
        "Executive Control Tower",
        "Allocation Matrix & Overrides",
        "Tourism Shock Simulator",
        "Decision Trade-Offs",
    ])

    with tab1:
        render_kpi_overview(
            filtered,
            forecast_accuracy_val=acc_val,
            wmape_val=wmape_val,
            bias_val=bias_val,
        )

    with tab2:
        overridden_df, _ = render_allocation_matrix(
            filtered,
            exports_dir=PROJECT_ROOT / "data" / "exports",
            state_key_prefix="main_alloc",
        )
        st.session_state["latest_overridden_df"] = overridden_df

    with tab3:
        shock_sim_df = render_shock_simulator(
            base_df=filtered,
            policy_cfg=policy_cfg,
            scenarios_cfg=scenarios_cfg,
        )
        st.session_state["latest_shock_df"] = shock_sim_df

    with tab4:
        active_for_tradeoff = st.session_state.get("latest_overridden_df", filtered)
        t_pct = float(st.session_state.get("shock_tourism_slider", -40)) / 100.0
        f_pct = float(st.session_state.get("shock_footfall_slider", -30)) / 100.0
        render_tradeoff_panel(
            active_df=active_for_tradeoff,
            baseline_df=filtered,
            tourism_change_pct=t_pct,
            mall_footfall_change_pct=f_pct,
        )

    st.markdown('<div class="dev-footer"> Developed by Aklilu Abera | Retail Planner | Supply chain Data Analyst </div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()