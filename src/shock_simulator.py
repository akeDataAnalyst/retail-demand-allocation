"""
Geopolitical and tourism shock simulator:
Gulf Tourism-Sensitive Demand Forecasting & Scarcity-Aware Allocation Planner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.allocator import allocate_scarcity_plan


DEFAULT_RESILIENT_METIERS: List[str] = [
    "Leather Goods",
    "Jewelry",
    "Watches",
    "Ready-to-Wear",
    "Home & Equestrian",
]


def load_scenarios_config(scenarios_path: Path) -> Dict:
    """Load scenario definitions from YAML."""
    with Path(scenarios_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def compute_shock_demand_multiplier(
    df: pd.DataFrame,
    tourism_change_pct: float = -0.40,
    mall_footfall_change_pct: float = -0.30,
    flight_capacity_change_pct: float = -0.35,
    local_vip_resilience_multiplier: float = 1.05,
    reallocate_to_local_categories: bool = True,
    resilient_metiers: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Compute a row-level shock multiplier combining:
    - Store tourist vs. local VIP sales share (`tourist_sales_share`, `local_vip_share`)
    - Store sensitivity (`tourism_elasticity`, `footfall_elasticity`)
    - Macro tourism, mall footfall, and flight-capacity percentage changes
    - Optional rebalancing toward resilient local-client categories (`resilient_metiers`)
    """
    n_rows = len(df)
    if n_rows == 0:
        return np.array([], dtype=float)

    t_share = (
        df["tourist_sales_share"].fillna(0.45).to_numpy(dtype=float)
        if "tourist_sales_share" in df.columns
        else np.full(n_rows, 0.45)
    )
    l_share = (
        df["local_vip_share"].fillna(0.55).to_numpy(dtype=float)
        if "local_vip_share" in df.columns
        else np.clip(1.0 - t_share, 0.0, 1.0)
    )
    t_elast = (
        df["tourism_elasticity"].fillna(0.80).to_numpy(dtype=float)
        if "tourism_elasticity" in df.columns
        else np.full(n_rows, 0.80)
    )
    f_elast = (
        df["footfall_elasticity"].fillna(0.80).to_numpy(dtype=float)
        if "footfall_elasticity" in df.columns
        else np.full(n_rows, 0.80)
    )

    travel_shock = 0.60 * tourism_change_pct + 0.40 * flight_capacity_change_pct
    tourist_factor = np.clip(1.0 + travel_shock * t_elast, 0.15, 1.80)
    footfall_factor = np.clip(1.0 + mall_footfall_change_pct * f_elast, 0.20, 1.80)

    local_factor = np.full(n_rows, local_vip_resilience_multiplier, dtype=float)
    if reallocate_to_local_categories and "metier" in df.columns:
        resilient_set = set(resilient_metiers or DEFAULT_RESILIENT_METIERS)
        is_resilient = df["metier"].isin(resilient_set).to_numpy(dtype=bool)
        if tourism_change_pct < 0 or mall_footfall_change_pct < 0:
            local_factor = np.where(
                is_resilient,
                local_vip_resilience_multiplier * 1.06,
                local_vip_resilience_multiplier * 0.90,
            )
        else:
            local_factor = np.where(
                is_resilient,
                local_vip_resilience_multiplier * 1.04,
                local_vip_resilience_multiplier,
            )

    combined_multiplier = (
        t_share * (0.65 * tourist_factor + 0.35 * footfall_factor)
        + l_share * local_factor
    )
    return np.round(np.clip(combined_multiplier, 0.15, 2.00), 4)


def simulate_tourism_shock(
    df: pd.DataFrame,
    policy_cfg: Dict,
    scenario_cfg: Optional[Dict] = None,
    tourism_change_pct: float = -0.40,
    mall_footfall_change_pct: float = -0.30,
    flight_capacity_change_pct: float = -0.35,
    local_vip_resilience_multiplier: float = 1.05,
    reallocate_to_local_categories: bool = True,
    resilient_metiers: Optional[List[str]] = None,
    base_p10_col: str = "forecast_p10",
    base_p50_col: str = "forecast_p50",
    base_p90_col: str = "forecast_p90",
    rebalance_supply_to_resilient: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simulate a tourism/geopolitical shock scenario on top of baseline forecasts:
    1. Scales P10, P50, and P90 forecasts using store/category shock sensitivity.
    2. Optionally redistributes available supply pool toward resilient local-client stores & metiers
       while keeping total supply pool conserved per (week_start, sku_id).
    3. Re-runs the scarcity allocation engine to produce shock-adjusted allocations.

    Returns `(shock_df, tradeoff_summary_df)`.
    """
    if scenario_cfg:
        tourism_change_pct = float(scenario_cfg.get("tourism_change_pct", tourism_change_pct))
        mall_footfall_change_pct = float(scenario_cfg.get("mall_footfall_change_pct", mall_footfall_change_pct))
        flight_capacity_change_pct = float(scenario_cfg.get("flight_capacity_change_pct", flight_capacity_change_pct))
        local_vip_resilience_multiplier = float(
            scenario_cfg.get("local_vip_resilience_multiplier", local_vip_resilience_multiplier)
        )
        reallocate_to_local_categories = bool(
            scenario_cfg.get("reallocate_to_local_categories", reallocate_to_local_categories)
        )
        resilient_metiers = scenario_cfg.get("resilient_metiers", resilient_metiers)

    work = df.reset_index(drop=True).copy()
    multiplier = compute_shock_demand_multiplier(
        df=work,
        tourism_change_pct=tourism_change_pct,
        mall_footfall_change_pct=mall_footfall_change_pct,
        flight_capacity_change_pct=flight_capacity_change_pct,
        local_vip_resilience_multiplier=local_vip_resilience_multiplier,
        reallocate_to_local_categories=reallocate_to_local_categories,
        resilient_metiers=resilient_metiers,
    )

    p10_base = (
        work[base_p10_col].to_numpy(dtype=float)
        if base_p10_col in work.columns
        else work[base_p50_col].to_numpy(dtype=float) * 0.75
    )
    p50_base = work[base_p50_col].to_numpy(dtype=float)
    p90_base = (
        work[base_p90_col].to_numpy(dtype=float)
        if base_p90_col in work.columns
        else work[base_p50_col].to_numpy(dtype=float) * 1.25
    )

    work["shock_multiplier"] = multiplier
    work["shock_forecast_p10"] = np.round(np.maximum(0.0, p10_base * multiplier), 3)
    work["shock_forecast_p50"] = np.round(np.maximum(0.0, p50_base * multiplier), 3)
    work["shock_forecast_p90"] = np.round(
        np.maximum(work["shock_forecast_p50"], p90_base * multiplier),
        3,
    )
    work["shock_adjusted_forecast"] = work["shock_forecast_p50"]
    work["demand_downside_units"] = np.round(np.maximum(0.0, p50_base - work["shock_forecast_p50"]), 3)

    price_arr = work["unit_price_aed"].to_numpy(dtype=float) if "unit_price_aed" in work.columns else np.ones(len(work))
    work["baseline_revenue_aed"] = np.round(p50_base * price_arr, 2)
    work["shock_revenue_aed"] = np.round(work["shock_forecast_p50"] * price_arr, 2)
    work["demand_downside_revenue_aed"] = np.round(work["demand_downside_units"] * price_arr, 2)

    if rebalance_supply_to_resilient and "available_supply" in work.columns:
        local_share = (
            work["local_vip_share"].fillna(0.55).to_numpy(dtype=float)
            if "local_vip_share" in work.columns
            else np.full(len(work), 0.55)
        )
        resilient_set = set(resilient_metiers or DEFAULT_RESILIENT_METIERS)
        is_resilient = (
            work["metier"].isin(resilient_set).to_numpy(dtype=float)
            if "metier" in work.columns
            else np.ones(len(work))
        )
        work["_rebalance_weight"] = np.clip(0.75 + 0.45 * local_share + 0.15 * is_resilient, 0.50, 1.50)
        work["_pos"] = np.arange(len(work), dtype=int)

        group_cols = ["week_start", "sku_id"] if "week_start" in work.columns else ["sku_id"]
        rebalanced_supply = work["available_supply"].to_numpy(dtype=float).copy()

        for _, grp in work.groupby(group_cols, dropna=False, sort=False):
            pos_arr = grp["_pos"].to_numpy(dtype=int)
            grp_supply = grp["available_supply"].to_numpy(dtype=float)
            total_pool = float(np.sum(grp_supply))
            if total_pool <= 0:
                continue

            weights = grp["_rebalance_weight"].to_numpy(dtype=float)
            weight_sum = float(np.sum(weights))
            if weight_sum > 0:
                norm_w = weights / weight_sum
                orig_w = grp_supply / total_pool
                blended_w = 0.50 * orig_w + 0.50 * norm_w
                blended_w = blended_w / float(np.sum(blended_w))
                rebalanced_supply[pos_arr] = np.round(total_pool * blended_w, 2)

        work.drop(columns=["_rebalance_weight", "_pos"], inplace=True)
        work["shock_available_supply"] = rebalanced_supply
        supply_col_for_alloc = "shock_available_supply"
    else:
        supply_col_for_alloc = "available_supply" if "available_supply" in work.columns else None

    shock_alloc_df, _ = allocate_scarcity_plan(
        df=work,
        policy_cfg=policy_cfg,
        p10_col="shock_forecast_p10",
        p50_col="shock_forecast_p50",
        p90_col="shock_forecast_p90",
        total_supply_col=supply_col_for_alloc,
    )

    tradeoff_df = build_tradeoff_summary(
        shock_df=shock_alloc_df,
        baseline_df=df,
        tourism_change_pct=tourism_change_pct,
        mall_footfall_change_pct=mall_footfall_change_pct,
    )
    return shock_alloc_df, tradeoff_df


def build_tradeoff_summary(
    shock_df: pd.DataFrame,
    baseline_df: Optional[pd.DataFrame] = None,
    tourism_change_pct: float = -0.40,
    mall_footfall_change_pct: float = -0.30,
) -> pd.DataFrame:
    """
    Summarize the four luxury planning trade-offs for a scenario:
    1. Sales Opportunity vs. Unmet Demand
    2. Exclusivity & Over-Exposure Risk
    3. Inventory Holding & Sleeping Stock Cost
    4. LDC & Cross-Border Customs Feasibility
    """
    price_arr = shock_df["unit_price_aed"].to_numpy(dtype=float) if "unit_price_aed" in shock_df.columns else np.ones(len(shock_df))
    alloc_arr = shock_df["allocated_units"].to_numpy(dtype=float) if "allocated_units" in shock_df.columns else np.zeros(len(shock_df))
    forecast_arr = shock_df["policy_forecast_demand"].to_numpy(dtype=float) if "policy_forecast_demand" in shock_df.columns else np.zeros(len(shock_df))

    captured_sales_aed = float(np.sum(np.minimum(alloc_arr, forecast_arr) * price_arr))
    unmet_demand_units = float(np.sum(np.maximum(0.0, forecast_arr - alloc_arr)))
    unmet_demand_aed = float(np.sum(np.maximum(0.0, forecast_arr - alloc_arr) * price_arr))

    over_exp_units = float(shock_df["over_exposure_units"].sum()) if "over_exposure_units" in shock_df.columns else 0.0
    over_exp_rate = float(shock_df["over_exposure_flag"].mean()) if "over_exposure_flag" in shock_df.columns and len(shock_df) > 0 else 0.0

    excess_units = float(np.sum(np.maximum(0.0, alloc_arr - forecast_arr)))
    holding_cost_proxy_aed = round(excess_units * float(np.mean(price_arr)) * 0.03, 2) if len(price_arr) > 0 else 0.0

    holdback_units = int(round(float(shock_df["ldc_holdback_units"].sum()))) if "ldc_holdback_units" in shock_df.columns else 0
    avg_lead_time = round(float(shock_df["lead_time_weeks"].mean()), 1) if "lead_time_weeks" in shock_df.columns and len(shock_df) > 0 else 4.0

    base_units = float(baseline_df["forecast_p50"].sum()) if (baseline_df is not None and "forecast_p50" in baseline_df.columns) else float(forecast_arr.sum())
    shock_units = float(forecast_arr.sum())
    unit_delta_pct = ((shock_units - base_units) / base_units * 100.0) if base_units > 0 else 0.0

    rows = [
        {
            "tradeoff_dimension": "1. Sales Opportunity vs. Unmet Demand",
            "key_metric": f"AED {captured_sales_aed:,.0f} captured | {unmet_demand_units:,.0f} units (AED {unmet_demand_aed:,.0f}) unmet",
            "scenario_impact": f"Shock demand shift: {unit_delta_pct:+.1f}% (Tourism {tourism_change_pct*100:+.0f}%, Footfall {mall_footfall_change_pct*100:+.0f}%)",
            "planning_action": "Prioritize high-margin local VIP conversions and protect core availability without chasing low-margin overflow.",
        },
        {
            "tradeoff_dimension": "2. Exclusivity & Over-Exposure Risk",
            "key_metric": f"{over_exp_rate:.1%} cap breach rate ({over_exp_units:,.0f} excess cap units)",
            "scenario_impact": "Prevents scarce Icon stock from piling up in slower tourist-mall footfall weeks.",
            "planning_action": "Enforce P10 quantiles and strict per-boutique caps on Icon_High_Desirability pieces.",
        },
        {
            "tradeoff_dimension": "3. Inventory Holding & Sleeping Stock Cost",
            "key_metric": f"{excess_units:,.0f} potential excess units (~AED {holding_cost_proxy_aed:,.0f} weekly carrying proxy)",
            "scenario_impact": "Reduces slow/sleeping stock buildup on seasonal/temporal items in softer mall traffic.",
            "planning_action": "Reallocate surplus units to local-VIP stores or execute group-compliant destocking/transfers.",
        },
        {
            "tradeoff_dimension": "4. LDC & Cross-Border Customs Feasibility",
            "key_metric": f"{holdback_units:,} units held at LDC | Avg lead time: {avg_lead_time} weeks",
            "scenario_impact": "Cross-border GCC shipments (Kuwait, Doha, Bahrain) require customs lead-time buffers during disruptions.",
            "planning_action": "Retain targeted LDC client holdback and align dispatch cutoffs with GCC customs and store stockroom space.",
        },
    ]
    return pd.DataFrame(rows)