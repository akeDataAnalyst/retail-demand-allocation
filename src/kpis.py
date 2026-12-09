"""
KPI engine:
Gulf Tourism-Sensitive Demand Forecasting & Scarcity-Aware Allocation Planner.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two floats, returning `default` when denominator is zero or NaN."""
    if denominator is None or np.isnan(denominator) or denominator == 0:
        return default
    return float(numerator) / float(denominator)


def compute_wmape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Compute volume-weighted error rate: sum(|actual - forecast|) / sum(actual)."""
    actual_arr = np.asarray(actual, dtype=float)
    forecast_arr = np.asarray(forecast, dtype=float)
    total_actual = np.sum(np.abs(actual_arr))
    if total_actual <= 0:
        return np.nan
    return float(np.sum(np.abs(actual_arr - forecast_arr)) / total_actual)


def compute_forecast_accuracy(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Compute Forecast Accuracy defined as 1 - WMAPE."""
    wmape = compute_wmape(actual, forecast)
    return np.nan if np.isnan(wmape) else float(1.0 - wmape)


def compute_forecast_bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Compute signed forecast bias: sum(forecast - actual) / sum(actual)."""
    actual_arr = np.asarray(actual, dtype=float)
    forecast_arr = np.asarray(forecast, dtype=float)
    total_actual = np.sum(np.abs(actual_arr))
    if total_actual <= 0:
        return np.nan
    return float(np.sum(forecast_arr - actual_arr) / total_actual)


def compute_forecast_kpis(
    df: pd.DataFrame,
    actual_col: str = "target_demand",
    forecast_col: str = "forecast_p50",
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute WMAPE, Forecast Accuracy (1 - WMAPE), and Forecast Bias overall or by group.
    """
    keys = group_cols or []

    def _calc(grp: pd.DataFrame) -> Dict:
        actual = grp[actual_col].to_numpy(dtype=float)
        pred = grp[forecast_col].to_numpy(dtype=float)
        wmape = compute_wmape(actual, pred)
        acc = compute_forecast_accuracy(actual, pred)
        bias = compute_forecast_bias(actual, pred)
        return {
            "actual_units": round(float(np.sum(actual)), 2),
            "forecast_units": round(float(np.sum(pred)), 2),
            "wmape": round(wmape, 4) if pd.notna(wmape) else np.nan,
            "forecast_accuracy": round(acc, 4) if pd.notna(acc) else np.nan,
            "forecast_bias": round(bias, 4) if pd.notna(bias) else np.nan,
        }

    if not keys:
        return pd.DataFrame([_calc(df)])

    rows: List[Dict] = []
    for g_vals, grp in df.groupby(keys, dropna=False):
        rec = _calc(grp)
        vals_tuple = g_vals if isinstance(g_vals, tuple) else (g_vals,)
        for col_name, val in zip(keys, vals_tuple):
            rec[col_name] = val
        rows.append(rec)

    return pd.DataFrame(rows)


def compute_supply_and_allocation_kpis(
    df: pd.DataFrame,
    unconstrained_col: str = "unconstrained_demand",
    forecast_col: str = "forecast_p50",
    constrained_supply_col: str = "constrained_supply",
    allocated_col: str = "allocated_units",
    client_demand_col: str = "client_specific_demand",
    client_allocated_col: str = "client_allocated_units",
    cap_col: str = "allocation_cap_units",
    scarcity_tier_col: str = "scarcity_tier",
    icon_tier_name: str = "Icon_High_Desirability",
    icon_policy_target_rate: float = 0.65,
    price_col: str = "unit_price_aed",
) -> Dict[str, float]:
    """
    Compute network-level luxury supply, scarcity, and allocation KPIs:
    - unconstrained_demand
    - constrained_supply
    - constrained_supply_coverage
    - unmet_constrained_demand & unmet_constrained_revenue_aed
    - client_demand_coverage
    - icon_availability_rate & icon_policy_attainment_ratio
    - over_exposure_risk_rate & over_exposure_units
    - max_allocation_concentration_share
    """
    work = df.copy()

    unconstrained_units = float(work[unconstrained_col].sum()) if unconstrained_col in work.columns else 0.0
    constrained_units = float(work[constrained_supply_col].sum()) if constrained_supply_col in work.columns else 0.0

    alloc_col_active = allocated_col if allocated_col in work.columns else constrained_supply_col
    allocated_units = float(work[alloc_col_active].sum()) if alloc_col_active in work.columns else 0.0

    forecast_units = float(work[forecast_col].sum()) if forecast_col in work.columns else unconstrained_units
    unmet_constrained_units = max(0.0, forecast_units - allocated_units)

    unit_price = work[price_col].to_numpy(dtype=float) if price_col in work.columns else np.ones(len(work))
    unmet_constrained_rev = float(np.sum(np.maximum(0.0, work[forecast_col].to_numpy(dtype=float) - work[alloc_col_active].to_numpy(dtype=float)) * unit_price)) if forecast_col in work.columns and alloc_col_active in work.columns else 0.0

    # Client demand coverage
    if client_demand_col in work.columns:
        client_dem = float(work[client_demand_col].sum())
        if client_allocated_col in work.columns:
            client_cov_units = float(work[client_allocated_col].sum())
        else:
            client_share_est = np.where(
                work[unconstrained_col].to_numpy(dtype=float) > 0,
                np.clip(work[client_demand_col].to_numpy(dtype=float) / np.maximum(work[unconstrained_col].to_numpy(dtype=float), 1.0), 0.0, 1.0),
                0.0,
            )
            client_cov_units = float(np.sum(work[alloc_col_active].to_numpy(dtype=float) * client_share_est))
        client_demand_coverage = _safe_divide(client_cov_units, client_dem, default=1.0)
    else:
        client_demand_coverage = np.nan

    # Icon availability rate (relative to icon demand and policy target)
    if scarcity_tier_col in work.columns:
        icon_mask = work[scarcity_tier_col] == icon_tier_name
        if icon_mask.any():
            icon_sub = work.loc[icon_mask]
            icon_dem = float(icon_sub[unconstrained_col].sum()) if unconstrained_col in icon_sub.columns else 0.0
            icon_alloc = float(icon_sub[alloc_col_active].sum()) if alloc_col_active in icon_sub.columns else 0.0
            icon_availability_rate = min(1.0, _safe_divide(icon_alloc, icon_dem, default=1.0)) if icon_dem > 0 else 1.0
            icon_policy_attainment = _safe_divide(icon_availability_rate, icon_policy_target_rate, default=1.0)
        else:
            icon_availability_rate = np.nan
            icon_policy_attainment = np.nan
    else:
        icon_availability_rate = np.nan
        icon_policy_attainment = np.nan

    # Over-exposure risk (rows or units exceeding policy allocation cap)
    if cap_col in work.columns and alloc_col_active in work.columns:
        alloc_arr = work[alloc_col_active].to_numpy(dtype=float)
        cap_arr = work[cap_col].to_numpy(dtype=float)
        over_mask = alloc_arr > cap_arr
        over_exposure_units = float(np.sum(np.maximum(0.0, alloc_arr - cap_arr)))
        over_exposure_risk_rate = float(np.mean(over_mask)) if len(work) > 0 else 0.0
    else:
        over_exposure_units = 0.0
        over_exposure_risk_rate = 0.0

    # Allocation concentration across stores (max store share of scarce/allocated units)
    if "store_id" in work.columns and alloc_col_active in work.columns and allocated_units > 0:
        store_shares = work.groupby("store_id")[alloc_col_active].sum() / allocated_units
        max_allocation_concentration = float(store_shares.max())
    else:
        max_allocation_concentration = np.nan

    return {
        "unconstrained_demand": round(unconstrained_units, 2),
        "constrained_supply": round(constrained_units, 2),
        "allocated_units": round(allocated_units, 2),
        "constrained_supply_coverage": round(_safe_divide(constrained_units, unconstrained_units, default=1.0), 4),
        "unmet_constrained_demand": round(unmet_constrained_units, 2),
        "unmet_constrained_revenue_aed": round(unmet_constrained_rev, 2),
        "client_demand_coverage": round(float(client_demand_coverage), 4) if pd.notna(client_demand_coverage) else np.nan,
        "icon_availability_rate": round(float(icon_availability_rate), 4) if pd.notna(icon_availability_rate) else np.nan,
        "icon_policy_attainment_ratio": round(float(icon_policy_attainment), 4) if pd.notna(icon_policy_attainment) else np.nan,
        "over_exposure_risk_rate": round(over_exposure_risk_rate, 4),
        "over_exposure_units": round(over_exposure_units, 2),
        "max_allocation_concentration": round(float(max_allocation_concentration), 4) if pd.notna(max_allocation_concentration) else np.nan,
    }


def compute_allocation_concentration_by_store(
    df: pd.DataFrame,
    allocated_col: str = "allocated_units",
    scarcity_tier_col: str = "scarcity_tier",
    icon_tier_name: str = "Icon_High_Desirability",
) -> pd.DataFrame:
    """
    Compute store-level allocation concentration across all units and specifically
    for scarce `Icon_High_Desirability` items.
    """
    alloc_col = allocated_col if allocated_col in df.columns else "constrained_supply"
    total_alloc = float(df[alloc_col].sum())

    store_grp = (
        df.groupby("store_id", as_index=False)[alloc_col]
        .sum()
        .rename(columns={alloc_col: "store_allocated_units"})
    )
    store_grp["allocation_concentration_share"] = store_grp["store_allocated_units"].apply(
        lambda x: round(_safe_divide(x, total_alloc, default=0.0), 4)
    )

    if scarcity_tier_col in df.columns:
        icon_df = df[df[scarcity_tier_col] == icon_tier_name]
        icon_total = float(icon_df[alloc_col].sum())
        icon_grp = (
            icon_df.groupby("store_id", as_index=False)[alloc_col]
            .sum()
            .rename(columns={alloc_col: "icon_allocated_units"})
        )
        icon_grp["icon_concentration_share"] = icon_grp["icon_allocated_units"].apply(
            lambda x: round(_safe_divide(x, icon_total, default=0.0), 4)
        )
        store_grp = store_grp.merge(icon_grp, on="store_id", how="left").fillna(
            {"icon_allocated_units": 0.0, "icon_concentration_share": 0.0}
        )

    return store_grp.sort_values("allocation_concentration_share", ascending=False).reset_index(drop=True)


def compute_shock_kpis(
    df: pd.DataFrame,
    baseline_forecast_col: str = "forecast_p50",
    shock_forecast_col: str = "shock_adjusted_forecast",
    price_col: str = "unit_price_aed",
    by_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute shock-adjusted demand and demand downside exposure (in units and AED revenue)
    when comparing a baseline forecast to a geopolitical/tourism shock forecast.
    """
    if shock_forecast_col not in df.columns:
        raise ValueError(f"Missing required column `{shock_forecast_col}` for shock KPI calculation.")

    work = df.copy()
    base_arr = work[baseline_forecast_col].to_numpy(dtype=float)
    shock_arr = work[shock_forecast_col].to_numpy(dtype=float)
    price_arr = work[price_col].to_numpy(dtype=float) if price_col in work.columns else np.ones(len(work))

    work["_base_units"] = base_arr
    work["_shock_units"] = shock_arr
    work["_downside_units"] = np.maximum(0.0, base_arr - shock_arr)
    work["_base_rev_aed"] = base_arr * price_arr
    work["_shock_rev_aed"] = shock_arr * price_arr
    work["_downside_rev_aed"] = work["_downside_units"] * price_arr

    def _agg(sub: pd.DataFrame) -> Dict:
        base_u = float(sub["_base_units"].sum())
        shock_u = float(sub["_shock_units"].sum())
        down_u = float(sub["_downside_units"].sum())
        base_r = float(sub["_base_rev_aed"].sum())
        shock_r = float(sub["_shock_rev_aed"].sum())
        down_r = float(sub["_downside_rev_aed"].sum())
        return {
            "baseline_forecast_units": round(base_u, 2),
            "shock_adjusted_forecast_units": round(shock_u, 2),
            "demand_downside_exposure_units": round(down_u, 2),
            "demand_downside_exposure_pct": round(_safe_divide(down_u, base_u, default=0.0), 4),
            "baseline_forecast_revenue_aed": round(base_r, 2),
            "shock_adjusted_revenue_aed": round(shock_r, 2),
            "demand_downside_exposure_aed": round(down_r, 2),
        }

    if not by_cols:
        return pd.DataFrame([_agg(work)])

    rows: List[Dict] = []
    for g_vals, grp in work.groupby(by_cols, dropna=False):
        rec = _agg(grp)
        vals_tuple = g_vals if isinstance(g_vals, tuple) else (g_vals,)
        for col_name, val in zip(by_cols, vals_tuple):
            rec[col_name] = val
        rows.append(rec)

    return pd.DataFrame(rows)