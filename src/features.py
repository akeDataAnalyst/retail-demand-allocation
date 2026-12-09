"""
Feature engineering and demand uncensoring:
Gulf Tourism-Sensitive Demand Forecasting & Scarcity-Aware Allocation Planner.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


LAG_WINDOWS: List[int] = [1, 2, 4, 8, 12, 52]
ROLL_WINDOWS: List[int] = [4, 8, 12]


def uncensor_demand(
    df: pd.DataFrame,
    sales_col: str = "observed_sales",
    stockout_col: str = "stockout_flag",
    cap_col: Optional[str] = "allocation_cap_units",
    true_unconstrained_col: Optional[str] = "unconstrained_demand",
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Reconstruct a clean demand target (`target_demand`) from censored historical sales.
    - If `true_unconstrained_col` is present in `df`, preserves it cleanly while also exposing
      `estimated_uncensored_demand` so models can be tested against both ground truth and
      POS-only uncensoring.
    - When uncensoring from POS data, censored rows (`stockout_flag == 1` or hitting allocation cap)
      are scaled up using trailing 8-week uncensored average demand per store-SKU.
    """
    group_cols = group_cols or ["store_id", "sku_id"]
    out = df.sort_values(group_cols + ["week_start"]).copy()

    sales = out[sales_col].astype(float)
    stockout = out[stockout_col].astype(int) if stockout_col in out.columns else pd.Series(0, index=out.index)

    censored_mask = stockout == 1
    if cap_col and cap_col in out.columns:
        censored_mask = censored_mask | (sales >= out[cap_col].astype(float))

    uncensored_proxy = sales.where(~censored_mask, np.nan)
    trailing_mean = (
        uncensored_proxy.groupby([out[c] for c in group_cols])
        .transform(lambda s: s.shift(1).rolling(window=8, min_periods=1).mean())
        .fillna(sales)
    )

    uplift_factor = np.where(
        censored_mask,
        np.maximum(1.0, trailing_mean / np.maximum(sales, 1.0)),
        1.0,
    )
    estimated_uncensored = np.round(sales * np.clip(uplift_factor, 1.0, 2.5), 2)
    out["estimated_uncensored_demand"] = estimated_uncensored

    if true_unconstrained_col and true_unconstrained_col in out.columns:
        out["target_demand"] = out[true_unconstrained_col].astype(float)
    else:
        out["target_demand"] = out["estimated_uncensored_demand"]

    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    target_col: str = "target_demand",
    group_cols: Optional[List[str]] = None,
    lags: Optional[List[int]] = None,
    windows: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Add leak-safe lagged demand and rolling statistics per store-SKU series."""
    group_cols = group_cols or ["store_id", "sku_id"]
    lags = lags or LAG_WINDOWS
    windows = windows or ROLL_WINDOWS

    out = df.sort_values(group_cols + ["week_start"]).copy()
    grouped = out.groupby([out[c] for c in group_cols])[target_col]

    for lag in lags:
        out[f"demand_lag_{lag}w"] = grouped.shift(lag)

    shifted_1w = grouped.shift(1)
    for win in windows:
        out[f"demand_roll_mean_{win}w"] = (
            shifted_1w.groupby([out[c] for c in group_cols])
            .transform(lambda s: s.rolling(window=win, min_periods=1).mean())
        )
        out[f"demand_roll_std_{win}w"] = (
            shifted_1w.groupby([out[c] for c in group_cols])
            .transform(lambda s: s.rolling(window=win, min_periods=1).std())
            .fillna(0.0)
        )

    if "stockout_flag" in out.columns:
        out["stockout_lag_1w"] = (
            out.groupby([out[c] for c in group_cols])["stockout_flag"]
            .shift(1)
            .fillna(0)
            .astype(int)
        )
        out["stockout_rate_4w"] = (
            out.groupby([out[c] for c in group_cols])["stockout_flag"]
            .transform(lambda s: s.shift(1).rolling(window=4, min_periods=1).mean())
            .fillna(0.0)
        )

    return out


def add_calendar_and_tourism_features(
    df: pd.DataFrame,
    fact_macro: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Merge macro tourism/footfall/flight signals and derive interaction terms."""
    out = df.copy()
    out["week_start"] = pd.to_datetime(out["week_start"])

    if fact_macro is not None and not fact_macro.empty:
        macro = fact_macro.copy()
        macro["week_start"] = pd.to_datetime(macro["week_start"])
        macro_cols = [c for c in macro.columns if c not in out.columns or c == "week_start"]
        out = out.merge(macro[macro_cols], on="week_start", how="left")

    out["week_of_year"] = out["week_start"].dt.isocalendar().week.astype(int)
    out["month"] = out["week_start"].dt.month.astype(int)
    out["quarter"] = out["week_start"].dt.quarter.astype(int)

    if "launch_date" in out.columns:
        launch_dt = pd.to_datetime(out["launch_date"])
        out["sku_age_weeks"] = np.maximum(
            0, ((out["week_start"] - launch_dt).dt.days // 7).fillna(0).astype(int)
        )
    else:
        out["sku_age_weeks"] = 0

    if "tourism_arrivals_index" in out.columns and "tourist_sales_share" in out.columns:
        out["weighted_tourism_exposure"] = (
            out["tourism_arrivals_index"] * out["tourist_sales_share"]
        ).round(4)

    if "mall_footfall_index" in out.columns and "footfall_elasticity" in out.columns:
        out["weighted_footfall_signal"] = (
            out["mall_footfall_index"] * out["footfall_elasticity"]
        ).round(4)

    if "flight_traffic_index" in out.columns and "tourism_arrivals_index" in out.columns:
        out["travel_composite_index"] = (
            0.5 * out["tourism_arrivals_index"] + 0.5 * out["flight_traffic_index"]
        ).round(4)

    return out


def build_forecast_features(
    fact_demand: pd.DataFrame,
    fact_supply: Optional[pd.DataFrame] = None,
    dim_store: Optional[pd.DataFrame] = None,
    dim_sku: Optional[pd.DataFrame] = None,
    fact_macro: Optional[pd.DataFrame] = None,
    use_true_unconstrained_if_available: bool = True,
) -> pd.DataFrame:
    """
    Orchestrate full feature engineering pipeline for Project 1 forecasting models.
    Saves or returns a clean modeling dataset ready for backtesting.
    """
    df = fact_demand.copy()
    df["week_start"] = pd.to_datetime(df["week_start"])

    if fact_supply is not None and not fact_supply.empty:
        sup = fact_supply.copy()
        sup["week_start"] = pd.to_datetime(sup["week_start"])
        merge_cols = [c for c in sup.columns if c not in df.columns or c in ["week_start", "store_id", "sku_id"]]
        df = df.merge(sup[merge_cols], on=["week_start", "store_id", "sku_id"], how="left")

    if dim_store is not None and not dim_store.empty:
        st_cols = [c for c in dim_store.columns if c not in df.columns or c == "store_id"]
        df = df.merge(dim_store[st_cols], on="store_id", how="left")

    if dim_sku is not None and not dim_sku.empty:
        sku_cols = [c for c in dim_sku.columns if c not in df.columns or c == "sku_id"]
        df = df.merge(dim_sku[sku_cols], on="sku_id", how="left")

    true_col = "unconstrained_demand" if (use_true_unconstrained_if_available and "unconstrained_demand" in df.columns) else None
    df = uncensor_demand(df=df, true_unconstrained_col=true_col)
    df = add_lag_and_rolling_features(df=df, target_col="target_demand")
    df = add_calendar_and_tourism_features(df=df, fact_macro=fact_macro)

    # Encode categoricals for tree models while keeping readable string columns
    for cat_col in ["store_id", "sku_id", "metier", "scarcity_tier", "store_tier"]:
        if cat_col in df.columns:
            df[f"{cat_col}_code"] = df[cat_col].astype("category").cat.codes

    # Fill early lag NaNs cleanly after feature creation
    lag_cols = [c for c in df.columns if c.startswith("demand_lag_") or c.startswith("demand_roll_mean_")]
    for col in lag_cols:
        df[col] = df[col].fillna(df["target_demand"].median())

    return df.sort_values(["week_start", "store_id", "sku_id"]).reset_index(drop=True)


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    raw_dir = project_dir / "data" / "raw"
    proc_dir = project_dir / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    demand_df = pd.read_parquet(raw_dir / "fact_weekly_demand.parquet")
    supply_df = pd.read_parquet(raw_dir / "fact_supply_constraints.parquet")
    store_df = pd.read_parquet(raw_dir / "dim_store.parquet")
    sku_df = pd.read_parquet(raw_dir / "dim_sku.parquet")
    macro_df = pd.read_parquet(raw_dir / "fact_macro_tourism.parquet")

    features_df = build_forecast_features(
        fact_demand=demand_df,
        fact_supply=supply_df,
        dim_store=store_df,
        dim_sku=sku_df,
        fact_macro=macro_df,
    )
    output_path = proc_dir / "features_weekly_demand.parquet"
    features_df.to_parquet(output_path, index=False)
    print(f"Saved {len(features_df):,} rows and {features_df.shape[1]} columns to {output_path}")