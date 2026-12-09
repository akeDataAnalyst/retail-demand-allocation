"""
Scarcity-aware allocation and planner override engine:
Gulf Tourism-Sensitive Demand Forecasting & Scarcity-Aware Allocation Planner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


PEAK_FLAG_COLS: List[str] = [
    "is_ramadan_eid_peak",
    "is_winter_peak",
    "is_year_end_gifting",
]


def load_policy_config(policy_path: Path) -> Dict:
    """Load scarcity policy rules from YAML."""
    with Path(policy_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def select_policy_forecast(
    df: pd.DataFrame,
    policy_cfg: Dict,
    p10_col: str = "forecast_p10",
    p50_col: str = "forecast_p50",
    p90_col: str = "forecast_p90",
) -> pd.DataFrame:
    """
    Select P10, P50, or P90 forecast per row according to scarcity tier policy
    and peak seasonal indicators.
    """
    out = df.reset_index(drop=True).copy()
    tiers_cfg = policy_cfg.get("scarcity_tiers", {})

    p10_arr = (
        out[p10_col].to_numpy(dtype=float)
        if p10_col in out.columns
        else out[p50_col].to_numpy(dtype=float) * 0.75
    )
    p50_arr = out[p50_col].to_numpy(dtype=float)
    p90_arr = (
        out[p90_col].to_numpy(dtype=float)
        if p90_col in out.columns
        else out[p50_col].to_numpy(dtype=float) * 1.25
    )

    active_peak = np.zeros(len(out), dtype=bool)
    for col in PEAK_FLAG_COLS:
        if col in out.columns:
            active_peak = active_peak | (out[col].fillna(0).to_numpy(dtype=int) == 1)

    selected_vals = np.empty(len(out), dtype=float)
    selected_labels: List[str] = []

    for idx, row in enumerate(out.itertuples(index=False)):
        tier_name = getattr(row, "scarcity_tier", "Core_Permanent")
        t_cfg = tiers_cfg.get(tier_name, {})
        q_choice = (
            t_cfg.get("peak_forecast_quantile", t_cfg.get("forecast_quantile", "P50"))
            if active_peak[idx]
            else t_cfg.get("forecast_quantile", "P50")
        )

        if q_choice == "P10":
            selected_vals[idx] = p10_arr[idx]
            selected_labels.append("P10")
        elif q_choice == "P90":
            selected_vals[idx] = p90_arr[idx]
            selected_labels.append("P90")
        else:
            selected_vals[idx] = p50_arr[idx]
            selected_labels.append("P50")

    out["selected_forecast_quantile"] = selected_labels
    out["policy_forecast_demand"] = np.round(np.maximum(0.0, selected_vals), 3)
    return out


def compute_store_priority_score(
    df: pd.DataFrame,
    weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Compute composite priority score per store-SKU row using:
    - client_demand_coverage proxy (share of client-specific demand)
    - expected_sell_through proxy (demand relative to store cap)
    - store_strategic_tier / strategic_weight
    - tourism_shock_resilience (local_vip_share when shock is active, otherwise balanced)
    """
    w = weights or {
        "client_demand_coverage": 0.35,
        "expected_sell_through": 0.30,
        "store_strategic_tier": 0.20,
        "tourism_shock_resilience": 0.15,
    }

    demand = (
        df["policy_forecast_demand"].to_numpy(dtype=float)
        if "policy_forecast_demand" in df.columns
        else np.ones(len(df))
    )
    client_dem = (
        df["client_specific_demand"].to_numpy(dtype=float)
        if "client_specific_demand" in df.columns
        else np.zeros(len(df))
    )
    client_share = np.where(
        demand > 0,
        np.clip(client_dem / np.maximum(demand, 1.0), 0.0, 1.0),
        0.25,
    )

    cap = (
        df["allocation_cap_units"].to_numpy(dtype=float)
        if "allocation_cap_units" in df.columns
        else np.maximum(demand, 1.0)
    )
    sell_through_proxy = np.clip(demand / np.maximum(cap, 1.0), 0.0, 1.5) / 1.5

    strat_weight = (
        df["strategic_weight"].to_numpy(dtype=float)
        if "strategic_weight" in df.columns
        else np.full(len(df), 0.80)
    )
    local_share = (
        df["local_vip_share"].to_numpy(dtype=float)
        if "local_vip_share" in df.columns
        else np.full(len(df), 0.50)
    )

    shock_flag = (
        df["geopolitical_shock_flag"].fillna(0).to_numpy(dtype=int) == 1
        if "geopolitical_shock_flag" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    resilience_score = np.where(
        shock_flag,
        local_share,
        0.5 * local_share + 0.5 * strat_weight,
    )

    score = (
        w.get("client_demand_coverage", 0.35) * client_share
        + w.get("expected_sell_through", 0.30) * sell_through_proxy
        + w.get("store_strategic_tier", 0.20) * strat_weight
        + w.get("tourism_shock_resilience", 0.15) * resilience_score
    )
    return np.round(score, 5)


def allocate_scarcity_plan(
    df: pd.DataFrame,
    policy_cfg: Dict,
    p10_col: str = "forecast_p10",
    p50_col: str = "forecast_p50",
    p90_col: str = "forecast_p90",
    total_supply_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    Run constrained luxury allocation across stores per (week_start, sku_id) slice:
    1. Select P10/P50/P90 quantile forecast per scarcity tier & seasonality.
    2. Compute store priority scores and enforce allocation caps + store capacity limits.
    3. Allocate via priority waterfall: Client-Specific -> Min Presentation -> Priority Waterfall.
    4. Reserve an LDC holdback buffer per scarcity tier for VIP/client requests.
    """
    work = select_policy_forecast(
        df,
        policy_cfg=policy_cfg,
        p10_col=p10_col,
        p50_col=p50_col,
        p90_col=p90_col,
    ).reset_index(drop=True)  # Defensive guard: ensures 0..len(work)-1 positional alignment

    tiers_cfg = policy_cfg.get("scarcity_tiers", {})
    weights_cfg = policy_cfg.get("allocation_weights", {})

    if "allocation_cap_units" not in work.columns:
        work["allocation_cap_units"] = np.ceil(work["policy_forecast_demand"]).astype(int)
    if "min_presentation_stock" not in work.columns:
        work["min_presentation_stock"] = 0
    if "store_capacity_units" not in work.columns:
        work["store_capacity_units"] = 999999

    if total_supply_col and total_supply_col in work.columns:
        work["available_supply"] = work[total_supply_col].to_numpy(dtype=float)
    elif "available_supply" not in work.columns:
        if "constrained_supply" in work.columns:
            work["available_supply"] = work["constrained_supply"].to_numpy(dtype=float)
        else:
            work["available_supply"] = np.ceil(work["policy_forecast_demand"]).astype(float)

    work["store_priority_score"] = compute_store_priority_score(work, weights=weights_cfg)

    allocated_units = np.zeros(len(work), dtype=int)
    client_allocated_units = np.zeros(len(work), dtype=int)
    ldc_holdback_units = np.zeros(len(work), dtype=int)
    allocation_rationale: List[str] = [""] * len(work)

    group_cols = ["week_start", "sku_id"] if "week_start" in work.columns else ["sku_id"]

    for _, grp in work.groupby(group_cols, dropna=False, sort=False):
        idxs = grp.index.to_numpy(dtype=int)
        tier_name = (
            str(grp["scarcity_tier"].iloc[0])
            if "scarcity_tier" in grp.columns
            else "Core_Permanent"
        )
        t_cfg = tiers_cfg.get(tier_name, {})
        holdback_share = float(t_cfg.get("ldc_holdback_share", 0.0))
        prioritize_client = bool(t_cfg.get("prioritize_client_coverage", False))

        pool_supply = int(round(float(grp["available_supply"].sum())))
        holdback_pool = int(np.floor(pool_supply * holdback_share))
        distributable_pool = max(0, pool_supply - holdback_pool)

        client_dem_arr = (
            grp["client_specific_demand"].fillna(0).to_numpy(dtype=float)
            if "client_specific_demand" in grp.columns
            else np.zeros(len(idxs), dtype=float)
        )
        if holdback_pool > 0 and client_dem_arr.sum() > 0:
            hb_weights = client_dem_arr / client_dem_arr.sum()
            hb_splits = np.floor(holdback_pool * hb_weights).astype(int)
            rem_hb = holdback_pool - int(hb_splits.sum())
            for r_i in np.argsort(-hb_weights)[:rem_hb]:
                hb_splits[r_i] += 1
        else:
            hb_splits = np.zeros(len(idxs), dtype=int)

        for pos, row_idx in enumerate(idxs):
            ldc_holdback_units[row_idx] = int(hb_splits[pos])

        cap_arr = grp["allocation_cap_units"].fillna(0).to_numpy(dtype=float)
        store_cap_arr = grp["store_capacity_units"].fillna(999999).to_numpy(dtype=float)
        max_allowed = np.maximum(0, np.minimum(cap_arr, store_cap_arr).astype(int))

        min_pres_arr = (
            grp["min_presentation_stock"].fillna(0).to_numpy(dtype=float)
            if "min_presentation_stock" in grp.columns
            else np.zeros(len(idxs), dtype=float)
        )
        min_pres_allowed = np.minimum(
            max_allowed,
            np.maximum(0, np.ceil(min_pres_arr).astype(int)),
        )

        target_dem_arr = np.maximum(
            0,
            np.ceil(grp["policy_forecast_demand"].to_numpy(dtype=float)).astype(int),
        )
        row_alloc = np.zeros(len(idxs), dtype=int)
        remaining = distributable_pool

        if prioritize_client or tier_name == "Client_Specific":
            client_need = np.minimum(
                max_allowed,
                np.maximum(0, np.ceil(client_dem_arr).astype(int)),
            )
            for pos in np.argsort(-grp["store_priority_score"].to_numpy(dtype=float)):
                if remaining <= 0:
                    break
                take = min(remaining, max(0, int(client_need[pos]) - row_alloc[pos]))
                row_alloc[pos] += take
                remaining -= take

        for pos in np.argsort(-grp["store_priority_score"].to_numpy(dtype=float)):
            if remaining <= 0:
                break
            take = min(remaining, max(0, int(min_pres_allowed[pos]) - row_alloc[pos]))
            row_alloc[pos] += take
            remaining -= take

        scores = grp["store_priority_score"].to_numpy(dtype=float)
        order = np.argsort(-scores)
        while remaining > 0:
            progressed = False
            for pos in order:
                if remaining <= 0:
                    break
                headroom = min(int(max_allowed[pos]), int(target_dem_arr[pos])) - row_alloc[pos]
                if headroom > 0:
                    row_alloc[pos] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

        for pos, row_idx in enumerate(idxs):
            alloc_val = int(row_alloc[pos])
            allocated_units[row_idx] = alloc_val
            client_share_row = (
                min(1.0, client_dem_arr[pos] / max(target_dem_arr[pos], 1))
                if client_dem_arr[pos] > 0
                else 0.0
            )
            client_allocated_units[row_idx] = int(round(alloc_val * client_share_row))
            if alloc_val >= max_allowed[pos] and target_dem_arr[pos] > max_allowed[pos]:
                allocation_rationale[row_idx] = "Capped by policy exposure/capacity limit"
            elif alloc_val < target_dem_arr[pos]:
                allocation_rationale[row_idx] = "Rationed by constrained supply waterfall"
            else:
                allocation_rationale[row_idx] = "Full policy demand covered"

    work["allocated_units"] = allocated_units
    work["client_allocated_units"] = client_allocated_units
    work["ldc_holdback_units"] = ldc_holdback_units
    work["unmet_allocated_demand"] = np.maximum(
        0.0,
        work["policy_forecast_demand"] - work["allocated_units"],
    ).round(2)
    work["over_exposure_flag"] = (work["allocated_units"] > work["allocation_cap_units"]).astype(int)
    work["allocation_rationale"] = allocation_rationale

    summary_stmt = format_allocation_statement(work)
    return work, summary_stmt


def format_allocation_statement(alloc_df: pd.DataFrame, top_n_stores: int = 3) -> str:
    """
    Format a concise planner recommendation statement across top stores and LDC holdback,
    e.g., 'Allocate 8 units to Dubai Mall, 4 to Mall of the Emirates, 3 to Abu Dhabi,
    and hold 5 units for client-specific allocation.'
    """
    if alloc_df.empty:
        return "No allocation records available."

    label_col = "store_name" if "store_name" in alloc_df.columns else "store_id"
    by_store = (
        alloc_df.groupby(label_col, as_index=False)["allocated_units"]
        .sum()
        .sort_values("allocated_units", ascending=False)
    )
    holdback_total = (
        int(round(float(alloc_df["ldc_holdback_units"].sum())))
        if "ldc_holdback_units" in alloc_df.columns
        else 0
    )

    parts: List[str] = []
    top_rows = list(by_store.head(top_n_stores).itertuples(index=False))
    for i, r in enumerate(top_rows):
        units = int(round(float(r.allocated_units)))
        store_lbl = getattr(r, label_col)
        if i == 0:
            parts.append(f"Allocate {units} units to {store_lbl}")
        else:
            parts.append(f"{units} to {store_lbl}")

    if holdback_total > 0:
        parts.append(f"and hold {holdback_total} units for client-specific allocation")

    return ", ".join(parts) + "."


def apply_planner_overrides(
    alloc_df: pd.DataFrame,
    overrides: pd.DataFrame,
    override_col: str = "override_allocated_units",
) -> pd.DataFrame:
    """
    Apply manual planner overrides keyed by (week_start, store_id, sku_id) or (store_id, sku_id).
    Recomputes `final_allocated_units`, `final_unmet_demand`, `override_delta_units`, and
    `over_exposure_flag` without discarding model baseline quantities.
    """
    out = alloc_df.reset_index(drop=True).copy()
    out["final_allocated_units"] = out["allocated_units"].astype(int)
    out["override_applied_flag"] = 0

    if overrides is not None and not overrides.empty and override_col in overrides.columns:
        ov = overrides.copy()
        join_keys = (
            ["week_start", "store_id", "sku_id"]
            if ("week_start" in out.columns and "week_start" in ov.columns)
            else ["store_id", "sku_id"]
        )
        if "week_start" in join_keys:
            out["week_start"] = pd.to_datetime(out["week_start"])
            ov["week_start"] = pd.to_datetime(ov["week_start"])

        ov_clean = (
            ov[join_keys + [override_col]]
            .dropna(subset=[override_col])
            .drop_duplicates(subset=join_keys, keep="last")
        )
        merged = out.merge(ov_clean, on=join_keys, how="left", suffixes=("", "_new"))
        target_ov_col = f"{override_col}_new" if f"{override_col}_new" in merged.columns else override_col

        has_ov = merged[target_ov_col].notna()
        out["final_allocated_units"] = np.where(
            has_ov,
            np.maximum(0, np.round(merged[target_ov_col].fillna(0))).astype(int),
            out["allocated_units"].astype(int),
        )
        out["override_applied_flag"] = has_ov.astype(int)

    out["override_delta_units"] = out["final_allocated_units"] - out["allocated_units"].astype(int)
    out["final_unmet_demand"] = np.maximum(
        0.0,
        out["policy_forecast_demand"] - out["final_allocated_units"],
    ).round(2)
    out["over_exposure_flag"] = (out["final_allocated_units"] > out["allocation_cap_units"]).astype(int)
    return out