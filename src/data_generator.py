"""
Synthetic data generator:
Gulf Tourism-Sensitive Demand Forecasting & Scarcity-Aware Allocation Planner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


DEFAULT_SKU_CATALOG: List[Dict] = [
    {
        "sku_id": "SKU-LG-001",
        "reference_code": "H082145CK",
        "metier": "Leather Goods",
        "product_family": "Structured Tote Icon",
        "colour": "Etoupe",
        "size": "25",
        "unit_price_aed": 41500.0,
        "scarcity_tier": "Icon_High_Desirability",
        "launch_week_offset": 0,
        "base_weekly_demand": 1.6,
        "client_share": 0.58,
        "material_constraint_factor": 0.62,
        "lead_time_weeks": 8.0,
    },
    {
        "sku_id": "SKU-LG-002",
        "reference_code": "H079211CC",
        "metier": "Leather Goods",
        "product_family": "Crossbody Saddle Icon",
        "colour": "Noir",
        "size": "24",
        "unit_price_aed": 36800.0,
        "scarcity_tier": "Icon_High_Desirability",
        "launch_week_offset": 4,
        "base_weekly_demand": 1.9,
        "client_share": 0.54,
        "material_constraint_factor": 0.68,
        "lead_time_weeks": 8.0,
    },
    {
        "sku_id": "SKU-LG-003",
        "reference_code": "H064821CK",
        "metier": "Leather Goods",
        "product_family": "Bespoke Collector Piece",
        "colour": "Gold",
        "size": "28",
        "unit_price_aed": 48200.0,
        "scarcity_tier": "Client_Specific",
        "launch_week_offset": 8,
        "base_weekly_demand": 0.9,
        "client_share": 0.85,
        "material_constraint_factor": 0.55,
        "lead_time_weeks": 10.0,
    },
    {
        "sku_id": "SKU-LG-004",
        "reference_code": "H051300CC",
        "metier": "Leather Goods",
        "product_family": "Small Leather Goods",
        "colour": "Rouge H",
        "size": "OS",
        "unit_price_aed": 5400.0,
        "scarcity_tier": "Core_Permanent",
        "launch_week_offset": 0,
        "base_weekly_demand": 6.5,
        "client_share": 0.30,
        "material_constraint_factor": 0.85,
        "lead_time_weeks": 4.0,
    },
    {
        "sku_id": "SKU-SK-001",
        "reference_code": "H003812S",
        "metier": "Silk & Textiles",
        "product_family": "Carré 90 Silk",
        "colour": "Bleu Roy",
        "size": "90x90",
        "unit_price_aed": 2350.0,
        "scarcity_tier": "Core_Permanent",
        "launch_week_offset": 0,
        "base_weekly_demand": 8.2,
        "client_share": 0.22,
        "material_constraint_factor": 0.92,
        "lead_time_weeks": 3.0,
    },
    {
        "sku_id": "SKU-SK-002",
        "reference_code": "H243910S",
        "metier": "Silk & Textiles",
        "product_family": "Seasonal Cashmere Shawl",
        "colour": "Vert Cypress",
        "size": "140x140",
        "unit_price_aed": 5800.0,
        "scarcity_tier": "Seasonal_Temporal",
        "launch_week_offset": 12,
        "base_weekly_demand": 4.4,
        "client_share": 0.28,
        "material_constraint_factor": 0.82,
        "lead_time_weeks": 5.0,
    },
    {
        "sku_id": "SKU-RTW-001",
        "reference_code": "H5E0102DA",
        "metier": "Ready-to-Wear",
        "product_family": "Tailored Outerwear",
        "colour": "Camel",
        "size": "38",
        "unit_price_aed": 16200.0,
        "scarcity_tier": "Seasonal_Temporal",
        "launch_week_offset": 6,
        "base_weekly_demand": 3.1,
        "client_share": 0.42,
        "material_constraint_factor": 0.78,
        "lead_time_weeks": 6.0,
    },
    {
        "sku_id": "SKU-RTW-002",
        "reference_code": "H4E2604DL",
        "metier": "Ready-to-Wear",
        "product_family": "Resort Knitwear",
        "colour": "Blanc Casse",
        "size": "36",
        "unit_price_aed": 7900.0,
        "scarcity_tier": "End_of_Life",
        "launch_week_offset": 0,
        "base_weekly_demand": 1.8,
        "client_share": 0.18,
        "material_constraint_factor": 0.95,
        "lead_time_weeks": 2.0,
    },
    {
        "sku_id": "SKU-WA-001",
        "reference_code": "W049120WW",
        "metier": "Watches",
        "product_family": "Haute Horlogerie Steel",
        "colour": "Silver",
        "size": "34mm",
        "unit_price_aed": 26500.0,
        "scarcity_tier": "Icon_High_Desirability",
        "launch_week_offset": 2,
        "base_weekly_demand": 1.4,
        "client_share": 0.50,
        "material_constraint_factor": 0.70,
        "lead_time_weeks": 7.0,
    },
    {
        "sku_id": "SKU-JW-001",
        "reference_code": "H115402B",
        "metier": "Jewelry",
        "product_family": "Chain Link Silver",
        "colour": "Argent",
        "size": "LG",
        "unit_price_aed": 11800.0,
        "scarcity_tier": "Core_Permanent",
        "launch_week_offset": 0,
        "base_weekly_demand": 4.0,
        "client_share": 0.38,
        "material_constraint_factor": 0.80,
        "lead_time_weeks": 5.0,
    },
    {
        "sku_id": "SKU-HM-001",
        "reference_code": "H311902M",
        "metier": "Home & Equestrian",
        "product_family": "Avalon Throw & Cushion",
        "colour": "Gris Chiné",
        "size": "135x170",
        "unit_price_aed": 8600.0,
        "scarcity_tier": "Core_Permanent",
        "launch_week_offset": 0,
        "base_weekly_demand": 3.5,
        "client_share": 0.45,
        "material_constraint_factor": 0.84,
        "lead_time_weeks": 5.0,
    },
    {
        "sku_id": "SKU-BT-001",
        "reference_code": "V601980",
        "metier": "Beauty & Fragrance",
        "product_family": "Jardin Eau de Toilette",
        "colour": "Amber",
        "size": "100ml",
        "unit_price_aed": 640.0,
        "scarcity_tier": "Core_Permanent",
        "launch_week_offset": 0,
        "base_weekly_demand": 14.0,
        "client_share": 0.15,
        "material_constraint_factor": 0.96,
        "lead_time_weeks": 2.0,
    },
]


def load_yaml_config(config_path: Path) -> Dict:
    """Load a YAML configuration file."""
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_dim_store(stores_config: Dict) -> pd.DataFrame:
    """Build the six-boutique Gulf network dimension table."""
    df_stores = pd.DataFrame(stores_config["stores"])
    return df_stores


def build_dim_sku(
    start_date: pd.Timestamp,
    sku_catalog: Optional[List[Dict]] = None,
) -> pd.DataFrame:
    """Build the luxury SKU dimension table."""
    catalog = sku_catalog if sku_catalog is not None else DEFAULT_SKU_CATALOG
    df_sku = pd.DataFrame(catalog).copy()
    df_sku["launch_date"] = df_sku["launch_week_offset"].apply(
        lambda w: start_date + pd.Timedelta(weeks=int(w))
    )
    return df_sku.drop(columns=["launch_week_offset"])


def build_fact_macro_tourism(
    week_starts: pd.DatetimeIndex,
    rng: np.random.Generator,
    shock_weeks: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Generate weekly GCC macro signals: tourism arrivals index, mall footfall index,
    flight-traffic proxy, seasonal Ramadan/Eid & winter tourist waves, and shock flags.
    """
    n_weeks = len(week_starts)
    week_of_year = week_starts.isocalendar().week.to_numpy(dtype=float)

    # Winter luxury tourism wave (peaks around weeks 47-52 and 1-6)
    winter_wave = 0.18 * np.cos(2 * np.pi * (week_of_year - 51) / 52.0)

    # Ramadan / Eid gifting wave (~spring/early-year shift across years)
    ramadan_wave = np.zeros(n_weeks, dtype=float)
    for idx, dt in enumerate(week_starts):
        # Approximate shifting spring peak per year
        peak_woy = 11 + ((dt.year - week_starts[0].year) * 2) % 12
        dist = abs(week_of_year[idx] - peak_woy)
        ramadan_wave[idx] = 0.24 * np.exp(-0.5 * (dist / 2.5) ** 2)

    # Gradual structural growth trend
    trend = np.linspace(0.95, 1.12, n_weeks)

    tourism_index = np.clip(
        trend + winter_wave + 0.4 * ramadan_wave + rng.normal(0.0, 0.04, n_weeks),
        0.50,
        1.65,
    )
    mall_footfall_index = np.clip(
        0.65 * tourism_index + 0.35 * trend + ramadan_wave + rng.normal(0.0, 0.03, n_weeks),
        0.55,
        1.60,
    )
    flight_traffic_index = np.clip(
        0.85 * tourism_index + 0.15 * trend + rng.normal(0.0, 0.03, n_weeks),
        0.50,
        1.60,
    )

    shock_flag = np.zeros(n_weeks, dtype=int)
    if shock_weeks:
        for wk_idx in shock_weeks:
            if 0 <= wk_idx < n_weeks:
                shock_flag[wk_idx] = 1
                tourism_index[wk_idx] *= 0.60      # -40% tourism shock
                mall_footfall_index[wk_idx] *= 0.70  # -30% mall footfall shock
                flight_traffic_index[wk_idx] *= 0.65 # -35% flight traffic dip

    is_ramadan_eid_peak = (ramadan_wave >= 0.12).astype(int)
    is_winter_peak = (winter_wave >= 0.11).astype(int)
    is_year_end_gifting = (week_of_year >= 48).astype(int)

    return pd.DataFrame(
        {
            "week_start": week_starts,
            "year": week_starts.year,
            "week_of_year": week_of_year.astype(int),
            "tourism_arrivals_index": np.round(tourism_index, 4),
            "mall_footfall_index": np.round(mall_footfall_index, 4),
            "flight_traffic_index": np.round(flight_traffic_index, 4),
            "is_ramadan_eid_peak": is_ramadan_eid_peak,
            "is_winter_peak": is_winter_peak,
            "is_year_end_gifting": is_year_end_gifting,
            "geopolitical_shock_flag": shock_flag,
        }
    )


def generate_gulf_luxury_dataset(
    project_root: Path,
    weeks: int = 156,
    start_date: str = "2022-01-03",
    seed: int = 42,
    shock_weeks: Optional[List[int]] = None,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate complete synthetic tables for Project 1 and optionally save to data/raw and data/processed.
    Defaults to 156 weeks (~36 months) starting 2022-01-03 (ending late 2024).
    """
    rng = np.random.default_rng(seed)
    root = Path(project_root)

    stores_cfg = load_yaml_config(root / "config" / "stores.yaml")
    policy_cfg = load_yaml_config(root / "config" / "scarcity_policy.yaml")
    tier_cfg = policy_cfg["scarcity_tiers"]
    metier_lookup = {m["name"]: m for m in policy_cfg["metiers"]}

    week_starts = pd.date_range(start=start_date, periods=weeks, freq="W-MON")
    if shock_weeks is None and weeks >= 115:
        shock_weeks = [110, 111, 112, 113]

    dim_store = build_dim_store(stores_cfg)
    dim_sku = build_dim_sku(start_date=week_starts[0])
    fact_macro = build_fact_macro_tourism(week_starts=week_starts, rng=rng, shock_weeks=shock_weeks)

    # Cross-join weeks x stores x SKUs
    grid = (
        fact_macro[["week_start"]]
        .assign(_key=1)
        .merge(dim_store[["store_id", "store_tier", "strategic_weight", "tourist_sales_share", "local_vip_share", "stockroom_capacity_units", "ldc_lead_time_weeks", "customs_buffer_weeks", "tourism_elasticity", "footfall_elasticity"]].assign(_key=1), on="_key")
        .merge(dim_sku[["sku_id", "metier", "unit_price_aed", "scarcity_tier", "launch_date", "base_weekly_demand", "client_share", "material_constraint_factor", "lead_time_weeks"]].assign(_key=1), on="_key")
        .drop(columns=["_key"])
        .merge(fact_macro, on="week_start", how="left")
    )

    # Lifecycle active mask
    active_mask = (grid["week_start"] >= grid["launch_date"]).to_numpy()

    # Store scale factor by tier & strategic weight
    tier_scale_map = {
        "Tier_1_Flagship": 1.35,
        "Tier_2_Clientele": 0.95,
        "Tier_3_Boutique": 0.65,
    }
    store_scale = grid["store_tier"].map(tier_scale_map).to_numpy() * grid["strategic_weight"].to_numpy()

    # Tourist vs local demand components
    tourist_factor = np.power(
        np.clip(grid["tourism_arrivals_index"].to_numpy(), 0.2, 2.0),
        grid["tourism_elasticity"].to_numpy(),
    )
    footfall_factor = np.power(
        np.clip(grid["mall_footfall_index"].to_numpy(), 0.2, 2.0),
        grid["footfall_elasticity"].to_numpy(),
    )

    metier_resilience = grid["metier"].map(lambda m: metier_lookup[m]["local_client_resilience"]).to_numpy()
    seasonal_lift = (
        1.0
        + 0.25 * grid["is_ramadan_eid_peak"].to_numpy()
        + 0.15 * grid["is_winter_peak"].to_numpy()
        + 0.12 * grid["is_year_end_gifting"].to_numpy()
    )

    # Shock adjustment: tourist malls drop sharply during geopolitical shock while local VIP holds up
    shock_active = grid["geopolitical_shock_flag"].to_numpy() == 1
    t_share = grid["tourist_sales_share"].to_numpy()
    l_share = grid["local_vip_share"].to_numpy()

    demand_multiplier = np.where(
        shock_active,
        (t_share * tourist_factor * footfall_factor) + (l_share * metier_resilience * 0.96),
        (t_share * tourist_factor * 0.6 + footfall_factor * 0.4) + (l_share * 1.02),
    )

    expected_unconstrained = (
        grid["base_weekly_demand"].to_numpy()
        * store_scale
        * seasonal_lift
        * demand_multiplier
        * active_mask
    )

    unconstrained_demand = rng.poisson(lam=np.clip(expected_unconstrained, 0.0, None))
    client_share_arr = np.clip(grid["client_share"].to_numpy() + 0.15 * l_share, 0.05, 0.95)
    client_specific_demand = rng.binomial(n=unconstrained_demand, p=client_share_arr)

    # Policy parameters per row
    max_cap_arr = np.array(
        [
            tier_cfg[row.scarcity_tier]["max_store_weekly_cap"][row.store_tier]
            for row in grid.itertuples(index=False)
        ],
        dtype=int,
    )
    min_pres_arr = np.array(
        [
            tier_cfg[row.scarcity_tier]["min_presentation_stock"][row.store_tier]
            for row in grid.itertuples(index=False)
        ],
        dtype=int,
    )
    artisan_factor_arr = np.array(
        [metier_lookup[row.metier]["artisan_constraint_factor"] for row in grid.itertuples(index=False)],
        dtype=float,
    )
    mat_factor_arr = grid["material_constraint_factor"].to_numpy()

    # Supply & constraints
    production_capacity_units = np.maximum(
        np.round(
            (grid["base_weekly_demand"].to_numpy() * store_scale * 1.15)
            * artisan_factor_arr
            * active_mask
        ).astype(int),
        0,
    )
    incoming_receipts = rng.binomial(
        n=np.maximum(production_capacity_units, 0),
        p=np.clip(mat_factor_arr, 0.25, 1.0),
    )
    available_supply = np.minimum(
        production_capacity_units,
        incoming_receipts + min_pres_arr,
    )
    constrained_supply = np.minimum(available_supply, max_cap_arr)

    # Censored observed sales vs unmet demand
    observed_sales = np.minimum(unconstrained_demand, constrained_supply)
    stockout_flag = (unconstrained_demand > observed_sales).astype(int)
    censored_unmet_demand = np.maximum(unconstrained_demand - observed_sales, 0)

    total_lead_time_weeks = np.round(
        grid["lead_time_weeks"].to_numpy()
        + grid["ldc_lead_time_weeks"].to_numpy()
        + grid["customs_buffer_weeks"].to_numpy(),
        2,
    )

    fact_weekly_demand = pd.DataFrame(
        {
            "week_start": grid["week_start"],
            "store_id": grid["store_id"],
            "sku_id": grid["sku_id"],
            "metier": grid["metier"],
            "scarcity_tier": grid["scarcity_tier"],
            "unit_price_aed": grid["unit_price_aed"],
            "unconstrained_demand": unconstrained_demand,
            "client_specific_demand": client_specific_demand,
            "observed_sales": observed_sales,
            "censored_unmet_demand": censored_unmet_demand,
            "stockout_flag": stockout_flag,
            "unconstrained_revenue_aed": np.round(unconstrained_demand * grid["unit_price_aed"], 2),
            "observed_revenue_aed": np.round(observed_sales * grid["unit_price_aed"], 2),
        }
    )

    fact_supply_constraints = pd.DataFrame(
        {
            "week_start": grid["week_start"],
            "store_id": grid["store_id"],
            "sku_id": grid["sku_id"],
            "available_supply": available_supply,
            "incoming_receipts": incoming_receipts,
            "production_capacity_units": production_capacity_units,
            "material_constraint_factor": np.round(mat_factor_arr, 3),
            "lead_time_weeks": total_lead_time_weeks,
            "allocation_cap_units": max_cap_arr,
            "min_presentation_stock": min_pres_arr,
            "store_capacity_units": grid["stockroom_capacity_units"].astype(int),
            "constrained_supply": constrained_supply,
        }
    )

    if save_outputs:
        raw_dir = root / "data" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        dim_store.to_parquet(raw_dir / "dim_store.parquet", index=False)
        dim_sku.to_parquet(raw_dir / "dim_sku.parquet", index=False)
        fact_macro.to_parquet(raw_dir / "fact_macro_tourism.parquet", index=False)
        fact_weekly_demand.to_parquet(raw_dir / "fact_weekly_demand.parquet", index=False)
        fact_supply_constraints.to_parquet(raw_dir / "fact_supply_constraints.parquet", index=False)

    return (
        dim_store,
        dim_sku,
        fact_macro,
        fact_weekly_demand,
        fact_supply_constraints,
    )


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    stores_df, skus_df, macro_df, demand_df, supply_df = generate_gulf_luxury_dataset(
        project_root=project_dir,
        weeks=156,
        start_date="2022-01-03",
        seed=42,
        save_outputs=True,
    )
    print(f"Generated {len(demand_df):,} weekly store-SKU demand rows across {stores_df['store_id'].nunique()} stores and {skus_df['sku_id'].nunique()} SKUs.")