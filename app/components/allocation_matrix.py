"""Interactive store/SKU allocation table, planner overrides, and export."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
import streamlit as st

from src.allocator import apply_planner_overrides, format_allocation_statement


def render_allocation_matrix(
    df: pd.DataFrame,
    exports_dir: Path,
    state_key_prefix: str = "alloc",
) -> Tuple[pd.DataFrame, str]:
    """
    Render allocation recommendation summary, editable planner override table,
    and CSV export controls.
    """
    if df.empty:
        st.warning("No rows match the active store, métier, product family, or scarcity tier filters.")
        return df, "No allocation records available."

    statement = format_allocation_statement(df, top_n_stores=3)
    st.info(f"**Recommended Allocation Action:** {statement}")

    base_alloc_col = "allocated_units" if "allocated_units" in df.columns else "constrained_supply"
    work = df.copy()
    if base_alloc_col not in work.columns:
        work[base_alloc_col] = 0

    override_col = "override_allocated_units"
    override_state_key = f"{state_key_prefix}_overrides_map"
    if override_state_key not in st.session_state:
        st.session_state[override_state_key] = {}

    overrides_map = st.session_state[override_state_key]

    key_cols = ["week_start", "store_id", "sku_id"] if "week_start" in work.columns else ["store_id", "sku_id"]
    if "week_start" in work.columns:
        work["week_start"] = pd.to_datetime(work["week_start"])

    def _row_key(r) -> str:
        if "week_start" in key_cols:
            return f"{pd.Timestamp(r.week_start).strftime('%Y-%m-%d')}|{r.store_id}|{r.sku_id}"
        return f"{r.store_id}|{r.sku_id}"

    current_overrides = []
    for r in work.itertuples(index=False):
        rk = _row_key(r)
        if rk in overrides_map:
            rec = {"store_id": r.store_id, "sku_id": r.sku_id, override_col: overrides_map[rk]}
            if "week_start" in key_cols:
                rec["week_start"] = r.week_start
            current_overrides.append(rec)

    ov_df = pd.DataFrame(current_overrides) if current_overrides else pd.DataFrame(columns=key_cols + [override_col])
    updated_df = apply_planner_overrides(work, overrides=ov_df, override_col=override_col)
    updated_df[override_col] = updated_df["final_allocated_units"].astype(int)

    display_cols = [
        c
        for c in [
            "week_start",
            "store_id",
            "store_name",
            "sku_id",
            "product_family",
            "metier",
            "scarcity_tier",
            "selected_forecast_quantile",
            "policy_forecast_demand",
            "client_specific_demand",
            "allocation_cap_units",
            "store_priority_score",
            "allocated_units",
            "ldc_holdback_units",
            override_col,
            "final_allocated_units",
            "final_unmet_demand",
            "over_exposure_flag",
            "allocation_rationale",
        ]
        if c in updated_df.columns
    ]

    st.caption("Edit **override_allocated_units** directly in the table below to apply planner judgment, then click **Apply Overrides**.")

    editor_key = f"{state_key_prefix}_editor"
    edited_table = st.data_editor(
        updated_df[display_cols].head(250),
        key=editor_key,
        use_container_width=True,
        hide_index=True,
        disabled=[c for c in display_cols if c != override_col],
        column_config={
            override_col: st.column_config.NumberColumn(
                "override_allocated_units",
                min_value=0,
                max_value=500,
                step=1,
                help="Manual planner allocation override (units)",
            )
        },
    )

    col_btn1, col_btn2, col_btn3 = st.columns([1.2, 1.2, 2.6])
    with col_btn1:
        if st.button("Apply Overrides", key=f"{state_key_prefix}_apply_btn", type="primary"):
            for r in edited_table.itertuples(index=False):
                if "week_start" in edited_table.columns:
                    rk = f"{pd.Timestamp(r.week_start).strftime('%Y-%m-%d')}|{r.store_id}|{r.sku_id}"
                else:
                    rk = f"{r.store_id}|{r.sku_id}"
                overrides_map[rk] = int(getattr(r, override_col))
            st.session_state[override_state_key] = overrides_map
            st.rerun()

    with col_btn2:
        if st.button("Reset Overrides", key=f"{state_key_prefix}_reset_btn"):
            st.session_state[override_state_key] = {}
            st.rerun()

    with col_btn3:
        csv_bytes = updated_df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Allocation Plan (CSV)",
            data=csv_bytes,
            file_name="hermes_gulf_allocation_plan.csv",
            mime="text/csv",
            key=f"{state_key_prefix}_download_btn",
        )
        exports_dir.mkdir(parents=True, exist_ok=True)
        updated_df[display_cols].to_csv(exports_dir / "latest_streamlit_allocation.csv", index=False)

    return updated_df, statement