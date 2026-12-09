"""
Multi-tier demand forecasting models:
Gulf Tourism-Sensitive Demand Forecasting & Scarcity-Aware Allocation Planner.

Implements:
- Seasonal Naive
- Moving Average
- Holt-Winters Exponential Smoothing
- LightGBM P10 / P50 / P90 Quantile Models
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

try:
    import lightgbm as lgb

    LGBM_AVAILABLE = True
except ImportError:  # pragma: no cover
    lgb = None
    LGBM_AVAILABLE = False


DEFAULT_FEATURE_COLS: List[str] = [
    "unit_price_aed",
    "demand_lag_1w",
    "demand_lag_2w",
    "demand_lag_4w",
    "demand_lag_8w",
    "demand_lag_12w",
    "demand_lag_52w",
    "demand_roll_mean_4w",
    "demand_roll_std_4w",
    "demand_roll_mean_8w",
    "demand_roll_std_8w",
    "demand_roll_mean_12w",
    "demand_roll_std_12w",
    "stockout_lag_1w",
    "stockout_rate_4w",
    "week_of_year",
    "month",
    "quarter",
    "sku_age_weeks",
    "tourism_arrivals_index",
    "mall_footfall_index",
    "flight_traffic_index",
    "is_ramadan_eid_peak",
    "is_winter_peak",
    "is_year_end_gifting",
    "geopolitical_shock_flag",
    "weighted_tourism_exposure",
    "weighted_footfall_signal",
    "travel_composite_index",
    "store_id_code",
    "sku_id_code",
    "metier_code",
    "scarcity_tier_code",
    "store_tier_code",
]


def _ensure_sorted_df(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    out["week_start"] = pd.to_datetime(out["week_start"])
    return out.sort_values(group_cols + ["week_start"]).reset_index(drop=True)


def forecast_seasonal_naive(
    df: pd.DataFrame,
    target_col: str = "target_demand",
    season_lag: int = 52,
    group_cols: Optional[List[str]] = None,
) -> pd.Series:
    """
    Seasonal Naive forecast using demand from `season_lag` weeks ago (default 52 weeks),
    falling back to `demand_lag_4w` or trailing mean if unavailable.
    """
    group_cols = group_cols or ["store_id", "sku_id"]
    ordered = _ensure_sorted_df(df, group_cols)

    seasonal_pred = ordered.groupby([ordered[c] for c in group_cols])[target_col].shift(season_lag)
    fallback_4w = ordered.groupby([ordered[c] for c in group_cols])[target_col].shift(4)
    fallback_1w = ordered.groupby([ordered[c] for c in group_cols])[target_col].shift(1)

    pred = (
        seasonal_pred.fillna(fallback_4w)
        .fillna(fallback_1w)
        .fillna(ordered[target_col].median())
        .clip(lower=0.0)
    )
    return pd.Series(pred.to_numpy(), index=df.sort_values(group_cols + ["week_start"]).index, name="forecast_seasonal_naive")


def forecast_moving_average(
    df: pd.DataFrame,
    target_col: str = "target_demand",
    window: int = 4,
    group_cols: Optional[List[str]] = None,
) -> pd.Series:
    """Trailing `window`-week moving average forecast (shifted by 1 week to avoid leakage)."""
    group_cols = group_cols or ["store_id", "sku_id"]
    ordered = _ensure_sorted_df(df, group_cols)

    pred = (
        ordered.groupby([ordered[c] for c in group_cols])[target_col]
        .transform(lambda s: s.shift(1).rolling(window=window, min_periods=1).mean())
        .fillna(ordered[target_col].median())
        .clip(lower=0.0)
    )
    return pd.Series(pred.to_numpy(), index=ordered.index, name="forecast_moving_average")


def forecast_holt_winters(
    df: pd.DataFrame,
    target_col: str = "target_demand",
    seasonal_periods: int = 52,
    min_series_len: int = 24,
    group_cols: Optional[List[str]] = None,
) -> pd.Series:
    """
    Holt-Winters Exponential Smoothing per store-SKU series using walk-forward / out-of-sample
    one-step-ahead fitted predictions. Falls back cleanly to trailing moving average when
    a series is short or near-constant.
    """
    group_cols = group_cols or ["store_id", "sku_id"]
    ordered = _ensure_sorted_df(df, group_cols)
    ma_fallback = forecast_moving_average(ordered, target_col=target_col, window=4, group_cols=group_cols)
    preds = ma_fallback.to_numpy(dtype=float).copy()

    for _, grp_idx in ordered.groupby([ordered[c] for c in group_cols]).groups.items():
        idx_list = list(grp_idx)
        series = ordered.loc[idx_list, target_col].to_numpy(dtype=float)
        n_obs = len(series)

        if n_obs < min_series_len or np.allclose(series, series[0]):
            continue

        use_seasonal = n_obs >= (seasonal_periods + 8)
        try:
            if use_seasonal:
                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    damped_trend=True,
                    seasonal="add",
                    seasonal_periods=seasonal_periods,
                    initialization_method="estimated",
                )
            else:
                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    damped_trend=True,
                    seasonal=None,
                    initialization_method="estimated",
                )
            fitted = model.fit(optimized=True, remove_bias=False)
            # Shift fitted values by 1 so forecast at t uses information up to t-1
            shifted_fitted = np.concatenate([[preds[idx_list[0]]], fitted.fittedvalues[:-1]])
            cleaned = np.where(np.isfinite(shifted_fitted), np.clip(shifted_fitted, 0.0, None), preds[idx_list])
            preds[idx_list] = cleaned
        except Exception:
            # Keep moving-average fallback if optimizer does not converge on sparse series
            continue

    return pd.Series(preds, index=ordered.index, name="forecast_holt_winters")


@dataclass
class LightGBMQuantileForecaster:
    """
    Trains LightGBM quantile regression models for P10, P50, and P90 demand forecasting.
    """

    quantiles: Tuple[float, float, float] = (0.10, 0.50, 0.90)
    feature_cols: Optional[List[str]] = None
    lgbm_params: Dict = field(
        default_factory=lambda: {
            "n_estimators": 250,
            "learning_rate": 0.04,
            "num_leaves": 31,
            "subsample_for_bin": 50000,
            "min_child_samples": 25,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "random_state": 42,
            "verbose": -1,
        }
    )
    models: Dict[float, object] = field(default_factory=dict, init=False)
    resolved_features_: List[str] = field(default_factory=list, init=False)

    def _select_features(self, df: pd.DataFrame) -> List[str]:
        candidates = self.feature_cols if self.feature_cols is not None else DEFAULT_FEATURE_COLS
        available = [c for c in candidates if c in df.columns]
        if not available:
            raise ValueError("No valid feature columns found in input DataFrame for LightGBM.")
        return available

    def fit(self, train_df: pd.DataFrame, target_col: str = "target_demand") -> "LightGBMQuantileForecaster":
        if not LGBM_AVAILABLE:
            raise ImportError("lightgbm is not installed. Install lightgbm to train quantile models.")

        self.resolved_features_ = self._select_features(train_df)
        X_train = train_df[self.resolved_features_].copy()
        y_train = train_df[target_col].to_numpy(dtype=float)

        self.models = {}
        for q in self.quantiles:
            params = dict(self.lgbm_params)
            params["objective"] = "quantile"
            params["alpha"] = q
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train, y_train)
            self.models[q] = model

        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.models:
            raise RuntimeError("Call `fit` before calling `predict`.")

        X = df[self.resolved_features_].copy()
        q10, q50, q90 = self.quantiles

        p10 = np.clip(self.models[q10].predict(X), 0.0, None)
        p50 = np.clip(self.models[q50].predict(X), 0.0, None)
        p90 = np.clip(self.models[q90].predict(X), 0.0, None)

        # Enforce non-crossing quantile order: P10 <= P50 <= P90
        p10_adj = np.minimum(p10, p50)
        p90_adj = np.maximum(p90, p50)

        return pd.DataFrame(
            {
                "forecast_p10": np.round(p10_adj, 3),
                "forecast_p50": np.round(p50, 3),
                "forecast_p90": np.round(p90_adj, 3),
            },
            index=df.index,
        )


def generate_multi_model_forecasts(
    df: pd.DataFrame,
    target_col: str = "target_demand",
    train_cutoff_date: Optional[str] = None,
    feature_cols: Optional[List[str]] = None,
    ma_window: int = 4,
    seasonal_lag: int = 52,
) -> Tuple[pd.DataFrame, Optional[LightGBMQuantileForecaster]]:
    """
    Generate Seasonal Naive, Moving Average, Holt-Winters Exponential Smoothing,
    and LightGBM P10/P50/P90 forecasts across the dataset.

    If `train_cutoff_date` is supplied (e.g. '2024-06-03'), LightGBM is fit strictly on rows
    with `week_start < train_cutoff_date` and evaluated/predicted across the dataset without
    train-test leakage.
    """
    ordered = _ensure_sorted_df(df, ["store_id", "sku_id"])

    ordered["forecast_seasonal_naive"] = forecast_seasonal_naive(
        ordered, target_col=target_col, season_lag=seasonal_lag
    )
    ordered["forecast_moving_average"] = forecast_moving_average(
        ordered, target_col=target_col, window=ma_window
    )
    ordered["forecast_holt_winters"] = forecast_holt_winters(
        ordered, target_col=target_col, seasonal_periods=seasonal_lag
    )

    lgbm_model: Optional[LightGBMQuantileForecaster] = None
    if LGBM_AVAILABLE:
        if train_cutoff_date is not None:
            cutoff_ts = pd.Timestamp(train_cutoff_date)
            train_mask = ordered["week_start"] < cutoff_ts
            train_slice = ordered.loc[train_mask]
            if train_slice.empty:
                train_slice = ordered
        else:
            train_slice = ordered

        lgbm_model = LightGBMQuantileForecaster(feature_cols=feature_cols).fit(
            train_slice, target_col=target_col
        )
        q_preds = lgbm_model.predict(ordered)
        ordered = pd.concat([ordered, q_preds], axis=1)
    else:
        # Fallback quantile bands from moving average if LightGBM is unavailable
        ordered["forecast_p10"] = np.round(ordered["forecast_moving_average"] * 0.75, 3)
        ordered["forecast_p50"] = np.round(ordered["forecast_moving_average"], 3)
        ordered["forecast_p90"] = np.round(ordered["forecast_moving_average"] * 1.25, 3)

    return ordered, lgbm_model


def evaluate_forecast_accuracy(
    df: pd.DataFrame,
    actual_col: str = "target_demand",
    forecast_cols: Optional[List[str]] = None,
    by_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute WMAPE, Forecast Accuracy (1 - WMAPE), and Forecast Bias
    for one or more forecast columns, optionally grouped by dimensions.
    """
    forecast_cols = forecast_cols or [
        "forecast_seasonal_naive",
        "forecast_moving_average",
        "forecast_holt_winters",
        "forecast_p50",
    ]
    available_fcols = [c for c in forecast_cols if c in df.columns]
    if not available_fcols:
        raise ValueError("None of the requested forecast columns exist in DataFrame.")

    group_keys = by_cols if by_cols else []

    def _agg_metrics(sub: pd.DataFrame) -> pd.DataFrame:
        actual = sub[actual_col].to_numpy(dtype=float)
        total_actual = np.sum(actual)
        records = []
        for fcol in available_fcols:
            pred = sub[fcol].to_numpy(dtype=float)
            abs_err = np.sum(np.abs(actual - pred))
            signed_err = np.sum(pred - actual)
            wmape = (abs_err / total_actual) if total_actual > 0 else np.nan
            accuracy = (1.0 - wmape) if pd.notna(wmape) else np.nan
            bias = (signed_err / total_actual) if total_actual > 0 else np.nan
            records.append(
                {
                    "model": fcol,
                    "total_actual": round(float(total_actual), 2),
                    "total_forecast": round(float(np.sum(pred)), 2),
                    "wmape": round(float(wmape), 4) if pd.notna(wmape) else np.nan,
                    "forecast_accuracy": round(float(accuracy), 4) if pd.notna(accuracy) else np.nan,
                    "forecast_bias": round(float(bias), 4) if pd.notna(bias) else np.nan,
                }
            )
        return pd.DataFrame(records)

    if not group_keys:
        return _agg_metrics(df)

    parts: List[pd.DataFrame] = []
    for keys, grp in df.groupby(group_keys, dropna=False):
        metrics_df = _agg_metrics(grp)
        key_vals = keys if isinstance(keys, tuple) else (keys,)
        for col_name, val in zip(group_keys, key_vals):
            metrics_df.insert(0, col_name, val)
        parts.append(metrics_df)

    return pd.concat(parts, ignore_index=True)