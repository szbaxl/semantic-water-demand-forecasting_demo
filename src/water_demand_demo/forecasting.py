from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .data import load_config, split_hourly_series


@dataclass
class ForecastOutputs:
    supervised_dataset_path: Path
    prediction_path: Path
    overall_metric_path: Path
    metric_by_profile_path: Path
    train_sample_count: int
    val_sample_count: int
    test_sample_count: int


def _transform_target(values: pd.Series, use_log_target: bool) -> np.ndarray:
    array = values.to_numpy(dtype="float64")
    if not use_log_target:
        return array
    return np.log1p(np.clip(array, a_min=0.0, a_max=None))


def _inverse_transform_target(values: np.ndarray, use_log_target: bool) -> np.ndarray:
    if not use_log_target:
        return values
    return np.expm1(values)


def _resolve_project_path(config: dict, path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(config["_meta"]["project_root"]) / candidate


def _mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _wape(y_true: pd.Series, y_pred: pd.Series) -> float:
    denominator = float(np.abs(y_true).sum())
    if denominator == 0.0:
        return 0.0
    return float(np.abs(y_true - y_pred).sum() / denominator)


def build_forecast_supervised_dataset(
    hourly_frame: pd.DataFrame,
    semantic_features: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    forecast_cfg = config["forecasting"]
    lag_hours = [int(value) for value in forecast_cfg["lag_hours"]]
    if bool(forecast_cfg.get("add_extended_lags", False)):
        lag_hours.extend(int(value) for value in forecast_cfg.get("extended_lag_hours", []))
        lag_hours = sorted(set(lag_hours))
    if bool(forecast_cfg.get("add_weekly_lags", False)):
        lag_hours.extend(int(value) for value in forecast_cfg.get("weekly_lag_hours", []))
        lag_hours = sorted(set(lag_hours))
    rolling_windows = [int(value) for value in forecast_cfg["rolling_windows"]]

    split_frame = split_hourly_series(hourly_frame, config).copy()
    split_frame = split_frame.sort_values(["smart_meter_id", "tst"]).reset_index(drop=True)
    split_frame["hour_of_day"] = split_frame["tst"].dt.hour
    split_frame["day_of_week"] = split_frame["tst"].dt.dayofweek
    split_frame["is_weekend"] = (split_frame["day_of_week"] >= 5).astype("int64")
    split_frame["date"] = split_frame["tst"].dt.date
    split_frame["hour_sin"] = np.sin(2 * np.pi * split_frame["hour_of_day"] / 24.0)
    split_frame["hour_cos"] = np.cos(2 * np.pi * split_frame["hour_of_day"] / 24.0)
    split_frame["day_of_week_sin"] = np.sin(2 * np.pi * split_frame["day_of_week"] / 7.0)
    split_frame["day_of_week_cos"] = np.cos(2 * np.pi * split_frame["day_of_week"] / 7.0)
    week_hour = split_frame["day_of_week"] * 24 + split_frame["hour_of_day"]
    split_frame["week_hour_sin"] = np.sin(2 * np.pi * week_hour / 168.0)
    split_frame["week_hour_cos"] = np.cos(2 * np.pi * week_hour / 168.0)

    grouped = split_frame.groupby("smart_meter_id", group_keys=False)
    for lag in lag_hours:
        split_frame[f"lag_{lag}h"] = grouped["hourly_demand"].shift(lag)
        split_frame[f"lag_{lag}h_tst"] = grouped["tst"].shift(lag)

    for window in rolling_windows:
        shifted = grouped["hourly_demand"].shift(1)
        split_frame[f"rolling_mean_{window}h"] = shifted.rolling(window, min_periods=window).mean().reset_index(level=0, drop=True)
        split_frame[f"rolling_std_{window}h"] = shifted.rolling(window, min_periods=window).std().reset_index(level=0, drop=True).fillna(0.0)

    if bool(forecast_cfg.get("add_daily_progress_features", False)):
        split_frame["daily_cumulative_demand"] = (
            split_frame.groupby(["smart_meter_id", "date"])["hourly_demand"].cumsum() - split_frame["hourly_demand"]
        )
        split_frame["daily_mean_so_far"] = (
            split_frame.groupby(["smart_meter_id", "date"])["hourly_demand"]
            .expanding()
            .mean()
            .reset_index(level=[0, 1], drop=True)
            .shift(1)
            .fillna(0.0)
        )

    if bool(forecast_cfg.get("add_same_hour_statistics", False)):
        for window_days in [int(value) for value in forecast_cfg.get("same_hour_windows_days", [])]:
            same_hour_lags = [
                grouped["hourly_demand"].shift(24 * day).rename(f"same_hour_lag_{day}d")
                for day in range(1, window_days + 1)
            ]
            same_hour_frame = pd.concat(same_hour_lags, axis=1)
            split_frame[f"same_hour_mean_{window_days}d"] = same_hour_frame.mean(axis=1)
            split_frame[f"same_hour_std_{window_days}d"] = same_hour_frame.std(axis=1).fillna(0.0)

    if bool(forecast_cfg.get("add_same_weekday_statistics", False)):
        for window_weeks in [int(value) for value in forecast_cfg.get("same_weekday_windows_weeks", [])]:
            same_weekday_lags = [
                grouped["hourly_demand"].shift(168 * week).rename(f"same_weekday_lag_{week}w")
                for week in range(1, window_weeks + 1)
            ]
            same_weekday_frame = pd.concat(same_weekday_lags, axis=1)
            split_frame[f"same_weekday_mean_{window_weeks}w"] = same_weekday_frame.mean(axis=1)
            split_frame[f"same_weekday_std_{window_weeks}w"] = same_weekday_frame.std(axis=1).fillna(0.0)

    if bool(forecast_cfg.get("add_trend_features", False)):
        if {"lag_1h", "lag_2h"}.issubset(split_frame.columns):
            split_frame["trend_diff_1h"] = split_frame["lag_1h"] - split_frame["lag_2h"]
        if {"lag_24h", "lag_48h"}.issubset(split_frame.columns):
            split_frame["trend_diff_24h"] = split_frame["lag_24h"] - split_frame["lag_48h"]
        if {"rolling_mean_6h", "rolling_mean_24h"}.issubset(split_frame.columns):
            split_frame["trend_mean_6h_vs_24h"] = split_frame["rolling_mean_6h"] - split_frame["rolling_mean_24h"]
        if {"rolling_std_6h", "rolling_std_24h"}.issubset(split_frame.columns):
            split_frame["trend_std_6h_vs_24h"] = split_frame["rolling_std_6h"] - split_frame["rolling_std_24h"]

    required_history_hours = list(lag_hours)
    if bool(forecast_cfg.get("add_same_hour_statistics", False)):
        required_history_hours.extend(24 * int(value) for value in forecast_cfg.get("same_hour_windows_days", []))
    if bool(forecast_cfg.get("add_same_weekday_statistics", False)):
        required_history_hours.extend(168 * int(value) for value in forecast_cfg.get("same_weekday_windows_weeks", []))
    max_lag = max(required_history_hours)
    shifted_outlier = grouped["is_outlier"].shift(1).eq(True).astype("int64")
    shifted_gap = grouped["is_imputed_short_gap"].shift(1).eq(True).astype("int64")
    split_frame["history_has_outlier"] = (
        shifted_outlier.rolling(max_lag, min_periods=max_lag).max().reset_index(level=0, drop=True).fillna(0).astype(bool)
    )
    split_frame["history_has_imputation"] = (
        shifted_gap.rolling(max_lag, min_periods=max_lag).max().reset_index(level=0, drop=True).fillna(0).astype(bool)
    )
    required_tst = grouped["tst"].shift(max_lag)
    continuity = (split_frame["tst"] - required_tst).dt.total_seconds().div(3600)
    supervised = split_frame.loc[continuity == max_lag].copy()
    supervised = supervised.loc[~supervised["is_outlier"]].copy()
    supervised = supervised.loc[~supervised["history_has_outlier"]].copy()

    drop_columns = [f"lag_{lag}h_tst" for lag in lag_hours] + ["date"]
    supervised = supervised.drop(columns=drop_columns)
    supervised = supervised.rename(columns={"hourly_demand": "target_demand", "tst": "target_tst"})

    supervised = supervised.merge(semantic_features, on="smart_meter_id", how="left")
    if bool(forecast_cfg.get("add_profile_interactions", False)):
        if "mean_hourly_demand" in supervised.columns:
            supervised["lag24_x_profile_mean"] = supervised["lag_24h"] * supervised["mean_hourly_demand"].fillna(0.0)
            supervised["lag6_x_profile_mean"] = supervised["lag_6h"] * supervised["mean_hourly_demand"].fillna(0.0)
        if "evening_share" in supervised.columns:
            supervised["hour_x_evening_share"] = supervised["hour_of_day"] * supervised["evening_share"].fillna(0.0)
        if "morning_share" in supervised.columns:
            supervised["hour_x_morning_share"] = supervised["hour_of_day"] * supervised["morning_share"].fillna(0.0)
        if "weekend_weekday_ratio" in supervised.columns:
            supervised["weekend_x_profile_ratio"] = supervised["is_weekend"] * supervised["weekend_weekday_ratio"].fillna(0.0)
    supervised = supervised.sort_values(["smart_meter_id", "target_tst"]).reset_index(drop=True)
    return supervised


def _prepare_feature_matrices(
    supervised: pd.DataFrame,
    use_semantic_features: bool,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, list[str]]:
    base_features = [
        column
        for column in supervised.columns
        if column.startswith("lag_")
        or column.startswith("rolling_mean_")
        or column.startswith("rolling_std_")
        or column.startswith("same_hour_")
        or column.startswith("same_weekday_")
        or column.startswith("trend_")
        or column.startswith("daily_")
        or column
        in {
            "hour_of_day",
            "day_of_week",
            "is_weekend",
            "hour_sin",
            "hour_cos",
            "day_of_week_sin",
            "day_of_week_cos",
            "week_hour_sin",
            "week_hour_cos",
        }
    ]
    semantic_columns = [
        "profile_id",
        "profile_name",
        "mean_hourly_demand",
        "std_hourly_demand",
        "zero_demand_ratio",
        "max_hourly_demand",
        "weekend_weekday_ratio",
        "morning_share",
        "evening_share",
        "peak_hour",
        "household_size",
        "household_garden",
        "household_pool",
        "irrigation_system",
        "residency_type",
        "number_bathrooms",
        "building_size",
    ]
    feature_columns = list(base_features)
    if use_semantic_features:
        feature_columns.extend([column for column in semantic_columns if column in supervised.columns])

    feature_frame = supervised[feature_columns].copy()
    categorical_columns = feature_frame.select_dtypes(include=["object"]).columns.tolist()
    numeric_columns = [column for column in feature_frame.columns if column not in categorical_columns]

    train_mask = supervised["split"] == "train"
    val_mask = supervised["split"] == "val"
    test_mask = supervised["split"] == "test"

    train_features = feature_frame.loc[train_mask].copy()
    val_features = feature_frame.loc[val_mask].copy()
    test_features = feature_frame.loc[test_mask].copy()

    for column in numeric_columns:
        median = train_features[column].median()
        if pd.isna(median):
            median = 0.0
        train_features[column] = train_features[column].fillna(median)
        val_features[column] = val_features[column].fillna(median)
        test_features[column] = test_features[column].fillna(median)

    for column in categorical_columns:
        train_features[column] = train_features[column].fillna("missing").astype(str)
        val_features[column] = val_features[column].fillna("missing").astype(str)
        test_features[column] = test_features[column].fillna("missing").astype(str)

    combined = pd.concat(
        {
            "train": train_features,
            "val": val_features,
            "test": test_features,
        },
        names=["subset"],
    )
    encoded = pd.get_dummies(combined, columns=categorical_columns, dummy_na=False)
    train_encoded = encoded.xs("train")
    val_encoded = encoded.xs("val")
    test_encoded = encoded.xs("test")

    y_train = supervised.loc[train_mask, "target_demand"]
    y_val = supervised.loc[val_mask, "target_demand"]
    y_test = supervised.loc[test_mask, "target_demand"]
    return train_encoded, y_train, val_encoded, y_val, test_encoded, y_test, feature_columns


def _subsample_frame(
    features: pd.DataFrame,
    target: pd.Series,
    limit: int | None,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series]:
    if limit is None or len(features) <= limit:
        return features, target
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(features), size=limit, replace=False)
    sampled_x = features.iloc[indices].reset_index(drop=True)
    sampled_y = target.iloc[indices].reset_index(drop=True)
    return sampled_x, sampled_y


def _fit_hist_gradient_model(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    config: dict,
) -> HistGradientBoostingRegressor:
    forecast_cfg = config["forecasting"]
    candidate_depths = [int(value) for value in forecast_cfg["candidate_max_depths"]]
    candidate_rates = [float(value) for value in forecast_cfg["candidate_learning_rates"]]
    max_iter = int(forecast_cfg["max_iter"])
    random_state = int(config["project"]["random_seed"])
    use_log_target = bool(forecast_cfg.get("use_log_target", False))
    transformed_train_y = pd.Series(_transform_target(train_y, use_log_target), index=train_y.index)
    transformed_val_y = pd.Series(_transform_target(val_y, use_log_target), index=val_y.index)

    best = None
    for depth in candidate_depths:
        for rate in candidate_rates:
            model = HistGradientBoostingRegressor(
                max_depth=depth,
                learning_rate=rate,
                max_iter=max_iter,
                random_state=random_state,
            )
            model.fit(train_x, transformed_train_y)
            raw_prediction = model.predict(val_x)
            prediction = pd.Series(_inverse_transform_target(raw_prediction, use_log_target), index=val_y.index)
            score = _mae(val_y, prediction)
            candidate = (score, depth, rate)
            if best is None or candidate < best[0]:
                best = (candidate, depth, rate)

    _, depth, rate = best
    final_train_x = pd.concat([train_x, val_x], axis=0)
    final_train_y = pd.concat([transformed_train_y, transformed_val_y], axis=0)
    final_model = HistGradientBoostingRegressor(
        max_depth=depth,
        learning_rate=rate,
        max_iter=max_iter,
        random_state=random_state,
    )
    final_model.fit(final_train_x, final_train_y)
    return final_model


def _fit_xgboost_model(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    config: dict,
    random_offset: int = 0,
) -> XGBRegressor:
    forecast_cfg = config["forecasting"]
    random_state = int(config["project"]["random_seed"]) + random_offset
    train_limit = int(forecast_cfg["xgboost_train_limit"])
    val_limit = int(forecast_cfg["xgboost_val_limit"])
    train_sample_x, train_sample_y = _subsample_frame(train_x, train_y, train_limit, random_state)
    val_sample_x, val_sample_y = _subsample_frame(val_x, val_y, val_limit, random_state + 1)

    candidate_depths = [int(value) for value in forecast_cfg["xgboost_candidate_depths"]]
    candidate_rates = [float(value) for value in forecast_cfg["xgboost_candidate_learning_rates"]]
    n_estimators = int(forecast_cfg["xgboost_n_estimators"])
    subsample = float(forecast_cfg["xgboost_subsample"])
    colsample_bytree = float(forecast_cfg["xgboost_colsample_bytree"])
    use_log_target = bool(forecast_cfg.get("use_log_target", False))
    transformed_train_y = pd.Series(_transform_target(train_sample_y, use_log_target), index=train_sample_y.index)
    transformed_val_y = pd.Series(_transform_target(val_sample_y, use_log_target), index=val_sample_y.index)

    best = None
    for depth in candidate_depths:
        for rate in candidate_rates:
            model = XGBRegressor(
                n_estimators=n_estimators,
                max_depth=depth,
                learning_rate=rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                objective="reg:squarederror",
                tree_method="hist",
                random_state=random_state,
                n_jobs=4,
            )
            model.fit(train_sample_x, transformed_train_y, verbose=False)
            raw_prediction = model.predict(val_sample_x)
            prediction = pd.Series(_inverse_transform_target(raw_prediction, use_log_target), index=val_sample_y.index)
            score = _mae(val_sample_y, prediction)
            candidate = (score, depth, rate)
            if best is None or candidate < best[0]:
                best = (candidate, depth, rate)

    _, depth, rate = best
    final_train_x = pd.concat([train_sample_x, val_sample_x], axis=0).reset_index(drop=True)
    final_train_y = pd.concat([train_sample_y, val_sample_y], axis=0).reset_index(drop=True)
    final_model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=depth,
        learning_rate=rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=random_state,
        n_jobs=4,
    )
    final_model.fit(
        final_train_x,
        _transform_target(final_train_y, use_log_target),
        verbose=False,
    )
    return final_model


def _fit_mlp_model(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    config: dict,
    random_offset: int = 0,
) -> tuple[MLPRegressor, StandardScaler]:
    forecast_cfg = config["forecasting"]
    hidden_layer_candidates = [tuple(values) for values in forecast_cfg["neural_network_hidden_layers"]]
    alpha_candidates = [float(value) for value in forecast_cfg["neural_network_alphas"]]
    max_iter = int(forecast_cfg["neural_network_max_iter"])
    random_state = int(config["project"]["random_seed"]) + random_offset
    use_log_target = bool(forecast_cfg.get("use_log_target", False))

    train_limit = int(forecast_cfg["neural_network_train_limit"])
    val_limit = int(forecast_cfg["neural_network_val_limit"])
    train_sample_x, train_sample_y = _subsample_frame(train_x, train_y, train_limit, random_state)
    val_sample_x, val_sample_y = _subsample_frame(val_x, val_y, val_limit, random_state + 1)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_sample_x)
    val_scaled = scaler.transform(val_sample_x)
    transformed_train_y = pd.Series(_transform_target(train_sample_y, use_log_target), index=train_sample_y.index)

    best = None
    for hidden_layers in hidden_layer_candidates:
        for alpha in alpha_candidates:
            model = MLPRegressor(
                hidden_layer_sizes=hidden_layers,
                alpha=alpha,
                max_iter=max_iter,
                random_state=random_state,
                early_stopping=False,
            )
            model.fit(train_scaled, transformed_train_y)
            raw_prediction = model.predict(val_scaled)
            prediction = pd.Series(_inverse_transform_target(raw_prediction, use_log_target), index=val_sample_y.index)
            score = _mae(val_sample_y, prediction)
            candidate = (score, hidden_layers, alpha)
            if best is None or candidate < best[0]:
                best = (candidate, hidden_layers, alpha)

    _, hidden_layers, alpha = best
    final_train_x = pd.concat([train_sample_x, val_sample_x], axis=0).reset_index(drop=True)
    final_train_y = pd.concat([train_sample_y, val_sample_y], axis=0).reset_index(drop=True)
    final_scaler = StandardScaler()
    final_train_scaled = final_scaler.fit_transform(final_train_x)
    final_model = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
        early_stopping=False,
    )
    final_model.fit(final_train_scaled, _transform_target(final_train_y, use_log_target))
    return final_model, final_scaler


def _fit_gaussian_process_model(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    config: dict,
    random_offset: int = 0,
) -> tuple[GaussianProcessRegressor, StandardScaler]:
    forecast_cfg = config["forecasting"]
    random_state = int(config["project"]["random_seed"]) + random_offset
    use_log_target = bool(forecast_cfg.get("use_log_target", False))

    train_limit = int(forecast_cfg["gaussian_process_train_limit"])
    val_limit = int(forecast_cfg["gaussian_process_val_limit"])
    train_sample_x, train_sample_y = _subsample_frame(train_x, train_y, train_limit, random_state)
    val_sample_x, val_sample_y = _subsample_frame(val_x, val_y, val_limit, random_state + 1)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_sample_x)
    val_scaled = scaler.transform(val_sample_x)
    transformed_train_y = pd.Series(_transform_target(train_sample_y, use_log_target), index=train_sample_y.index)

    length_scales = [float(value) for value in forecast_cfg["gaussian_process_length_scales"]]
    noise_levels = [float(value) for value in forecast_cfg["gaussian_process_noise_levels"]]

    best = None
    for length_scale in length_scales:
        for noise_level in noise_levels:
            kernel = (
                ConstantKernel(1.0, constant_value_bounds="fixed")
                * Matern(length_scale=length_scale, nu=1.5)
                + WhiteKernel(noise_level=noise_level, noise_level_bounds="fixed")
            )
            model = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                random_state=random_state,
            )
            model.fit(train_scaled, transformed_train_y)
            raw_prediction = model.predict(val_scaled)
            prediction = pd.Series(_inverse_transform_target(raw_prediction, use_log_target), index=val_sample_y.index)
            score = _mae(val_sample_y, prediction)
            candidate = (score, length_scale, noise_level)
            if best is None or candidate < best[0]:
                best = (candidate, length_scale, noise_level)

    _, length_scale, noise_level = best
    final_train_x = pd.concat([train_sample_x, val_sample_x], axis=0).reset_index(drop=True)
    final_train_y = pd.concat([train_sample_y, val_sample_y], axis=0).reset_index(drop=True)
    final_scaler = StandardScaler()
    final_train_scaled = final_scaler.fit_transform(final_train_x)
    final_kernel = (
        ConstantKernel(1.0, constant_value_bounds="fixed")
        * Matern(length_scale=length_scale, nu=1.5)
        + WhiteKernel(noise_level=noise_level, noise_level_bounds="fixed")
    )
    final_model = GaussianProcessRegressor(
        kernel=final_kernel,
        normalize_y=True,
        random_state=random_state,
    )
    final_model.fit(final_train_scaled, _transform_target(final_train_y, use_log_target))
    return final_model, final_scaler


def _build_metric_rows(prediction_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_rows = []
    for model_name, frame in prediction_frame.groupby("model_name"):
        overall_rows.append(
            {
                "model_name": model_name,
                "sample_count": int(len(frame)),
                "mae": _mae(frame["target_demand"], frame["prediction"]),
                "rmse": _rmse(frame["target_demand"], frame["prediction"]),
                "wape": _wape(frame["target_demand"], frame["prediction"]),
            }
        )
    overall = pd.DataFrame(overall_rows).sort_values("model_name").reset_index(drop=True)
    baseline_partner = {
        "profile_driven_ml": "baseline_ml",
        "profile_driven_xgb": "baseline_xgb",
        "profile_driven_mlp": "baseline_mlp",
        "profile_driven_gp": "baseline_gp",
    }
    mae_lookup = dict(zip(overall["model_name"], overall["mae"]))
    overall["baseline_partner"] = overall["model_name"].map(baseline_partner)
    overall["relative_mae_improvement_vs_pair_baseline"] = overall.apply(
        lambda row: (
            (mae_lookup[row["baseline_partner"]] - row["mae"]) / mae_lookup[row["baseline_partner"]]
            if pd.notna(row["baseline_partner"])
            else np.nan
        ),
        axis=1,
    )

    by_profile_rows = []
    for (model_name, profile_id), frame in prediction_frame.groupby(["model_name", "profile_id"]):
        by_profile_rows.append(
            {
                "model_name": model_name,
                "profile_id": profile_id,
                "sample_count": int(len(frame)),
                "mae": _mae(frame["target_demand"], frame["prediction"]),
                "rmse": _rmse(frame["target_demand"], frame["prediction"]),
                "wape": _wape(frame["target_demand"], frame["prediction"]),
            }
        )
    by_profile = pd.DataFrame(by_profile_rows).sort_values(["profile_id", "model_name"]).reset_index(drop=True)
    return overall, by_profile


def prepare_milestone4_forecasting_from_config(config: dict) -> ForecastOutputs:
    reports_cfg = config["reports"]
    quality_path = _resolve_project_path(config, reports_cfg["quality_report_path"])
    hourly_path = _resolve_project_path(config, reports_cfg["hourly_demand_path"])
    semantic_path = _resolve_project_path(config, config["ontology"]["semantic_feature_path"])

    quality_report = pd.read_csv(quality_path)
    selected_ids = quality_report.loc[quality_report["selected_for_modelling"], "smart_meter_id"]
    hourly_frame = pd.read_parquet(hourly_path)
    hourly_frame["tst"] = pd.to_datetime(hourly_frame["tst"])
    hourly_frame = hourly_frame.loc[hourly_frame["smart_meter_id"].isin(selected_ids)].copy()
    semantic_features = pd.read_csv(semantic_path)

    supervised = build_forecast_supervised_dataset(hourly_frame, semantic_features, config)
    dataset_path = _resolve_project_path(config, reports_cfg["forecast_dataset_path"])
    supervised.to_csv(dataset_path, index=False)

    train_x, train_y, val_x, val_y, test_x, test_y, _ = _prepare_feature_matrices(supervised, use_semantic_features=False)
    proposed_train_x, proposed_train_y, proposed_val_x, proposed_val_y, proposed_test_x, proposed_test_y, _ = _prepare_feature_matrices(
        supervised, use_semantic_features=True
    )

    baseline_model = _fit_hist_gradient_model(train_x, train_y, val_x, val_y, config)
    proposed_model = _fit_hist_gradient_model(proposed_train_x, proposed_train_y, proposed_val_x, proposed_val_y, config)

    test_frame = supervised.loc[supervised["split"] == "test", ["smart_meter_id", "target_tst", "target_demand", "profile_id", "profile_name"]].copy()
    prediction_frames = []

    naive_frame = test_frame.copy()
    naive_frame["model_name"] = "seasonal_naive"
    naive_frame["prediction"] = supervised.loc[supervised["split"] == "test", "lag_24h"].to_numpy()
    naive_frame["prediction"] = naive_frame["prediction"].clip(lower=0.0)
    prediction_frames.append(naive_frame)

    baseline_frame = test_frame.copy()
    baseline_frame["model_name"] = "baseline_ml"
    baseline_frame["prediction"] = np.clip(
        _inverse_transform_target(
            baseline_model.predict(test_x),
            bool(config["forecasting"].get("use_log_target", False)),
        ),
        a_min=0.0,
        a_max=None,
    )
    prediction_frames.append(baseline_frame)

    proposed_frame = test_frame.copy()
    proposed_frame["model_name"] = "profile_driven_ml"
    proposed_frame["prediction"] = np.clip(
        _inverse_transform_target(
            proposed_model.predict(proposed_test_x),
            bool(config["forecasting"].get("use_log_target", False)),
        ),
        a_min=0.0,
        a_max=None,
    )
    prediction_frames.append(proposed_frame)

    if bool(config["forecasting"]["run_xgboost"]):
        baseline_xgb_model = _fit_xgboost_model(train_x, train_y, val_x, val_y, config, random_offset=5)
        proposed_xgb_model = _fit_xgboost_model(
            proposed_train_x, proposed_train_y, proposed_val_x, proposed_val_y, config, random_offset=6
        )

        baseline_xgb_frame = test_frame.copy()
        baseline_xgb_frame["model_name"] = "baseline_xgb"
        baseline_xgb_frame["prediction"] = np.clip(
            _inverse_transform_target(
                baseline_xgb_model.predict(test_x),
                bool(config["forecasting"].get("use_log_target", False)),
            ),
            a_min=0.0,
            a_max=None,
        )
        prediction_frames.append(baseline_xgb_frame)

        proposed_xgb_frame = test_frame.copy()
        proposed_xgb_frame["model_name"] = "profile_driven_xgb"
        proposed_xgb_frame["prediction"] = np.clip(
            _inverse_transform_target(
                proposed_xgb_model.predict(proposed_test_x),
                bool(config["forecasting"].get("use_log_target", False)),
            ),
            a_min=0.0,
            a_max=None,
        )
        prediction_frames.append(proposed_xgb_frame)

    if bool(config["forecasting"]["run_neural_network"]):
        baseline_mlp_model, baseline_mlp_scaler = _fit_mlp_model(train_x, train_y, val_x, val_y, config, random_offset=10)
        proposed_mlp_model, proposed_mlp_scaler = _fit_mlp_model(
            proposed_train_x, proposed_train_y, proposed_val_x, proposed_val_y, config, random_offset=20
        )

        baseline_mlp_frame = test_frame.copy()
        baseline_mlp_frame["model_name"] = "baseline_mlp"
        baseline_mlp_frame["prediction"] = np.clip(
            _inverse_transform_target(
                baseline_mlp_model.predict(baseline_mlp_scaler.transform(test_x)),
                bool(config["forecasting"].get("use_log_target", False)),
            ),
            a_min=0.0,
            a_max=None,
        )
        prediction_frames.append(baseline_mlp_frame)

        proposed_mlp_frame = test_frame.copy()
        proposed_mlp_frame["model_name"] = "profile_driven_mlp"
        proposed_mlp_frame["prediction"] = np.clip(
            _inverse_transform_target(
                proposed_mlp_model.predict(proposed_mlp_scaler.transform(proposed_test_x)),
                bool(config["forecasting"].get("use_log_target", False)),
            ),
            a_min=0.0,
            a_max=None,
        )
        prediction_frames.append(proposed_mlp_frame)

    if bool(config["forecasting"]["run_gaussian_process"]):
        baseline_gp_model, baseline_gp_scaler = _fit_gaussian_process_model(train_x, train_y, val_x, val_y, config, random_offset=30)
        proposed_gp_model, proposed_gp_scaler = _fit_gaussian_process_model(
            proposed_train_x, proposed_train_y, proposed_val_x, proposed_val_y, config, random_offset=40
        )

        baseline_gp_frame = test_frame.copy()
        baseline_gp_frame["model_name"] = "baseline_gp"
        baseline_gp_frame["prediction"] = np.clip(
            _inverse_transform_target(
                baseline_gp_model.predict(baseline_gp_scaler.transform(test_x)),
                bool(config["forecasting"].get("use_log_target", False)),
            ),
            a_min=0.0,
            a_max=None,
        )
        prediction_frames.append(baseline_gp_frame)

        proposed_gp_frame = test_frame.copy()
        proposed_gp_frame["model_name"] = "profile_driven_gp"
        proposed_gp_frame["prediction"] = np.clip(
            _inverse_transform_target(
                proposed_gp_model.predict(proposed_gp_scaler.transform(proposed_test_x)),
                bool(config["forecasting"].get("use_log_target", False)),
            ),
            a_min=0.0,
            a_max=None,
        )
        prediction_frames.append(proposed_gp_frame)

    prediction_frame = pd.concat(prediction_frames, ignore_index=True)
    overall_metrics, profile_metrics = _build_metric_rows(prediction_frame)

    prediction_path = _resolve_project_path(config, reports_cfg["forecast_prediction_path"])
    overall_path = _resolve_project_path(config, reports_cfg["overall_metric_path"])
    by_profile_path = _resolve_project_path(config, reports_cfg["metric_by_profile_path"])
    prediction_frame.to_csv(prediction_path, index=False)
    overall_metrics.to_csv(overall_path, index=False)
    profile_metrics.to_csv(by_profile_path, index=False)

    return ForecastOutputs(
        supervised_dataset_path=dataset_path,
        prediction_path=prediction_path,
        overall_metric_path=overall_path,
        metric_by_profile_path=by_profile_path,
        train_sample_count=int((supervised["split"] == "train").sum()),
        val_sample_count=int((supervised["split"] == "val").sum()),
        test_sample_count=int((supervised["split"] == "test").sum()),
    )


def prepare_milestone4_forecasting(config_path: str | Path) -> ForecastOutputs:
    config = load_config(config_path)
    return prepare_milestone4_forecasting_from_config(config)

