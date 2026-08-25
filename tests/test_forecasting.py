from __future__ import annotations

import pandas as pd

from water_demand_demo.forecasting import _prepare_feature_matrices, build_forecast_supervised_dataset


def test_supervised_dataset_requires_contiguous_24_hour_history() -> None:
    hourly = pd.DataFrame(
        {
            "smart_meter_id": [1] * 28,
            "tst": pd.date_range("2024-01-01 00:00:00", periods=28, freq="h"),
            "hourly_demand": [1.0] * 28,
            "gap_hours": [1] * 28,
            "is_outlier": [False] * 28,
            "is_imputed_short_gap": [False] * 28,
        }
    )
    hourly = hourly.drop(index=[10]).reset_index(drop=True)
    semantic = pd.DataFrame({"smart_meter_id": [1], "profile_id": ["Profile_1"], "profile_name": ["demo"]})
    config = {
        "splits": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
        "forecasting": {"lag_hours": [1, 2, 3, 6, 12, 24], "rolling_windows": [6, 12, 24]},
    }
    supervised = build_forecast_supervised_dataset(hourly, semantic, config)
    assert supervised.empty


def test_semantic_columns_are_attached_to_supervised_dataset() -> None:
    hourly = pd.DataFrame(
        {
            "smart_meter_id": [2] * 30,
            "tst": pd.date_range("2024-01-01 00:00:00", periods=30, freq="h"),
            "hourly_demand": [float(value) for value in range(30)],
            "gap_hours": [1] * 30,
            "is_outlier": [False] * 30,
            "is_imputed_short_gap": [False] * 30,
        }
    )
    semantic = pd.DataFrame(
        {
            "smart_meter_id": [2],
            "profile_id": ["Profile_2"],
            "profile_name": ["evening_users"],
            "mean_hourly_demand": [3.0],
        }
    )
    config = {
        "splits": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
        "forecasting": {"lag_hours": [1, 2, 3, 6, 12, 24], "rolling_windows": [6, 12, 24]},
    }
    supervised = build_forecast_supervised_dataset(hourly, semantic, config)
    assert "profile_id" in supervised.columns
    assert supervised["profile_id"].eq("Profile_2").all()


def test_outlier_targets_are_removed_from_supervised_dataset() -> None:
    hourly = pd.DataFrame(
        {
            "smart_meter_id": [3] * 30,
            "tst": pd.date_range("2024-01-01 00:00:00", periods=30, freq="h"),
            "hourly_demand": [0.1] * 29 + [99999.0],
            "gap_hours": [1] * 30,
            "is_outlier": [False] * 29 + [True],
            "is_imputed_short_gap": [False] * 30,
        }
    )
    semantic = pd.DataFrame({"smart_meter_id": [3], "profile_id": ["Profile_3"], "profile_name": ["demo"]})
    config = {
        "splits": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
        "forecasting": {"lag_hours": [1, 2, 3, 6, 12, 24], "rolling_windows": [6, 12, 24]},
    }
    supervised = build_forecast_supervised_dataset(hourly, semantic, config)
    assert (supervised["target_demand"] < 1000).all()


def test_supervised_dataset_keeps_non_outlier_rows_after_filtering() -> None:
    hourly = pd.DataFrame(
        {
            "smart_meter_id": [4] * 40,
            "tst": pd.date_range("2024-01-01 00:00:00", periods=40, freq="h"),
            "hourly_demand": [0.2] * 40,
            "gap_hours": [1] * 40,
            "is_outlier": [False] * 40,
            "is_imputed_short_gap": [False] * 40,
        }
    )
    semantic = pd.DataFrame({"smart_meter_id": [4], "profile_id": ["Profile_4"], "profile_name": ["steady"]})
    config = {
        "splits": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
        "forecasting": {"lag_hours": [1, 2, 3, 6, 12, 24], "rolling_windows": [6, 12, 24]},
    }
    supervised = build_forecast_supervised_dataset(hourly, semantic, config)
    assert not supervised.empty


def test_supervised_dataset_contains_expected_lag_columns() -> None:
    hourly = pd.DataFrame(
        {
            "smart_meter_id": [5] * 40,
            "tst": pd.date_range("2024-01-01 00:00:00", periods=40, freq="h"),
            "hourly_demand": [0.2] * 40,
            "gap_hours": [1] * 40,
            "is_outlier": [False] * 40,
            "is_imputed_short_gap": [False] * 40,
        }
    )
    semantic = pd.DataFrame({"smart_meter_id": [5], "profile_id": ["Profile_5"], "profile_name": ["regular"]})
    config = {
        "splits": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
        "forecasting": {"lag_hours": [1, 2, 3, 6, 12, 24], "rolling_windows": [6, 12, 24]},
    }
    supervised = build_forecast_supervised_dataset(hourly, semantic, config)
    assert {"lag_1h", "lag_24h", "rolling_mean_24h", "rolling_std_24h"}.issubset(supervised.columns)


def test_feature_flags_add_extended_columns() -> None:
    hourly = pd.DataFrame(
        {
            "smart_meter_id": [6] * 120,
            "tst": pd.date_range("2024-01-01 00:00:00", periods=120, freq="h"),
            "hourly_demand": [0.2] * 120,
            "gap_hours": [1] * 120,
            "is_outlier": [False] * 120,
            "is_imputed_short_gap": [False] * 120,
        }
    )
    semantic = pd.DataFrame(
        {
            "smart_meter_id": [6],
            "profile_id": ["Profile_6"],
            "profile_name": ["regular"],
            "mean_hourly_demand": [0.2],
            "morning_share": [0.3],
            "evening_share": [0.2],
            "weekend_weekday_ratio": [1.0],
        }
    )
    config = {
        "splits": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
        "forecasting": {
            "lag_hours": [1, 2, 3, 6, 12, 24],
            "rolling_windows": [6, 12, 24],
            "add_extended_lags": True,
            "extended_lag_hours": [48, 72],
            "add_same_hour_statistics": True,
            "same_hour_windows_days": [3],
            "add_trend_features": True,
            "add_daily_progress_features": True,
            "add_profile_interactions": True,
        },
    }
    supervised = build_forecast_supervised_dataset(hourly, semantic, config)
    expected = {
        "lag_48h",
        "lag_72h",
        "same_hour_mean_3d",
        "daily_cumulative_demand",
        "trend_diff_24h",
        "lag24_x_profile_mean",
    }
    assert expected.issubset(supervised.columns)


def test_prepare_feature_matrices_keeps_new_feature_families() -> None:
    supervised = pd.DataFrame(
        {
            "smart_meter_id": [1, 1, 1],
            "target_tst": pd.date_range("2024-01-01 00:00:00", periods=3, freq="h"),
            "split": ["train", "val", "test"],
            "target_demand": [0.1, 0.2, 0.3],
            "lag_1h": [0.05, 0.1, 0.2],
            "rolling_mean_6h": [0.05, 0.1, 0.2],
            "same_hour_mean_3d": [0.04, 0.09, 0.18],
            "trend_diff_24h": [0.01, 0.02, 0.03],
            "daily_cumulative_demand": [0.1, 0.3, 0.6],
            "hour_of_day": [0, 1, 2],
            "day_of_week": [0, 0, 0],
            "is_weekend": [0, 0, 0],
            "hour_sin": [0.0, 0.1, 0.2],
            "hour_cos": [1.0, 0.9, 0.8],
            "profile_id": ["Profile_1", "Profile_1", "Profile_1"],
            "profile_name": ["demo", "demo", "demo"],
        }
    )

    *_matrices, feature_columns = _prepare_feature_matrices(supervised, use_semantic_features=False)

    assert "same_hour_mean_3d" in feature_columns
    assert "trend_diff_24h" in feature_columns
    assert "daily_cumulative_demand" in feature_columns


def test_same_hour_statistics_use_previous_days_same_hour() -> None:
    values = ([1.0] * 24) + ([10.0] * 24) + ([100.0] * 24) + ([1000.0] * 24)
    hourly = pd.DataFrame(
        {
            "smart_meter_id": [7] * 96,
            "tst": pd.date_range("2024-01-01 00:00:00", periods=96, freq="h"),
            "hourly_demand": values,
            "gap_hours": [1] * 96,
            "is_outlier": [False] * 96,
            "is_imputed_short_gap": [False] * 96,
        }
    )
    semantic = pd.DataFrame({"smart_meter_id": [7], "profile_id": ["Profile_7"], "profile_name": ["regular"]})
    config = {
        "splits": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
        "forecasting": {
            "lag_hours": [1, 2, 3, 6, 12, 24],
            "rolling_windows": [6, 12, 24],
            "add_same_hour_statistics": True,
            "same_hour_windows_days": [3],
            "add_extended_lags": True,
            "extended_lag_hours": [48, 72],
        },
    }
    supervised = build_forecast_supervised_dataset(hourly, semantic, config)
    row = supervised.loc[supervised["target_tst"] == pd.Timestamp("2024-01-04 00:00:00")].iloc[0]
    assert row["same_hour_mean_3d"] == 37.0

