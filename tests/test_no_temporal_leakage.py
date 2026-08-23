from __future__ import annotations

import pandas as pd

from water_demand_demo.data import build_behaviour_features, split_hourly_series
from water_demand_demo.ontology import export_semantic_profile_features, prepare_milestone3_ontology


def test_train_val_test_windows_do_not_overlap() -> None:
    config = {
        "splits": {"train_ratio": 0.70, "val_ratio": 0.15, "test_ratio": 0.15},
    }
    frame = pd.DataFrame(
        {
            "smart_meter_id": [11] * 20,
            "tst": pd.date_range("2024-01-01 00:00:00", periods=20, freq="h"),
            "hourly_demand": [1.0] * 20,
            "gap_hours": [1] * 20,
            "is_outlier": [False] * 20,
            "is_imputed_short_gap": [False] * 20,
        }
    )
    split = split_hourly_series(frame, config)
    train_end = split.loc[split["split"] == "train", "tst"].max()
    val_start = split.loc[split["split"] == "val", "tst"].min()
    val_end = split.loc[split["split"] == "val", "tst"].max()
    test_start = split.loc[split["split"] == "test", "tst"].min()
    assert train_end < val_start
    assert val_end < test_start


def test_behaviour_features_use_training_rows_only() -> None:
    base_frame = pd.DataFrame(
        {
            "smart_meter_id": [5] * 6,
            "tst": pd.date_range("2024-01-01 00:00:00", periods=6, freq="h"),
            "hourly_demand": [1.0, 1.0, 1.0, 99.0, 99.0, 99.0],
            "gap_hours": [1] * 6,
            "is_outlier": [False] * 6,
            "is_imputed_short_gap": [False] * 6,
            "split": ["train", "train", "train", "test", "test", "test"],
        }
    )
    altered_frame = base_frame.copy()
    altered_frame.loc[altered_frame["split"] == "test", "hourly_demand"] = 0.0
    first = build_behaviour_features(base_frame)
    second = build_behaviour_features(altered_frame)
    assert first["mean_hourly_demand"].iat[0] == second["mean_hourly_demand"].iat[0]
    assert first["peak_hour"].iat[0] == second["peak_hour"].iat[0]


def test_semantic_features_join_back_to_profiles() -> None:
    prepare_milestone3_ontology("configs/default.yaml")
    outputs = export_semantic_profile_features("configs/default.yaml")
    semantic = pd.read_csv(outputs.semantic_feature_path)
    profiles = pd.read_csv("outputs/tables/consumer_profiles.csv")[["smart_meter_id"]].drop_duplicates()
    merged = profiles.merge(semantic, on="smart_meter_id", how="left")
    assert merged["profile_id"].notna().all()
