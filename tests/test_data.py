from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from water_demand_demo.data import compute_quality_report, reconstruct_hourly_demand


def load_test_config() -> dict:
    return yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))


def test_negative_deltas_are_not_emitted_as_hourly_demand() -> None:
    config = load_test_config()
    frame = pd.DataFrame(
        {
            "smart_meter_id": [1, 1, 1, 1],
            "tst": pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2024-01-01 01:00:00",
                    "2024-01-01 02:00:00",
                    "2024-01-01 03:00:00",
                ]
            ),
            "meter_reading": [10.0, 15.0, 5.0, 9.0],
        }
    )
    hourly = reconstruct_hourly_demand(frame, config)
    assert (hourly["hourly_demand"] >= 0).all()
    assert len(hourly) == 2


def test_hourly_series_is_monotonic_per_household() -> None:
    config = load_test_config()
    frame = pd.DataFrame(
        {
            "smart_meter_id": [1, 1, 1],
            "tst": pd.to_datetime(
                ["2024-01-01 00:00:00", "2024-01-01 03:00:00", "2024-01-01 01:00:00"]
            ),
            "meter_reading": [0.0, 9.0, 3.0],
        }
    )
    hourly = reconstruct_hourly_demand(frame, config)
    assert hourly["tst"].is_monotonic_increasing
    assert hourly["hourly_demand"].tolist() == [3.0, 3.0, 3.0]


def test_quality_report_contains_required_columns() -> None:
    config = load_test_config()
    frame = pd.DataFrame(
        {
            "smart_meter_id": [1, 1, 1, 2, 2],
            "tst": pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2024-01-01 01:00:00",
                    "2024-01-01 01:00:00",
                    "2024-01-01 00:00:00",
                    "2024-01-01 02:00:00",
                ]
            ),
            "meter_reading": [0.0, 2.0, 2.5, 1.0, 5.0],
        }
    )
    report = compute_quality_report(frame, config)
    required = {
        "smart_meter_id",
        "start_time",
        "end_time",
        "raw_record_count",
        "duplicate_timestamp_count",
        "missing_interval_ratio",
        "negative_increment_count",
        "extreme_increment_count",
        "available_coverage_days",
        "selected_for_modelling",
    }
    assert required.issubset(report.columns)
    assert report.loc[report["smart_meter_id"] == 1, "duplicate_timestamp_count"].iat[0] == 2
