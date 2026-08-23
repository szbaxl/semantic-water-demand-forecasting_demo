from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from water_demand_demo.data import load_config
from water_demand_demo.forecasting import prepare_milestone4_forecasting_from_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare feature-processing variants on the existing forecasting algorithms.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the YAML configuration file.",
    )
    return parser.parse_args()


def _variant_config(base_config: dict, suffix: str) -> dict:
    variant = copy.deepcopy(base_config)
    variant["reports"]["forecast_dataset_path"] = f"outputs/tables/forecast_supervised_dataset_{suffix}.csv"
    variant["reports"]["forecast_prediction_path"] = f"outputs/tables/forecast_predictions_{suffix}.csv"
    variant["reports"]["overall_metric_path"] = f"outputs/metrics/overall_metrics_{suffix}.csv"
    variant["reports"]["metric_by_profile_path"] = f"outputs/metrics/metrics_by_consumer_type_{suffix}.csv"
    variant["forecasting"]["run_neural_network"] = False
    variant["forecasting"]["run_gaussian_process"] = False
    variant["forecasting"]["run_xgboost"] = True
    return variant


def build_variants(base_config: dict) -> list[tuple[str, dict]]:
    variants: list[tuple[str, dict]] = []

    base_variant = _variant_config(base_config, "feature_base")
    base_variant["forecasting"]["add_extended_lags"] = False
    base_variant["forecasting"]["add_same_hour_statistics"] = False
    base_variant["forecasting"]["add_trend_features"] = False
    base_variant["forecasting"]["add_daily_progress_features"] = False
    variants.append(("feature_base", base_variant))

    seasonal_variant = _variant_config(base_config, "feature_seasonal")
    seasonal_variant["forecasting"]["add_same_hour_statistics"] = True
    seasonal_variant["forecasting"]["same_hour_windows_days"] = [3, 7]
    seasonal_variant["forecasting"]["add_extended_lags"] = False
    seasonal_variant["forecasting"]["add_trend_features"] = False
    seasonal_variant["forecasting"]["add_daily_progress_features"] = False
    variants.append(("feature_seasonal", seasonal_variant))

    trend_variant = _variant_config(base_config, "feature_trend")
    trend_variant["forecasting"]["add_extended_lags"] = True
    trend_variant["forecasting"]["extended_lag_hours"] = [48, 72]
    trend_variant["forecasting"]["add_trend_features"] = True
    trend_variant["forecasting"]["add_daily_progress_features"] = True
    trend_variant["forecasting"]["add_same_hour_statistics"] = False
    variants.append(("feature_trend", trend_variant))

    full_variant = _variant_config(base_config, "feature_full")
    full_variant["forecasting"]["add_extended_lags"] = True
    full_variant["forecasting"]["extended_lag_hours"] = [48, 72]
    full_variant["forecasting"]["add_same_hour_statistics"] = True
    full_variant["forecasting"]["same_hour_windows_days"] = [3, 7]
    full_variant["forecasting"]["add_trend_features"] = True
    full_variant["forecasting"]["add_daily_progress_features"] = True
    full_variant["forecasting"]["add_profile_interactions"] = True
    full_variant["forecasting"]["use_log_target"] = True
    variants.append(("feature_full", full_variant))

    return variants


def main() -> None:
    args = parse_args()
    base_config = load_config(args.config)
    all_rows: list[dict] = []

    for variant_name, variant in build_variants(base_config):
        outputs = prepare_milestone4_forecasting_from_config(variant)
        metric_frame = pd.read_csv(outputs.overall_metric_path)
        metric_frame["feature_variant"] = variant_name
        all_rows.extend(metric_frame.to_dict(orient="records"))
        print(f"{variant_name}: {outputs.overall_metric_path}")

    summary = pd.DataFrame(all_rows)
    summary_path = Path(base_config["_meta"]["project_root"]) / "outputs" / "metrics" / "feature_variant_comparison.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Feature comparison summary: {summary_path}")


if __name__ == "__main__":
    main()
