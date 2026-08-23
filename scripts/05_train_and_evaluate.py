from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from water_demand_demo import prepare_milestone4_forecasting


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Milestone 4 forecasting models.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = prepare_milestone4_forecasting(args.config)
    print(f"Forecast dataset CSV: {outputs.supervised_dataset_path}")
    print(f"Prediction CSV: {outputs.prediction_path}")
    print(f"Overall metrics CSV: {outputs.overall_metric_path}")
    print(f"Metrics by consumer type CSV: {outputs.metric_by_profile_path}")
    print(f"Train samples: {outputs.train_sample_count}")
    print(f"Validation samples: {outputs.val_sample_count}")
    print(f"Test samples: {outputs.test_sample_count}")


if __name__ == "__main__":
    main()
