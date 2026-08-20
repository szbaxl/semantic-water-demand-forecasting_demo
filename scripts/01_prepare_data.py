from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from water_demand_demo import prepare_milestone1_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 1 SmartH2O data preparation.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = prepare_milestone1_data(args.config)
    print(f"Region: {outputs.region}")
    print(f"Households seen: {outputs.household_count}")
    print(f"Households meeting default quality thresholds: {outputs.selected_household_count}")
    print(f"Hourly demand parquet: {outputs.hourly_demand_path}")
    print(f"Quality report CSV: {outputs.quality_report_path}")
    print(f"Household static overview CSV: {outputs.household_static_path}")


if __name__ == "__main__":
    main()
