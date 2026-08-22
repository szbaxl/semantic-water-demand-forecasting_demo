from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from water_demand_demo import prepare_milestone2_profiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 2 behaviour profiling.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = prepare_milestone2_profiles(args.config)
    print(f"Selected households profiled: {outputs.selected_household_count}")
    print(f"Chosen cluster count: {outputs.chosen_cluster_count}")
    print(f"Behaviour features CSV: {outputs.behaviour_feature_path}")
    print(f"Consumer profiles CSV: {outputs.profile_path}")
    print(f"Split summary CSV: {outputs.split_path}")
    print(f"Cluster metric CSV: {outputs.cluster_metric_path}")


if __name__ == "__main__":
    main()
