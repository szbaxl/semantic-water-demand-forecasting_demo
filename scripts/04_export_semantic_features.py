from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from water_demand_demo import export_semantic_profile_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export semantic profile features for forecasting.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = export_semantic_profile_features(args.config)
    print(f"Semantic feature CSV: {outputs.semantic_feature_path}")
    print(f"Households exported: {outputs.household_count}")
    print(f"Feature columns: {outputs.feature_column_count}")


if __name__ == "__main__":
    main()
