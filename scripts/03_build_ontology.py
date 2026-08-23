from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from water_demand_demo import prepare_milestone3_ontology


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ontology assets for Milestone 3.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = prepare_milestone3_ontology(args.config)
    print(f"Ontology path: {outputs.ontology_path}")
    print(f"Instance path: {outputs.instance_path}")
    print(f"SPARQL path: {outputs.query_path}")
    print(f"Ontology README: {outputs.readme_path}")
    print(f"Households exported: {outputs.household_count}")


if __name__ == "__main__":
    main()
