from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from water_demand_demo import (
    export_semantic_profile_features,
    prepare_milestone1_data,
    prepare_milestone2_profiles,
    prepare_milestone3_ontology,
    prepare_milestone4_forecasting,
)
from water_demand_demo.data import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full semantic water-demand forecasting pipeline.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the YAML configuration file.",
    )
    return parser.parse_args()


def _write_run_metadata(config_path: str) -> Path:
    config = load_config(config_path)
    outputs_dir = Path(config["_meta"]["project_root"]) / config["data"]["outputs_dir"]
    metrics_dir = outputs_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = metrics_dir / "run_metadata.json"
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "config_path": config["_meta"]["config_path"],
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return metadata_path


def main() -> None:
    args = parse_args()

    print("[1/5] Preparing hourly demand data and quality report...")
    milestone1 = prepare_milestone1_data(args.config)
    print(f"      Hourly demand: {milestone1.hourly_demand_path}")
    print(f"      Quality report: {milestone1.quality_report_path}")

    print("[2/5] Building household behaviour profiles...")
    milestone2 = prepare_milestone2_profiles(args.config)
    print(f"      Consumer profiles: {milestone2.profile_path}")
    print(f"      Cluster count: {milestone2.chosen_cluster_count}")

    print("[3/5] Building ontology and household instances...")
    milestone3 = prepare_milestone3_ontology(args.config)
    print(f"      Ontology: {milestone3.ontology_path}")
    print(f"      Instances: {milestone3.instance_path}")

    print("[4/5] Exporting semantic profile features...")
    semantic = export_semantic_profile_features(args.config)
    print(f"      Semantic features: {semantic.semantic_feature_path}")

    print("[5/5] Training and evaluating forecasting models...")
    milestone4 = prepare_milestone4_forecasting(args.config)
    print(f"      Overall metrics: {milestone4.overall_metric_path}")
    print(f"      Profile metrics: {milestone4.metric_by_profile_path}")

    metadata_path = _write_run_metadata(args.config)
    print(f"Run metadata: {metadata_path}")


if __name__ == "__main__":
    main()
