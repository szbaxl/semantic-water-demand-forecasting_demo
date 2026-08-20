from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
import yaml


CONSUMPTION_FILENAME = "smarth2o_anonymized_consumptions.csv"
HOUSEHOLD_FILENAME = "smarth2o_anonymized_households.csv"


@dataclass
class PreparedOutputs:
    hourly_demand_path: Path
    quality_report_path: Path
    household_static_path: Path
    region: str
    household_count: int
    selected_household_count: int


def load_config(config_path: str | Path) -> dict:
    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    project_root = config_path.parents[1]
    config["_meta"] = {
        "config_path": str(config_path),
        "project_root": str(project_root),
    }
    return config


def _resolve_project_path(config: dict, path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(config["_meta"]["project_root"]) / candidate


def _ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_tegna_data(config: dict) -> tuple[Path, Path]:
    data_cfg = config["data"]
    extract_dir = _resolve_project_path(config, data_cfg["tegna_extract_dir"])
    consumption_path = extract_dir / CONSUMPTION_FILENAME
    household_path = extract_dir / HOUSEHOLD_FILENAME
    if consumption_path.exists() and household_path.exists():
        return consumption_path, household_path

    raw_dir = _ensure_directory(_resolve_project_path(config, data_cfg["raw_dir"]) / "zenodo")
    archive_path = raw_dir / "datasets-v1.0.zip"
    if not archive_path.exists():
        archive_path = _download_zenodo_archive(config, archive_path)

    _extract_tegna_archive(config, archive_path, extract_dir)
    if not consumption_path.exists() or not household_path.exists():
        raise FileNotFoundError(
            "Tegna extraction did not produce the expected SmartH2O CSV files."
        )
    return consumption_path, household_path


def _download_zenodo_archive(config: dict, archive_path: Path) -> Path:
    record_url = config["data"]["zenodo_record_url"]
    response = requests.get(record_url, timeout=60)
    response.raise_for_status()
    record = response.json()
    try:
        file_info = record["files"][0]
        download_url = file_info["links"]["self"]
    except (IndexError, KeyError) as exc:
        raise RuntimeError("Could not resolve the Zenodo download URL.") from exc

    payload = requests.get(download_url, timeout=180)
    payload.raise_for_status()
    archive_path.write_bytes(payload.content)
    return archive_path


def _extract_tegna_archive(config: dict, archive_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    member_name = config["data"]["tegna_archive_member"]
    with ZipFile(archive_path) as outer_zip:
        with outer_zip.open(member_name) as inner_stream:
            inner_bytes = inner_stream.read()
    with ZipFile(BytesIO(inner_bytes)) as inner_zip:
        inner_zip.extractall(extract_dir)


def load_consumptions(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected_columns = {"smart_meter_id", "tst", "meter_reading"}
    missing = expected_columns - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns in consumptions file: {sorted(missing)}")
    frame = frame[["smart_meter_id", "tst", "meter_reading"]].copy()
    frame["smart_meter_id"] = frame["smart_meter_id"].astype("int64")
    frame["tst"] = pd.to_datetime(frame["tst"], utc=False, errors="coerce")
    frame["tst"] = frame["tst"].dt.floor("h")
    frame["meter_reading"] = pd.to_numeric(frame["meter_reading"], errors="coerce")
    frame = frame.dropna(subset=["smart_meter_id", "tst", "meter_reading"])
    return frame


def build_household_static_overview(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    static_columns = [
        "smart_meter_id",
        "household_size",
        "household_garden_area",
        "household_pool_volume",
        "household_pool",
        "household_garden",
        "residency_type",
        "number_bathrooms",
        "environmental_attitude",
        "irrigation_system",
        "house_plants",
        "balcony_plants",
        "building_size",
    ]
    available_columns = [column for column in static_columns if column in frame.columns]
    static_frame = frame[available_columns].copy()
    static_frame = static_frame.groupby("smart_meter_id", as_index=False).first()
    return static_frame.sort_values("smart_meter_id").reset_index(drop=True)


def compute_quality_report(consumptions: pd.DataFrame, config: dict) -> pd.DataFrame:
    cleaning_cfg = config["cleaning"]
    duplicate_keep = cleaning_cfg["duplicate_keep"]
    sorted_frame = consumptions.sort_values(["smart_meter_id", "tst", "meter_reading"]).copy()
    duplicate_counts = (
        sorted_frame.duplicated(subset=["smart_meter_id", "tst"], keep=False)
        .groupby(sorted_frame["smart_meter_id"])
        .sum()
        .astype("int64")
    )
    raw_counts = sorted_frame.groupby("smart_meter_id").size().astype("int64")

    deduped = (
        sorted_frame.drop_duplicates(subset=["smart_meter_id", "tst"], keep=duplicate_keep)
        .sort_values(["smart_meter_id", "tst"])
        .reset_index(drop=True)
    )
    deduped["delta"] = deduped.groupby("smart_meter_id")["meter_reading"].diff()
    positive = deduped.loc[deduped["delta"] >= 0, ["smart_meter_id", "delta"]]
    quantiles = positive.groupby("smart_meter_id")["delta"].quantile([0.25, 0.75]).unstack()
    if quantiles.empty:
        thresholds = pd.Series(dtype="float64")
    else:
        thresholds = quantiles[0.75] + cleaning_cfg["outlier_iqr_multiplier"] * (quantiles[0.75] - quantiles[0.25])

    meter_ids = deduped["smart_meter_id"]
    threshold_series = meter_ids.map(thresholds)
    deduped["is_extreme"] = deduped["delta"] > threshold_series
    summary = deduped.groupby("smart_meter_id").agg(
        start_time=("tst", "min"),
        end_time=("tst", "max"),
        observed_hours=("tst", "nunique"),
        negative_increment_count=("delta", lambda values: int((values < 0).sum())),
        extreme_increment_count=("is_extreme", lambda values: int(values.fillna(False).sum())),
    )
    expected_hours = ((summary["end_time"] - summary["start_time"]).dt.total_seconds() // 3600 + 1).astype("int64")
    summary["raw_record_count"] = raw_counts
    summary["duplicate_timestamp_count"] = duplicate_counts.reindex(summary.index, fill_value=0)
    summary["missing_interval_ratio"] = ((expected_hours - summary["observed_hours"]).clip(lower=0) / expected_hours).fillna(0.0)
    summary["available_coverage_days"] = summary["observed_hours"] / 24.0
    summary["selected_for_modelling"] = (
        (summary["available_coverage_days"] >= cleaning_cfg["minimum_coverage_days"])
        & (summary["missing_interval_ratio"] <= cleaning_cfg["maximum_missing_ratio"])
        & (summary["negative_increment_count"] <= cleaning_cfg["maximum_negative_increments"])
    )
    report = (
        summary.reset_index()[
            [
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
            ]
        ]
    )
    return report.sort_values("smart_meter_id").reset_index(drop=True)


def reconstruct_hourly_demand(consumptions: pd.DataFrame, config: dict) -> pd.DataFrame:
    cleaning_cfg = config["cleaning"]
    max_gap_hours = int(cleaning_cfg["max_gap_hours_to_distribute"])
    short_gap_fill_hours = int(cleaning_cfg["short_gap_fill_hours"])
    deduped = (
        consumptions.sort_values(["smart_meter_id", "tst", "meter_reading"])
        .drop_duplicates(subset=["smart_meter_id", "tst"], keep=cleaning_cfg["duplicate_keep"])
        .sort_values(["smart_meter_id", "tst"])
        .reset_index(drop=True)
    )
    deduped["prev_tst"] = deduped.groupby("smart_meter_id")["tst"].shift()
    deduped["prev_reading"] = deduped.groupby("smart_meter_id")["meter_reading"].shift()
    deduped["delta"] = deduped["meter_reading"] - deduped["prev_reading"]
    deduped["gap_hours"] = (
        (deduped["tst"] - deduped["prev_tst"]).dt.total_seconds().div(3600).fillna(0).astype("int64")
    )

    positive = deduped.loc[deduped["delta"] >= 0, ["smart_meter_id", "delta"]]
    quantiles = positive.groupby("smart_meter_id")["delta"].quantile([0.25, 0.75]).unstack()
    if quantiles.empty:
        thresholds = pd.Series(dtype="float64")
    else:
        thresholds = quantiles[0.75] + cleaning_cfg["outlier_iqr_multiplier"] * (quantiles[0.75] - quantiles[0.25])

    deduped["is_outlier"] = deduped["delta"] > deduped["smart_meter_id"].map(thresholds)
    valid_intervals = deduped.loc[
        (deduped["gap_hours"] >= 1)
        & (deduped["gap_hours"] <= max_gap_hours)
        & (deduped["delta"] >= 0),
        ["smart_meter_id", "prev_tst", "gap_hours", "delta", "is_outlier"],
    ].copy()
    if valid_intervals.empty:
        return pd.DataFrame(
            columns=[
                "smart_meter_id",
                "tst",
                "hourly_demand",
                "gap_hours",
                "is_outlier",
                "is_imputed_short_gap",
            ]
        )

    repeated = valid_intervals.loc[valid_intervals.index.repeat(valid_intervals["gap_hours"])].copy()
    repeated["step"] = repeated.groupby(level=0).cumcount() + 1
    repeated["tst"] = repeated["prev_tst"] + pd.to_timedelta(repeated["step"], unit="h")
    repeated["hourly_demand"] = repeated["delta"] / repeated["gap_hours"]
    repeated["is_imputed_short_gap"] = (
        (repeated["gap_hours"] > 1) & (repeated["gap_hours"] <= short_gap_fill_hours)
    )
    hourly = repeated[
        [
            "smart_meter_id",
            "tst",
            "hourly_demand",
            "gap_hours",
            "is_outlier",
            "is_imputed_short_gap",
        ]
    ].sort_values(["smart_meter_id", "tst"]).reset_index(drop=True)
    if hourly.empty:
        return hourly
    return hourly


def prepare_milestone1_data(config_path: str | Path) -> PreparedOutputs:
    config = load_config(config_path)
    _ensure_directory(config["data"]["raw_dir"])
    _ensure_directory(config["data"]["interim_dir"])
    _ensure_directory(config["data"]["processed_dir"])
    outputs_dir = _ensure_directory(_resolve_project_path(config, config["data"]["outputs_dir"]))
    _ensure_directory(outputs_dir / "tables")
    _ensure_directory(outputs_dir / "figures")
    _ensure_directory(outputs_dir / "metrics")

    consumption_path, household_path = ensure_tegna_data(config)
    consumptions = load_consumptions(consumption_path)
    quality_report = compute_quality_report(consumptions, config)
    hourly_demand = reconstruct_hourly_demand(consumptions, config)
    static_overview = build_household_static_overview(household_path)

    quality_path = _resolve_project_path(config, config["reports"]["quality_report_path"])
    hourly_path = _resolve_project_path(config, config["reports"]["hourly_demand_path"])
    static_path = _resolve_project_path(config, config["reports"]["household_static_path"])
    quality_report.to_csv(quality_path, index=False)
    hourly_demand.to_parquet(hourly_path, index=False)
    static_overview.to_csv(static_path, index=False)

    return PreparedOutputs(
        hourly_demand_path=hourly_path,
        quality_report_path=quality_path,
        household_static_path=static_path,
        region=config["project"]["default_region"],
        household_count=int(consumptions["smart_meter_id"].nunique()),
        selected_household_count=int(quality_report["selected_for_modelling"].sum()),
    )
