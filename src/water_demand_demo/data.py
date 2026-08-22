from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler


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


@dataclass
class ProfileOutputs:
    behaviour_feature_path: Path
    profile_path: Path
    split_path: Path
    cluster_metric_path: Path
    selected_household_count: int
    chosen_cluster_count: int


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


def split_hourly_series(hourly_demand: pd.DataFrame, config: dict) -> pd.DataFrame:
    split_cfg = config["splits"]
    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["val_ratio"])
    test_ratio = float(split_cfg["test_ratio"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    ordered = hourly_demand.sort_values(["smart_meter_id", "tst"]).reset_index(drop=True).copy()
    ordered["row_number"] = ordered.groupby("smart_meter_id").cumcount()
    ordered["household_rows"] = ordered.groupby("smart_meter_id")["smart_meter_id"].transform("size")

    train_cutoff = np.floor(ordered["household_rows"] * train_ratio).astype("int64")
    val_cutoff = np.floor(ordered["household_rows"] * (train_ratio + val_ratio)).astype("int64")
    train_cutoff = train_cutoff.clip(lower=1)
    val_cutoff = np.maximum(val_cutoff, train_cutoff + 1)
    val_cutoff = np.minimum(val_cutoff, ordered["household_rows"])

    ordered["split"] = np.where(
        ordered["row_number"] < train_cutoff,
        "train",
        np.where(ordered["row_number"] < val_cutoff, "val", "test"),
    )
    return ordered.drop(columns=["row_number", "household_rows"])


def build_behaviour_features(hourly_with_splits: pd.DataFrame) -> pd.DataFrame:
    train = hourly_with_splits.loc[hourly_with_splits["split"] == "train"].copy()
    if train.empty:
        raise ValueError("No training rows available to build behaviour features.")

    train["hour_of_day"] = train["tst"].dt.hour
    train["day_of_week"] = train["tst"].dt.dayofweek
    train["is_weekend"] = train["day_of_week"] >= 5

    base = train.groupby("smart_meter_id").agg(
        train_observations=("hourly_demand", "size"),
        train_start_time=("tst", "min"),
        train_end_time=("tst", "max"),
        mean_hourly_demand=("hourly_demand", "mean"),
        std_hourly_demand=("hourly_demand", "std"),
        max_hourly_demand=("hourly_demand", "max"),
        zero_demand_ratio=("hourly_demand", lambda values: float((values <= 0).mean())),
        outlier_ratio=("is_outlier", lambda values: float(values.mean())),
        imputed_ratio=("is_imputed_short_gap", lambda values: float(values.mean())),
    )
    base["std_hourly_demand"] = base["std_hourly_demand"].fillna(0.0)

    hour_curve = (
        train.groupby(["smart_meter_id", "hour_of_day"])["hourly_demand"]
        .mean()
        .unstack(fill_value=0.0)
        .reindex(columns=range(24), fill_value=0.0)
    )
    hour_curve.columns = [f"mean_hour_{hour:02d}" for hour in hour_curve.columns]

    curve_totals = hour_curve.sum(axis=1).replace(0.0, np.nan)
    normalized_curve = hour_curve.div(curve_totals, axis=0).fillna(0.0)
    normalized_curve.columns = [column.replace("mean_", "share_") for column in normalized_curve.columns]

    hour_index = pd.Index(range(24))
    peak_hour = hour_curve.reindex(columns=[f"mean_hour_{hour:02d}" for hour in hour_index]).idxmax(axis=1)
    peak_hour = peak_hour.str.replace("mean_hour_", "", regex=False).astype("int64")

    period_map = {
        "night_share": range(0, 6),
        "morning_share": range(6, 12),
        "afternoon_share": range(12, 18),
        "evening_share": range(18, 24),
    }
    period_features = {}
    for feature_name, hours in period_map.items():
        columns = [f"share_hour_{hour:02d}" for hour in hours]
        period_features[feature_name] = normalized_curve[columns].sum(axis=1)
    period_frame = pd.DataFrame(period_features)

    weekday_weekend = (
        train.groupby(["smart_meter_id", "is_weekend"])["hourly_demand"].mean().unstack(fill_value=np.nan)
    )
    weekday_mean = weekday_weekend.get(False, pd.Series(index=weekday_weekend.index, dtype="float64"))
    weekend_mean = weekday_weekend.get(True, pd.Series(index=weekday_weekend.index, dtype="float64"))
    weekend_ratio = (weekend_mean / weekday_mean.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    feature_frame = pd.concat([base, hour_curve, normalized_curve, period_frame], axis=1)
    feature_frame["peak_hour"] = peak_hour
    feature_frame["weekend_weekday_ratio"] = weekend_ratio
    feature_frame = feature_frame.reset_index().sort_values("smart_meter_id").reset_index(drop=True)
    return feature_frame


def score_cluster_candidates(feature_frame: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    clustering_cfg = config["clustering"]
    feature_columns = [column for column in feature_frame.columns if column not in {"smart_meter_id", "train_start_time", "train_end_time"}]
    numeric_frame = feature_frame[feature_columns].copy()
    numeric_frame = numeric_frame.select_dtypes(include=["number", "bool"]).astype("float64")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric_frame)

    max_components = min(int(clustering_cfg["pca_components"]), scaled.shape[0], scaled.shape[1])
    if max_components < 1:
        raise ValueError("Not enough data to compute PCA components.")
    pca = PCA(n_components=max_components, random_state=int(config["project"]["random_seed"]))
    pca_scores = pca.fit_transform(scaled)

    min_k = int(clustering_cfg["min_k"])
    max_k = min(int(clustering_cfg["max_k"]), len(feature_frame) - 1)
    if max_k < min_k:
        min_k = max(2, max_k)
    candidate_ks = list(range(min_k, max_k + 1))
    if not candidate_ks:
        raise ValueError("Not enough households to evaluate clustering candidates.")

    metric_rows = []
    preferred_band = set(range(3, 6))
    best_preferred = None
    best_overall = None

    for k in candidate_ks:
        model = KMeans(
            n_clusters=k,
            n_init=20,
            random_state=int(config["project"]["random_seed"]),
        )
        labels = model.fit_predict(pca_scores)
        silhouette = silhouette_score(pca_scores, labels)
        calinski = calinski_harabasz_score(pca_scores, labels)
        row = {
            "k": k,
            "silhouette_score": silhouette,
            "calinski_harabasz_score": calinski,
            "inertia": float(model.inertia_),
        }
        metric_rows.append(row)
        candidate = (silhouette, calinski, -k)
        if best_overall is None or candidate > best_overall[0]:
            best_overall = (candidate, k)
        if k in preferred_band and (best_preferred is None or candidate > best_preferred[0]):
            best_preferred = (candidate, k)

    chosen_k = best_preferred[1] if best_preferred is not None else best_overall[1]
    metric_frame = pd.DataFrame(metric_rows).sort_values("k").reset_index(drop=True)

    final_model = KMeans(
        n_clusters=chosen_k,
        n_init=20,
        random_state=int(config["project"]["random_seed"]),
    )
    final_labels = final_model.fit_predict(pca_scores)

    clustered = feature_frame.copy()
    clustered["cluster_id"] = final_labels.astype("int64")
    for index in range(pca_scores.shape[1]):
        clustered[f"pca_component_{index + 1}"] = pca_scores[:, index]
    return clustered, metric_frame, chosen_k


def build_consumer_profiles(clustered_features: pd.DataFrame) -> pd.DataFrame:
    grouped = clustered_features.groupby("cluster_id")
    cluster_stats = grouped.agg(
        member_count=("smart_meter_id", "size"),
        mean_hourly_demand=("mean_hourly_demand", "mean"),
        weekend_weekday_ratio=("weekend_weekday_ratio", "mean"),
        night_share=("night_share", "mean"),
        morning_share=("morning_share", "mean"),
        afternoon_share=("afternoon_share", "mean"),
        evening_share=("evening_share", "mean"),
    )

    demand_quantiles = cluster_stats["mean_hourly_demand"].quantile([0.33, 0.66]).to_dict()

    def demand_band(value: float) -> str:
        if value <= demand_quantiles.get(0.33, value):
            return "low"
        if value <= demand_quantiles.get(0.66, value):
            return "medium"
        return "high"

    period_columns = ["night_share", "morning_share", "afternoon_share", "evening_share"]
    cluster_stats["dominant_period"] = cluster_stats[period_columns].idxmax(axis=1).str.replace("_share", "", regex=False)
    cluster_stats["intensity_band"] = cluster_stats["mean_hourly_demand"].map(demand_band)
    cluster_stats["profile_name"] = cluster_stats["intensity_band"] + "_" + cluster_stats["dominant_period"] + "_users"
    cluster_stats["profile_summary"] = (
        "Typical "
        + cluster_stats["intensity_band"]
        + "-demand households with stronger "
        + cluster_stats["dominant_period"]
        + " water use."
    )

    profiles = clustered_features.merge(
        cluster_stats[["profile_name", "profile_summary", "member_count"]],
        left_on="cluster_id",
        right_index=True,
        how="left",
    )
    return profiles.sort_values(["cluster_id", "smart_meter_id"]).reset_index(drop=True)


def prepare_milestone2_profiles(config_path: str | Path) -> ProfileOutputs:
    config = load_config(config_path)
    outputs_dir = _ensure_directory(_resolve_project_path(config, config["data"]["outputs_dir"]))
    _ensure_directory(outputs_dir / "tables")
    _ensure_directory(outputs_dir / "figures")
    _ensure_directory(outputs_dir / "metrics")

    quality_path = _resolve_project_path(config, config["reports"]["quality_report_path"])
    hourly_path = _resolve_project_path(config, config["reports"]["hourly_demand_path"])

    quality_report = pd.read_csv(quality_path, parse_dates=["start_time", "end_time"])
    hourly_demand = pd.read_parquet(hourly_path)
    hourly_demand["tst"] = pd.to_datetime(hourly_demand["tst"])

    selected_ids = quality_report.loc[quality_report["selected_for_modelling"], "smart_meter_id"]
    model_frame = hourly_demand.loc[hourly_demand["smart_meter_id"].isin(selected_ids)].copy()
    split_frame = split_hourly_series(model_frame, config)
    behaviour_features = build_behaviour_features(split_frame)
    clustered_features, cluster_metrics, chosen_k = score_cluster_candidates(behaviour_features, config)
    profiles = build_consumer_profiles(clustered_features)

    split_summary = (
        split_frame.groupby(["smart_meter_id", "split"]).size().unstack(fill_value=0).reset_index()
        .sort_values("smart_meter_id")
        .reset_index(drop=True)
    )

    behaviour_path = _resolve_project_path(config, config["reports"]["behaviour_feature_path"])
    profile_path = _resolve_project_path(config, config["reports"]["consumer_profile_path"])
    split_path = _resolve_project_path(config, config["reports"]["split_summary_path"])
    metric_path = _resolve_project_path(config, config["reports"]["cluster_metric_path"])

    clustered_features.to_csv(behaviour_path, index=False)
    profiles.to_csv(profile_path, index=False)
    split_summary.to_csv(split_path, index=False)
    cluster_metrics.to_csv(metric_path, index=False)

    return ProfileOutputs(
        behaviour_feature_path=behaviour_path,
        profile_path=profile_path,
        split_path=split_path,
        cluster_metric_path=metric_path,
        selected_household_count=int(behaviour_features["smart_meter_id"].nunique()),
        chosen_cluster_count=int(chosen_k),
    )
