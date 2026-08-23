# Semantic Profile-Driven Short-Term Household Water Demand Forecasting

This repository is a reproducible research demo for **semantic profile-driven short-term household water demand forecasting** using the SmartH2O dataset. The goal is not to build a full decision-support system, but to demonstrate a complete pipeline from raw smart-meter readings to behavioural profiling, semantic consumer modelling, and profile-aware forecasting.

## Research Question

This project studies three connected questions:

1. Can distinct household water-use behaviour profiles be identified from smart-meter data?
2. Can these profiles be represented as queryable semantic consumer knowledge?
3. Under the same forecasting setup, does profile information help next-hour household water-demand prediction?

## End-to-End Pipeline

The implemented pipeline is:

```text
SmartH2O raw household data
-> data cleaning and hourly demand reconstruction
-> behaviour features and consumer profiles
-> ontology and household/profile instances
-> semantic profile feature export
-> baseline and profile-driven forecasting
-> evaluation by overall performance and consumer type
```

## Data Source

- Dataset: SmartH2O anonymised household water-consumption data
- Zenodo record: <https://zenodo.org/records/556152>
- DOI: <https://doi.org/10.5281/zenodo.556152>
- Region used in this demo: `Tegna`

The repository does **not** redistribute the original raw dataset in Git. Data download and placement notes are documented in [data/README.md](D:/semantic-water-demand-forecasting/data/README.md).

## Data Quality and Household Selection

The pipeline reads the real SmartH2O fields and reconstructs hourly demand from cumulative meter readings:

```text
interval_demand(t) = meter_reading(t) - meter_reading(t-1)
```

Key rules:

- duplicate timestamps are resolved with an explicit keep rule;
- negative increments are treated as resets or anomalies, not negative demand;
- short gaps are distributed across hours;
- long gaps are excluded from supervised samples;
- robust per-household outlier flags are retained.

Household-level quality diagnostics are written to:

- [data_quality_report.csv](D:/semantic-water-demand-forecasting/outputs/tables/data_quality_report.csv)

## Consumer Profiling

Profiles are built only from the **training-period** history of each household. The current behaviour feature set includes:

- mean and standard deviation of hourly demand
- maximum hourly demand
- zero-demand ratio
- morning and evening usage shares
- weekend/weekday usage ratio
- peak hour
- 24-hour typical-day curve

The clustering pipeline uses:

```text
behaviour features + PCA representation of daily curves
-> standardisation
-> K-means with k = 2..6
```

Current outputs:

- [household_behaviour_features.csv](D:/semantic-water-demand-forecasting/outputs/tables/household_behaviour_features.csv)
- [consumer_profiles.csv](D:/semantic-water-demand-forecasting/outputs/tables/consumer_profiles.csv)
- [cluster_selection_metrics.csv](D:/semantic-water-demand-forecasting/outputs/metrics/cluster_selection_metrics.csv)

## Ontology and Semantic Features

The repository includes a lightweight consumer-profile ontology aligned conceptually with SOSA and SAREF4WATR. It models:

- `Household`
- `ConsumerProfile`
- `ConsumerType`
- `BehaviouralFeature`
- `ConsumptionPattern`
- `ContextFactor`
- `WaterMeter`
- `ConsumptionObservation`
- `Forecast`

Key ontology outputs:

- [consumer_profile.owl](D:/semantic-water-demand-forecasting/ontology/consumer_profile.owl)
- [household_instances.ttl](D:/semantic-water-demand-forecasting/ontology/household_instances.ttl)
- [example_queries.sparql](D:/semantic-water-demand-forecasting/ontology/example_queries.sparql)
- [semantic_profile_features.csv](D:/semantic-water-demand-forecasting/outputs/tables/semantic_profile_features.csv)

Forecasting code reads semantic profile information from the exported semantic feature table, which is generated from the ontology rather than directly reusing clustering source files.

## Forecasting Setup

The forecasting task is:

```text
predict the next hour of household water demand from the previous 24 hours
```

Three experiment groups are implemented:

1. `seasonal_naive`: `y(t) = y(t-24)`
2. `baseline_ml`: dynamic lag and time features only
3. `profile_driven_ml`: the same model plus semantic profile features

The machine-learning predictor is `HistGradientBoostingRegressor`, and both ML experiments use the same time split and model-selection logic so that the only meaningful difference is whether profile information is included.

Current outputs:

- [forecast_supervised_dataset.csv](D:/semantic-water-demand-forecasting/outputs/tables/forecast_supervised_dataset.csv)
- [forecast_predictions.csv](D:/semantic-water-demand-forecasting/outputs/tables/forecast_predictions.csv)
- [overall_metrics.csv](D:/semantic-water-demand-forecasting/outputs/metrics/overall_metrics.csv)
- [metrics_by_consumer_type.csv](D:/semantic-water-demand-forecasting/outputs/metrics/metrics_by_consumer_type.csv)

## Time Splitting and Leakage Control

Each household is split chronologically:

- first 70%: train
- middle 15%: validation
- last 15%: test

The project avoids temporal leakage by ensuring that:

- behaviour profiles are fit on training data only;
- semantic features are exported from training-derived profiles;
- forecasting samples use only past lags and rolling windows;
- no random shuffling is used in time-series evaluation.

## Installation

Recommended environment: Python `3.12+`

Install dependencies:

```bash
pip install -r requirements.txt
```

## One-Command Reproduction

Run the full pipeline with:

```bash
python scripts/run_pipeline.py --config configs/default.yaml
```

This command runs:

1. data preparation
2. consumer profiling
3. ontology generation
4. semantic feature export
5. forecasting and evaluation

Run tests with:

```bash
pytest -q
```

## Project Structure

Main entry points:

- [01_prepare_data.py](D:/semantic-water-demand-forecasting/scripts/01_prepare_data.py)
- [02_build_profiles.py](D:/semantic-water-demand-forecasting/scripts/02_build_profiles.py)
- [03_build_ontology.py](D:/semantic-water-demand-forecasting/scripts/03_build_ontology.py)
- [04_export_semantic_features.py](D:/semantic-water-demand-forecasting/scripts/04_export_semantic_features.py)
- [05_train_and_evaluate.py](D:/semantic-water-demand-forecasting/scripts/05_train_and_evaluate.py)
- [run_pipeline.py](D:/semantic-water-demand-forecasting/scripts/run_pipeline.py)

## Limitations

- The current demo uses one region only (`Tegna`).
- Static household attributes are sparse for many households.
- No weather or exogenous context is added, by design.
- Profile labels are descriptive summaries, not ground-truth behavioural classes.
- The project reports model outcomes as observed results rather than assuming profile information must improve prediction.

## Reproducibility Notes

- Random seeds are fixed in configuration.
- Raw data are not committed to Git.
- Pipeline metadata are saved to `outputs/metrics/run_metadata.json`.
- Intermediate outputs are preserved so each stage remains traceable.
