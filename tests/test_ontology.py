from __future__ import annotations

from pathlib import Path

import pandas as pd
from rdflib import Graph

from water_demand_demo.ontology import export_semantic_profile_features, prepare_milestone3_ontology


CONFIG_PATH = Path("configs/default.yaml")


def test_every_profiled_household_is_exported_to_ontology() -> None:
    outputs = prepare_milestone3_ontology(CONFIG_PATH)
    graph = Graph()
    graph.parse(outputs.instance_path)
    profiles = pd.read_csv("outputs/tables/consumer_profiles.csv")
    household_count = profiles["smart_meter_id"].nunique()
    query = """
    PREFIX demo: <https://example.org/water-demand-demo/>
    SELECT (COUNT(DISTINCT ?household) AS ?count)
    WHERE {
      ?household a demo:Household ;
                 demo:hasProfile ?profile .
    }
    """
    count = next(iter(graph.query(query)))[0].toPython()
    assert count == household_count


def test_semantic_feature_export_contains_join_key_and_profile_fields() -> None:
    prepare_milestone3_ontology(CONFIG_PATH)
    outputs = export_semantic_profile_features(CONFIG_PATH)
    frame = pd.read_csv(outputs.semantic_feature_path)
    required = {"smart_meter_id", "profile_id", "profile_name", "mean_hourly_demand", "peak_hour"}
    assert required.issubset(frame.columns)
    assert frame["smart_meter_id"].is_unique
