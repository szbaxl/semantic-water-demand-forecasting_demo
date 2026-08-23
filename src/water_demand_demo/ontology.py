from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rdflib import Graph, Literal, Namespace, RDF, RDFS
from rdflib.namespace import OWL, XSD

from .data import load_config


@dataclass
class OntologyOutputs:
    ontology_path: Path
    instance_path: Path
    query_path: Path
    readme_path: Path
    household_count: int


@dataclass
class SemanticFeatureOutputs:
    semantic_feature_path: Path
    household_count: int
    feature_column_count: int


SAREF = Namespace("https://saref.etsi.org/core/")
SAREF4WATR = Namespace("https://saref.etsi.org/saref4watr/")
SOSA = Namespace("http://www.w3.org/ns/sosa/")


def _resolve_project_path(config: dict, path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(config["_meta"]["project_root"]) / candidate


def _ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _safe_token(value: object) -> str:
    text = str(value).strip().replace(" ", "_")
    cleaned = "".join(character if character.isalnum() or character in {"_", "-"} else "_" for character in text)
    return cleaned or "unknown"


def _bind_namespaces(graph: Graph, demo: Namespace) -> None:
    graph.bind("demo", demo)
    graph.bind("owl", OWL)
    graph.bind("rdfs", RDFS)
    graph.bind("sosa", SOSA)
    graph.bind("saref", SAREF)
    graph.bind("s4watr", SAREF4WATR)


def _add_schema(graph: Graph, demo: Namespace) -> None:
    classes = {
        "Household": None,
        "ConsumerProfile": None,
        "ConsumerType": None,
        "BehaviouralFeature": None,
        "ConsumptionPattern": None,
        "ContextFactor": None,
        "WaterMeter": SAREF.Device,
        "ConsumptionObservation": SOSA.Observation,
        "Forecast": None,
    }
    for class_name, parent in classes.items():
        class_uri = demo[class_name]
        graph.add((class_uri, RDF.type, OWL.Class))
        graph.add((class_uri, RDFS.label, Literal(class_name)))
        if parent is not None:
            graph.add((class_uri, RDFS.subClassOf, parent))

    property_map = {
        "hasProfile": ("Household", "ConsumerProfile"),
        "belongsToConsumerType": ("ConsumerProfile", "ConsumerType"),
        "hasBehaviouralFeature": ("ConsumerProfile", "BehaviouralFeature"),
        "hasContextFactor": ("Household", "ContextFactor"),
        "hasWaterMeter": ("Household", "WaterMeter"),
        "madeObservation": ("WaterMeter", "ConsumptionObservation"),
        "observedForHousehold": ("ConsumptionObservation", "Household"),
        "hasTypicalPattern": ("ConsumerProfile", "ConsumptionPattern"),
        "hasFeatureValue": ("BehaviouralFeature", None),
        "hasFeatureName": ("BehaviouralFeature", None),
        "hasDataResource": ("Household", None),
    }
    for property_name, (domain_name, range_name) in property_map.items():
        property_uri = demo[property_name]
        graph.add((property_uri, RDF.type, OWL.ObjectProperty if range_name else OWL.DatatypeProperty))
        if domain_name is not None:
            graph.add((property_uri, RDFS.domain, demo[domain_name]))
        if range_name is not None:
            graph.add((property_uri, RDFS.range, demo[range_name]))


def _build_example_queries() -> str:
    return """# 1. Query a household profile and consumer type
PREFIX demo: <https://example.org/water-demand-demo/>
SELECT ?household ?consumerType ?profileName ?featureName ?featureValue
WHERE {
  ?household a demo:Household ;
             demo:hasProfile ?profile .
  ?profile demo:belongsToConsumerType ?consumerType ;
           rdfs:label ?profileName ;
           demo:hasBehaviouralFeature ?feature .
  ?feature demo:hasFeatureName ?featureName ;
           demo:hasFeatureValue ?featureValue .
}

# 2. Query all households under one consumer type
PREFIX demo: <https://example.org/water-demand-demo/>
SELECT ?consumerType ?household
WHERE {
  ?household demo:hasProfile ?profile .
  ?profile demo:belongsToConsumerType ?consumerType .
}

# 3. Households with garden or irrigation and high evening use
PREFIX demo: <https://example.org/water-demand-demo/>
SELECT ?household ?featureValue
WHERE {
  ?household a demo:Household ;
             demo:hasContextFactor ?context ;
             demo:hasProfile ?profile .
  ?context demo:hasFeatureName ?contextName ;
           demo:hasFeatureValue ?contextValue .
  FILTER (?contextName IN ("household_garden", "irrigation_system") && ?contextValue > 0)
  ?profile demo:hasBehaviouralFeature ?feature .
  ?feature demo:hasFeatureName "evening_share" ;
           demo:hasFeatureValue ?featureValue .
  FILTER (?featureValue >= 0.25)
}

# 4. Export semantic features used by the forecasting model
PREFIX demo: <https://example.org/water-demand-demo/>
SELECT ?householdId ?consumerType ?profileName ?meanHourlyDemand ?peakHour ?weekendWeekdayRatio
WHERE {
  ?household a demo:Household ;
             demo:hasFeatureValue ?householdId ;
             demo:hasProfile ?profile .
  ?profile rdfs:label ?profileName ;
           demo:belongsToConsumerType ?consumerType ;
           demo:hasBehaviouralFeature ?meanFeature, ?peakFeature, ?weekendFeature .
  ?meanFeature demo:hasFeatureName "mean_hourly_demand" ;
               demo:hasFeatureValue ?meanHourlyDemand .
  ?peakFeature demo:hasFeatureName "peak_hour" ;
               demo:hasFeatureValue ?peakHour .
  ?weekendFeature demo:hasFeatureName "weekend_weekday_ratio" ;
                  demo:hasFeatureValue ?weekendWeekdayRatio .
}
"""


def prepare_milestone3_ontology(config_path: str | Path) -> OntologyOutputs:
    config = load_config(config_path)
    ontology_cfg = config["ontology"]
    reports_cfg = config["reports"]

    ontology_dir = _ensure_directory(_resolve_project_path(config, ontology_cfg["ontology_dir"]))
    ontology_path = _resolve_project_path(config, ontology_cfg["ontology_path"])
    instance_path = _resolve_project_path(config, ontology_cfg["instance_path"])
    query_path = _resolve_project_path(config, ontology_cfg["query_path"])
    readme_path = _resolve_project_path(config, ontology_cfg["ontology_readme_path"])

    profile_frame = pd.read_csv(_resolve_project_path(config, reports_cfg["consumer_profile_path"]))
    static_frame = pd.read_csv(_resolve_project_path(config, reports_cfg["household_static_path"]))
    profile_frame = profile_frame.merge(static_frame, on="smart_meter_id", how="left")

    household_frame = profile_frame.drop_duplicates(subset=["smart_meter_id"]).copy()
    household_frame = household_frame.sort_values("smart_meter_id").reset_index(drop=True)

    demo = Namespace(ontology_cfg["base_uri"])
    schema_graph = Graph()
    instance_graph = Graph()
    _bind_namespaces(schema_graph, demo)
    _bind_namespaces(instance_graph, demo)
    _add_schema(schema_graph, demo)

    profile_labels = {cluster_id: f"Profile_{index + 1}" for index, cluster_id in enumerate(sorted(household_frame["cluster_id"].unique()))}
    for cluster_id, label in profile_labels.items():
        consumer_type_uri = demo[f"consumer-type/{label}"]
        schema_graph.add((consumer_type_uri, RDF.type, demo.ConsumerType))
        schema_graph.add((consumer_type_uri, RDFS.label, Literal(label)))

    hourly_resource_path = _resolve_project_path(config, reports_cfg["hourly_demand_path"])

    behavioural_columns = [
        "mean_hourly_demand",
        "std_hourly_demand",
        "zero_demand_ratio",
        "max_hourly_demand",
        "weekend_weekday_ratio",
        "morning_share",
        "evening_share",
        "peak_hour",
    ]
    context_columns = [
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

    for record in household_frame.to_dict(orient="records"):
        household_id = int(record["smart_meter_id"])
        household_uri = demo[f"household/{household_id}"]
        profile_uri = demo[f"profile/{household_id}"]
        meter_uri = demo[f"meter/{household_id}"]
        observation_uri = demo[f"observation/{household_id}"]
        pattern_uri = demo[f"pattern/{household_id}"]
        consumer_type_uri = demo[f"consumer-type/{profile_labels[int(record['cluster_id'])]}"]

        instance_graph.add((household_uri, RDF.type, demo.Household))
        instance_graph.add((household_uri, RDFS.label, Literal(f"Household {household_id}")))
        instance_graph.add((household_uri, demo.hasFeatureValue, Literal(household_id, datatype=XSD.integer)))
        instance_graph.add((household_uri, demo.hasProfile, profile_uri))
        instance_graph.add((household_uri, demo.hasWaterMeter, meter_uri))
        instance_graph.add((household_uri, demo.hasDataResource, Literal(str(hourly_resource_path), datatype=XSD.string)))

        instance_graph.add((profile_uri, RDF.type, demo.ConsumerProfile))
        instance_graph.add((profile_uri, RDFS.label, Literal(profile_labels[int(record["cluster_id"])])))
        instance_graph.add((profile_uri, demo.belongsToConsumerType, consumer_type_uri))
        instance_graph.add((profile_uri, demo.hasTypicalPattern, pattern_uri))

        instance_graph.add((meter_uri, RDF.type, demo.WaterMeter))
        instance_graph.add((meter_uri, demo.madeObservation, observation_uri))

        instance_graph.add((observation_uri, RDF.type, demo.ConsumptionObservation))
        instance_graph.add((observation_uri, demo.observedForHousehold, household_uri))
        instance_graph.add((observation_uri, demo.hasFeatureValue, Literal(float(record["mean_hourly_demand"]), datatype=XSD.double)))

        instance_graph.add((pattern_uri, RDF.type, demo.ConsumptionPattern))
        instance_graph.add((pattern_uri, RDFS.label, Literal(str(record["profile_name"]))))

        for column in behavioural_columns:
            if pd.isna(record.get(column)):
                continue
            feature_uri = demo[f"behaviour/{household_id}/{column}"]
            instance_graph.add((feature_uri, RDF.type, demo.BehaviouralFeature))
            instance_graph.add((feature_uri, demo.hasFeatureName, Literal(column)))
            value = int(record[column]) if column == "peak_hour" else float(record[column])
            datatype = XSD.integer if column == "peak_hour" else XSD.double
            instance_graph.add((feature_uri, demo.hasFeatureValue, Literal(value, datatype=datatype)))
            instance_graph.add((profile_uri, demo.hasBehaviouralFeature, feature_uri))

        for column in context_columns:
            value = record.get(column)
            if pd.isna(value):
                continue
            context_uri = demo[f"context/{household_id}/{column}"]
            instance_graph.add((context_uri, RDF.type, demo.ContextFactor))
            instance_graph.add((context_uri, demo.hasFeatureName, Literal(column)))
            if isinstance(value, str):
                literal = Literal(value, datatype=XSD.string)
            elif float(value).is_integer():
                literal = Literal(int(value), datatype=XSD.integer)
            else:
                literal = Literal(float(value), datatype=XSD.double)
            instance_graph.add((context_uri, demo.hasFeatureValue, literal))
            instance_graph.add((household_uri, demo.hasContextFactor, context_uri))

    ontology_path.write_text(schema_graph.serialize(format="pretty-xml"), encoding="utf-8")
    instance_path.write_text(instance_graph.serialize(format="turtle"), encoding="utf-8")
    query_path.write_text(_build_example_queries(), encoding="utf-8")
    readme_path.write_text(
        "\n".join(
            [
                "# Ontology Assets",
                "",
                "This directory contains the lightweight consumer-profile ontology for the SmartH2O demo.",
                "",
                "- `consumer_profile.owl`: schema-level ontology aligned lightly with SOSA and SAREF4WATR.",
                "- `household_instances.ttl`: household, profile, consumer type, context, and representative observation instances.",
                "- `example_queries.sparql`: reusable SPARQL examples for profile lookup and semantic feature export.",
                "",
                "The full hourly time series remains in the processed Parquet outputs; the ontology stores a data-resource reference instead of every hourly observation.",
            ]
        ),
        encoding="utf-8",
    )

    return OntologyOutputs(
        ontology_path=ontology_path,
        instance_path=instance_path,
        query_path=query_path,
        readme_path=readme_path,
        household_count=len(household_frame),
    )


def export_semantic_profile_features(config_path: str | Path) -> SemanticFeatureOutputs:
    config = load_config(config_path)
    ontology_cfg = config["ontology"]
    semantic_feature_path = _resolve_project_path(config, ontology_cfg["semantic_feature_path"])
    ontology_path = _resolve_project_path(config, ontology_cfg["ontology_path"])
    instance_path = _resolve_project_path(config, ontology_cfg["instance_path"])

    graph = Graph()
    graph.parse(ontology_path.as_uri())
    graph.parse(instance_path.as_uri(), format="turtle")

    query = """
    PREFIX demo: <https://example.org/water-demand-demo/>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT ?smart_meter_id ?profile_id ?profile_name
           ?mean_hourly_demand ?std_hourly_demand ?zero_demand_ratio
           ?max_hourly_demand ?weekend_weekday_ratio ?morning_share ?evening_share
           ?peak_hour ?household_size ?household_garden ?household_pool
           ?irrigation_system ?residency_type ?number_bathrooms ?building_size
    WHERE {
      ?household a demo:Household ;
                 demo:hasFeatureValue ?smart_meter_id ;
                 demo:hasProfile ?profile .
      ?profile rdfs:label ?profile_id ;
               demo:belongsToConsumerType ?consumerType ;
               demo:hasTypicalPattern ?pattern .
      ?pattern rdfs:label ?profile_name .
      OPTIONAL {
        ?profile demo:hasBehaviouralFeature ?mean_feature .
        ?mean_feature demo:hasFeatureName "mean_hourly_demand" ;
                      demo:hasFeatureValue ?mean_hourly_demand .
      }
      OPTIONAL {
        ?profile demo:hasBehaviouralFeature ?std_feature .
        ?std_feature demo:hasFeatureName "std_hourly_demand" ;
                     demo:hasFeatureValue ?std_hourly_demand .
      }
      OPTIONAL {
        ?profile demo:hasBehaviouralFeature ?zero_feature .
        ?zero_feature demo:hasFeatureName "zero_demand_ratio" ;
                      demo:hasFeatureValue ?zero_demand_ratio .
      }
      OPTIONAL {
        ?profile demo:hasBehaviouralFeature ?max_feature .
        ?max_feature demo:hasFeatureName "max_hourly_demand" ;
                     demo:hasFeatureValue ?max_hourly_demand .
      }
      OPTIONAL {
        ?profile demo:hasBehaviouralFeature ?weekend_feature .
        ?weekend_feature demo:hasFeatureName "weekend_weekday_ratio" ;
                         demo:hasFeatureValue ?weekend_weekday_ratio .
      }
      OPTIONAL {
        ?profile demo:hasBehaviouralFeature ?morning_feature .
        ?morning_feature demo:hasFeatureName "morning_share" ;
                         demo:hasFeatureValue ?morning_share .
      }
      OPTIONAL {
        ?profile demo:hasBehaviouralFeature ?evening_feature .
        ?evening_feature demo:hasFeatureName "evening_share" ;
                         demo:hasFeatureValue ?evening_share .
      }
      OPTIONAL {
        ?profile demo:hasBehaviouralFeature ?peak_feature .
        ?peak_feature demo:hasFeatureName "peak_hour" ;
                      demo:hasFeatureValue ?peak_hour .
      }
      OPTIONAL {
        ?household demo:hasContextFactor ?size_context .
        ?size_context demo:hasFeatureName "household_size" ;
                      demo:hasFeatureValue ?household_size .
      }
      OPTIONAL {
        ?household demo:hasContextFactor ?garden_context .
        ?garden_context demo:hasFeatureName "household_garden" ;
                        demo:hasFeatureValue ?household_garden .
      }
      OPTIONAL {
        ?household demo:hasContextFactor ?pool_context .
        ?pool_context demo:hasFeatureName "household_pool" ;
                      demo:hasFeatureValue ?household_pool .
      }
      OPTIONAL {
        ?household demo:hasContextFactor ?irrigation_context .
        ?irrigation_context demo:hasFeatureName "irrigation_system" ;
                            demo:hasFeatureValue ?irrigation_system .
      }
      OPTIONAL {
        ?household demo:hasContextFactor ?residency_context .
        ?residency_context demo:hasFeatureName "residency_type" ;
                           demo:hasFeatureValue ?residency_type .
      }
      OPTIONAL {
        ?household demo:hasContextFactor ?bathroom_context .
        ?bathroom_context demo:hasFeatureName "number_bathrooms" ;
                          demo:hasFeatureValue ?number_bathrooms .
      }
      OPTIONAL {
        ?household demo:hasContextFactor ?building_context .
        ?building_context demo:hasFeatureName "building_size" ;
                          demo:hasFeatureValue ?building_size .
      }
    }
    ORDER BY ?smart_meter_id
    """
    rows = []
    for result in graph.query(query):
        rows.append({str(variable): (None if value is None else value.toPython()) for variable, value in result.asdict().items()})

    frame = pd.DataFrame(rows).sort_values("smart_meter_id").reset_index(drop=True)
    frame.to_csv(semantic_feature_path, index=False)

    return SemanticFeatureOutputs(
        semantic_feature_path=semantic_feature_path,
        household_count=int(frame["smart_meter_id"].nunique()),
        feature_column_count=int(len(frame.columns)),
    )
