# Ontology Assets

This directory contains the lightweight consumer-profile ontology for the SmartH2O demo.

- `consumer_profile.owl`: schema-level ontology aligned lightly with SOSA and SAREF4WATR.
- `household_instances.ttl`: household, profile, consumer type, context, and representative observation instances.
- `example_queries.sparql`: reusable SPARQL examples for profile lookup and semantic feature export.

The full hourly time series remains in the processed Parquet outputs; the ontology stores a data-resource reference instead of every hourly observation.