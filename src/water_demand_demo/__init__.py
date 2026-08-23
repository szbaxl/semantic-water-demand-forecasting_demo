"""Water-demand demo package."""

from .data import prepare_milestone1_data, prepare_milestone2_profiles
from .forecasting import prepare_milestone4_forecasting
from .ontology import (
    export_semantic_profile_features,
    prepare_milestone3_ontology,
)

__all__ = [
    "prepare_milestone1_data",
    "prepare_milestone2_profiles",
    "prepare_milestone3_ontology",
    "export_semantic_profile_features",
    "prepare_milestone4_forecasting",
]
