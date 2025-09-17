"""
LLM Classifier Bench API module.

This module provides the core API components for programmatic access
to the benchmarking functionality.
"""

from .benchmark import Benchmark, sentiment_benchmark, spam_benchmark, topic_benchmark
from .results import Results, ModelResult
from .quick_compare import compare_models, quick_benchmark
from .utils import (
    list_models,
    list_datasets,
    estimate_cost,
    check_credentials,
    get_model_info,
    get_dataset_info,
    suggest_models_for_budget,
    get_popular_model_combinations
)

__all__ = [
    "Benchmark",
    "Results",
    "ModelResult",
    "compare_models",
    "quick_benchmark",
    "sentiment_benchmark",
    "spam_benchmark",
    "topic_benchmark",
    "list_models",
    "list_datasets",
    "estimate_cost",
    "check_credentials",
    "get_model_info",
    "get_dataset_info",
    "suggest_models_for_budget",
    "get_popular_model_combinations"
]