"""
LLM Classifier Bench - Python API

A minimal, cost-effective benchmarking harness for LLM classification tasks.
Provides unified access to 100+ models via LiteLLM with built-in cost protection.

Example usage:
    import llm_bench

    # Quick model comparison
    results = llm_bench.compare_models(
        models=["gpt-4o-mini", "claude-3-haiku"],
        dataset="imdb",
        sample_size=100,
        budget_limit=2.0
    )

    # Custom benchmark
    bench = llm_bench.Benchmark()
    bench.add_prompt("Classify this text: {text}")
    results = bench.run(models=["gpt-4o-mini"], dataset="imdb")

    # Rich results analysis
    results.summary()  # DataFrame with metrics
    results.plot_accuracy_vs_cost()  # Visualization
    results.export("report.html")  # Interactive report
"""

from .api.benchmark import Benchmark
from .api.results import Results
from .api.quick_compare import compare_models
from .api.utils import (
    list_models,
    list_datasets,
    estimate_cost,
    check_credentials,
    get_model_info,
    get_dataset_info,
    suggest_models_for_budget,
    get_popular_model_combinations
)

# Jupyter integration (optional)
try:
    from .jupyter import (
        display_model_comparison_table,
        display_cost_breakdown,
        create_quick_comparison_widget,
        JupyterProgressTracker
    )
    _jupyter_available = True
except ImportError:
    _jupyter_available = False

# Public API
__all__ = [
    "compare_models",
    "Benchmark",
    "Results",
    "list_models",
    "list_datasets",
    "estimate_cost",
    "check_credentials",
    "get_model_info",
    "get_dataset_info",
    "suggest_models_for_budget",
    "get_popular_model_combinations"
]

# Add Jupyter functions to public API if available
if _jupyter_available:
    __all__.extend([
        "display_model_comparison_table",
        "display_cost_breakdown",
        "create_quick_comparison_widget",
        "JupyterProgressTracker"
    ])

__version__ = "0.1.0"

# Quick access functions
def quick_sentiment(models, text_samples, budget_limit=None):
    """Quick sentiment classification for a few text samples."""
    return compare_models(
        models=models,
        dataset="custom",
        custom_data=text_samples,
        task="sentiment",
        budget_limit=budget_limit
    )

def quick_spam(models, text_samples, budget_limit=None):
    """Quick spam classification for a few text samples."""
    return compare_models(
        models=models,
        dataset="custom",
        custom_data=text_samples,
        task="spam",
        budget_limit=budget_limit
    )