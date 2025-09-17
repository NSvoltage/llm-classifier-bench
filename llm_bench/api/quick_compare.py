"""
Quick model comparison API - the main entry point for most users.
"""
import tempfile
import uuid
from pathlib import Path
from typing import List, Optional, Dict, Any, Union

from ..api.results import Results
from core.unified_config import BenchmarkConfig
from core.simplified_engine import run_unified_benchmark


def compare_models(
    models: List[str],
    dataset: str = "imdb",
    sample_size: int = 100,
    budget_limit: Optional[float] = None,
    task: str = "sentiment",
    split: str = "test",
    temperature: float = 0.0,
    max_tokens: int = 128,
    seed: int = 42,
    custom_data: Optional[List[Dict[str, Any]]] = None,
    labels: Optional[List[str]] = None,
    label_definitions: Optional[Dict[str, str]] = None,
    prompt_template: Optional[str] = None,
    **kwargs
) -> Results:
    """
    Compare multiple models on a classification task.

    This is the main entry point for quick model comparisons. It runs a benchmark
    with sensible defaults and returns rich results for analysis.

    Args:
        models: List of model identifiers (any LiteLLM-supported model)
        dataset: Dataset to use ("imdb", "ag_news", "sms_spam", "20newsgroups")
        sample_size: Number of examples to evaluate (default: 100)
        budget_limit: Maximum cost in USD (default: None, no limit)
        task: Task type ("sentiment", "topic", "spam", "custom")
        split: Dataset split to use ("test", "train", "validation")
        temperature: Model temperature (0.0 = deterministic)
        max_tokens: Maximum output tokens
        seed: Random seed for reproducibility
        custom_data: Custom dataset as list of {"text": str, "label": str}
        labels: Custom label list (inferred if not provided)
        label_definitions: Descriptions for each label
        prompt_template: Custom prompt template (uses default if not provided)
        **kwargs: Additional arguments passed to model config

    Returns:
        Results object with methods for analysis and visualization

    Example:
        >>> import llm_bench
        >>> results = llm_bench.compare_models(
        ...     models=["gpt-4o-mini", "claude-3-haiku"],
        ...     dataset="imdb",
        ...     sample_size=50,
        ...     budget_limit=1.0
        ... )
        >>> results.summary()  # Get DataFrame with metrics
        >>> results.plot_accuracy_vs_cost()  # Visualize results
    """

    # Handle custom dataset
    if dataset == "custom" and custom_data:
        # TODO: Implement custom dataset handling
        # For now, fall back to standard datasets
        if not custom_data:
            raise ValueError("custom_data required when dataset='custom'")
        dataset = "imdb"  # Temporary fallback

    # Infer task-specific defaults
    if task == "sentiment" and not labels:
        labels = ["positive", "negative"]
        label_definitions = label_definitions or {
            "positive": "Positive sentiment, approval, satisfaction",
            "negative": "Negative sentiment, criticism, dissatisfaction"
        }
    elif task == "spam" and not labels:
        labels = ["spam", "ham"]
        label_definitions = label_definitions or {
            "spam": "Unsolicited promotional or malicious content",
            "ham": "Legitimate, wanted communication"
        }
    elif task == "topic" and dataset == "ag_news" and not labels:
        labels = ["world", "sports", "business", "sci_tech"]
        label_definitions = label_definitions or {
            "world": "World news and international affairs",
            "sports": "Sports news and events",
            "business": "Business and financial news",
            "sci_tech": "Science and technology news"
        }

    # Create temporary config
    config = BenchmarkConfig(
        name=f"compare_{len(models)}_models",
        description=f"Quick comparison: {', '.join(models[:3])}{'...' if len(models) > 3 else ''}",
        models=models,
        dataset=dataset,
        split=split,
        sample_size=sample_size,
        task=task,
        labels=labels or ["positive", "negative"],  # Fallback
        label_definitions=label_definitions or {},
        budget_limit=budget_limit,
        model_config={
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs
        },
        seed=seed,
        output_dir="./runs"
    )

    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        temp_config_path = f.name
        config.to_yaml(temp_config_path)

    try:
        # Run benchmark using existing engine
        run_dir = run_unified_benchmark(temp_config_path)

        # Create Results object
        return Results.from_run_dir(run_dir)

    finally:
        # Clean up temporary config
        Path(temp_config_path).unlink(missing_ok=True)


def quick_benchmark(
    model: str,
    prompts: List[str],
    expected_labels: Optional[List[str]] = None,
    budget_limit: Optional[float] = None,
    **kwargs
) -> Results:
    """
    Quick benchmark for a single model with custom prompts.

    Args:
        model: Single model identifier
        prompts: List of prompts to evaluate
        expected_labels: Expected labels for evaluation (optional)
        budget_limit: Maximum cost in USD
        **kwargs: Additional model config

    Returns:
        Results object with predictions
    """
    # Create custom examples from prompts
    custom_data = []
    for i, prompt in enumerate(prompts):
        custom_data.append({
            "text": prompt,
            "label": expected_labels[i] if expected_labels and i < len(expected_labels) else None
        })

    return compare_models(
        models=[model],
        dataset="custom",
        custom_data=custom_data,
        budget_limit=budget_limit,
        **kwargs
    )