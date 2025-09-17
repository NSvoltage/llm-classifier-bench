"""
Utility functions for the Python API.
"""
from typing import List, Dict, Any, Optional
import os


def list_models() -> Dict[str, List[str]]:
    """
    List available models by provider.

    Returns:
        Dictionary mapping provider names to lists of model identifiers
    """
    return {
        "OpenAI": [
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-3.5-turbo",
            "gpt-4-turbo"
        ],
        "Anthropic": [
            "claude-3-5-haiku-20241022",
            "claude-3-5-sonnet-20241022",
            "claude-3-haiku-20240307",
            "claude-3-sonnet-20240229",
            "claude-3-opus-20240229"
        ],
        "AWS Bedrock": [
            "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
            "bedrock/anthropic.claude-3-sonnet-20240229-v1:0",
            "bedrock/anthropic.claude-3-opus-20240229-v1:0",
            "bedrock/anthropic.claude-3-5-haiku-20241022-v1:0",
            "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0"
        ],
        "OpenRouter": [
            "openrouter/meta-llama/llama-3.1-8b-instruct",
            "openrouter/meta-llama/llama-3.1-70b-instruct",
            "openrouter/anthropic/claude-3.5-sonnet",
            "openrouter/google/gemini-pro-1.5",
            "openrouter/mistralai/mistral-7b-instruct"
        ],
        "Together AI": [
            "together_ai/Qwen/Qwen2.5-7B-Instruct",
            "together_ai/meta-llama/Llama-3-8b-chat-hf",
            "together_ai/meta-llama/Llama-3-70b-chat-hf",
            "together_ai/mistralai/Mistral-7B-Instruct-v0.1"
        ],
        "Local/Ollama": [
            "ollama/llama3.1:8b",
            "ollama/llama3.1:70b",
            "ollama/qwen2.5:7b",
            "ollama/mistral:7b"
        ]
    }


def list_datasets() -> Dict[str, Dict[str, Any]]:
    """
    List available datasets with metadata.

    Returns:
        Dictionary mapping dataset IDs to metadata
    """
    return {
        "imdb": {
            "name": "IMDB Movie Reviews",
            "task": "sentiment",
            "size": 50000,
            "labels": ["positive", "negative"],
            "description": "Movie review sentiment classification"
        },
        "ag_news": {
            "name": "AG News",
            "task": "topic",
            "size": 120000,
            "labels": ["world", "sports", "business", "sci_tech"],
            "description": "News article topic classification"
        },
        "sms_spam": {
            "name": "SMS Spam Collection",
            "task": "spam",
            "size": 5574,
            "labels": ["spam", "ham"],
            "description": "SMS spam detection"
        },
        "20newsgroups": {
            "name": "20 Newsgroups",
            "task": "topic",
            "size": 20000,
            "labels": [
                "alt.atheism", "comp.graphics", "comp.os.ms-windows.misc",
                "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware",
                "comp.windows.x", "misc.forsale", "rec.autos",
                "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey",
                "sci.crypt", "sci.electronics", "sci.med", "sci.space",
                "soc.religion.christian", "talk.politics.guns",
                "talk.politics.mideast", "talk.politics.misc", "talk.religion.misc"
            ],
            "description": "Newsgroup topic classification"
        }
    }


def estimate_cost(
    models: List[str],
    dataset: str = "imdb",
    sample_size: int = 100
) -> Dict[str, Any]:
    """
    Estimate costs for a benchmark run.

    Args:
        models: List of model identifiers
        dataset: Dataset to use
        sample_size: Number of examples to process

    Returns:
        Dictionary with cost estimates by model and total
    """
    from core.simplified_engine import estimate_run_cost
    from core.unified_config import BenchmarkConfig

    # Create temporary config for estimation
    config = BenchmarkConfig(
        models=models,
        dataset=dataset,
        sample_size=sample_size
    )

    total_cost = estimate_run_cost(config, sample_size)

    # Rough per-model breakdown
    cost_per_model = total_cost / len(models) if models else 0.0

    return {
        "total_cost": total_cost,
        "cost_per_model": {model: cost_per_model for model in models},
        "cost_per_example": total_cost / sample_size if sample_size > 0 else 0.0,
        "sample_size": sample_size,
        "models": len(models)
    }


def check_credentials() -> Dict[str, bool]:
    """
    Check which API credentials are available.

    Returns:
        Dictionary mapping provider names to availability status
    """
    return {
        "OpenAI": bool(os.getenv("OPENAI_API_KEY")),
        "Anthropic": bool(os.getenv("ANTHROPIC_API_KEY")),
        "AWS Bedrock": bool(os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY")),
        "OpenRouter": bool(os.getenv("OPENROUTER_API_KEY")),
        "Together AI": bool(os.getenv("TOGETHER_API_KEY")),
        "Local/Ollama": True  # Assume available if Ollama is running
    }


def get_model_info(model_identifier: str) -> Optional[Dict[str, Any]]:
    """
    Get information about a specific model.

    Args:
        model_identifier: Model identifier (e.g., "gpt-4o-mini")

    Returns:
        Dictionary with model information or None if not found
    """
    all_models = list_models()

    for provider, models in all_models.items():
        if model_identifier in models:
            return {
                "identifier": model_identifier,
                "provider": provider,
                "available": check_credentials()[provider]
            }

    # Check if it's a valid LiteLLM identifier we don't know about
    return {
        "identifier": model_identifier,
        "provider": "Unknown",
        "available": None,
        "note": "This may be a valid LiteLLM model identifier not in our database"
    }


def get_dataset_info(dataset_id: str) -> Optional[Dict[str, Any]]:
    """
    Get information about a specific dataset.

    Args:
        dataset_id: Dataset identifier (e.g., "imdb")

    Returns:
        Dictionary with dataset information or None if not found
    """
    datasets = list_datasets()
    return datasets.get(dataset_id)


def suggest_models_for_budget(budget_usd: float, sample_size: int = 100) -> List[str]:
    """
    Suggest cost-effective models within a budget.

    Args:
        budget_usd: Maximum budget in USD
        sample_size: Number of examples to process

    Returns:
        List of recommended model identifiers
    """
    # Cost estimates (rough, based on typical pricing)
    model_costs = {
        "gpt-4o-mini": 0.0002,  # per 1K tokens
        "claude-3-5-haiku-20241022": 0.0003,
        "gpt-3.5-turbo": 0.0005,
        "claude-3-haiku-20240307": 0.0003,
        "openrouter/meta-llama/llama-3.1-8b-instruct": 0.0001,
        "together_ai/Qwen/Qwen2.5-7B-Instruct": 0.0002,
        "ollama/llama3.1:8b": 0.0,  # Free local model
    }

    # Estimate tokens per example (rough)
    tokens_per_example = 250  # 200 input + 50 output

    suggestions = []
    for model, cost_per_1k_tokens in model_costs.items():
        estimated_cost = (sample_size * tokens_per_example / 1000) * cost_per_1k_tokens
        if estimated_cost <= budget_usd:
            suggestions.append({
                "model": model,
                "estimated_cost": estimated_cost,
                "cost_per_example": estimated_cost / sample_size if sample_size > 0 else 0
            })

    # Sort by cost efficiency (lowest cost first)
    suggestions.sort(key=lambda x: x["estimated_cost"])

    return [s["model"] for s in suggestions[:5]]  # Top 5 suggestions


def get_popular_model_combinations() -> Dict[str, List[str]]:
    """
    Get popular model combinations for different use cases.

    Returns:
        Dictionary mapping use case names to model lists
    """
    return {
        "budget_friendly": [
            "gpt-4o-mini",
            "claude-3-5-haiku-20241022",
            "openrouter/meta-llama/llama-3.1-8b-instruct"
        ],
        "high_performance": [
            "gpt-4o",
            "claude-3-5-sonnet-20241022",
            "openrouter/anthropic/claude-3.5-sonnet"
        ],
        "cost_vs_performance": [
            "gpt-4o-mini",
            "claude-3-5-sonnet-20241022",
            "gpt-3.5-turbo"
        ],
        "local_models": [
            "ollama/llama3.1:8b",
            "ollama/qwen2.5:7b",
            "ollama/mistral:7b"
        ],
        "enterprise_ready": [
            "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
            "bedrock/anthropic.claude-3-sonnet-20240229-v1:0",
            "gpt-4o-mini"
        ]
    }