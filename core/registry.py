"""
Simplified registry using only LiteLLM for model access.
"""
from typing import Optional, Dict, Any

# Simplified dataset registry
DATASETS = {
    # Built-in synthetic dataset for testing
    "synthetic": "adapters.datasets.dummy_synthetic.adapter:Adapter",

    # Hugging Face datasets - streamlined names
    "imdb": "adapters.datasets.huggingface_adapter:IMDBAdapter",
    "ag_news": "adapters.datasets.huggingface_adapter:AGNewsAdapter",
    "sms_spam": "adapters.datasets.huggingface_adapter:SMS_SpamAdapter",
    "enron_spam": "adapters.datasets.huggingface_adapter:EnronSpamAdapter",
    "20newsgroups": "adapters.datasets.huggingface_adapter:TwentyNewsgroupsAdapter",
}

def get_dataset(dataset_name: str, sample_size: Optional[int] = None):
    """Load a dataset by name with optional sampling."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATASETS.keys())}")

    # Dynamic import to avoid dependency issues
    from importlib import import_module
    module_path, class_name = DATASETS[dataset_name].split(":")
    module = import_module(module_path)
    adapter_class = getattr(module, class_name)

    # Create adapter with sampling if supported
    if dataset_name != "synthetic" and sample_size is not None:
        return adapter_class(sample_size=sample_size)
    else:
        return adapter_class()

def get_model(model_name: str, **config):
    """
    Get a model using LiteLLM unified interface.

    Args:
        model_name: Any LiteLLM-supported model name:
            - "gpt-4o-mini", "gpt-4o" (OpenAI)
            - "claude-3-5-haiku-20241022" (Anthropic)
            - "bedrock/anthropic.claude-3-haiku-20240307-v1:0" (Bedrock)
            - "openrouter/meta-llama/llama-3.1-8b-instruct" (OpenRouter)
            - "together_ai/Qwen/Qwen2.5-7B-Instruct" (Together AI)
        **config: Model configuration (temperature, max_tokens, etc.)

    Returns:
        UnifiedModel instance that works with any LiteLLM-supported model
    """
    from adapters.models.unified_model import UnifiedModel
    return UnifiedModel(model_name=model_name, **config)