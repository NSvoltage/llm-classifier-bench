"""
Unified configuration system for LLM benchmarks.
Replaces the complex multi-file YAML system with a single, simple config.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import yaml
from pathlib import Path

@dataclass
class BenchmarkConfig:
    """Single configuration for an entire benchmark run."""

    # Core benchmark settings
    name: str = "benchmark"
    description: str = ""

    # Models to test (can be single model or list for comparison)
    models: List[str] = field(default_factory=lambda: ["gpt-4o-mini"])
    model_config: Dict[str, Any] = field(default_factory=lambda: {
        "temperature": 0.0,
        "max_tokens": 512,  # Sufficient for complete JSON responses with evidence
        "system_prompt": "You are a helpful assistant that classifies text. Always respond with valid JSON."
    })

    # Dataset configuration
    dataset: str = "imdb"
    split: str = "test"
    sample_size: Optional[int] = 100

    # Task configuration
    task: str = "sentiment"
    labels: List[str] = field(default_factory=lambda: ["positive", "negative"])
    label_definitions: Dict[str, str] = field(default_factory=lambda: {
        "positive": "Expressing positive emotions, satisfaction, or approval.",
        "negative": "Expressing negative emotions, dissatisfaction, or criticism."
    })

    # Prompt configuration
    prompt_template: str = "prompts/base.jinja"
    fewshot_examples: Optional[List[Dict]] = None

    # Cost and performance settings
    budget_limit: Optional[float] = None  # USD limit
    batch_size: int = 16
    timeout_seconds: int = 60

    # Output settings
    output_dir: str = "./runs"
    seed: int = 13

    @classmethod
    def from_yaml(cls, config_path: str) -> "BenchmarkConfig":
        """Load configuration from YAML file."""
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, output_path: str):
        """Save configuration to YAML file."""
        data = {
            "name": self.name,
            "description": self.description,
            "models": self.models,
            "model_config": self.model_config,
            "dataset": self.dataset,
            "split": self.split,
            "sample_size": self.sample_size,
            "task": self.task,
            "labels": self.labels,
            "label_definitions": self.label_definitions,
            "prompt_template": self.prompt_template,
            "fewshot_examples": self.fewshot_examples,
            "budget_limit": self.budget_limit,
            "batch_size": self.batch_size,
            "timeout_seconds": self.timeout_seconds,
            "output_dir": self.output_dir,
            "seed": self.seed
        }

        with open(output_path, "w") as f:
            yaml.dump(data, f, indent=2, default_flow_style=False)

    def validate(self) -> List[str]:
        """Validate configuration and return list of errors."""
        errors = []

        if not self.models:
            errors.append("At least one model must be specified")

        if not self.dataset:
            errors.append("Dataset must be specified")

        if not self.labels:
            errors.append("Labels must be specified for the task")

        if self.budget_limit and self.budget_limit <= 0:
            errors.append("Budget limit must be positive")

        if self.sample_size and self.sample_size <= 0:
            errors.append("Sample size must be positive")

        return errors

def create_example_configs():
    """Create example configurations for common use cases."""

    # Simple sentiment analysis
    sentiment_config = BenchmarkConfig(
        name="sentiment_analysis",
        description="Compare models on IMDB movie review sentiment",
        models=["gpt-4o-mini", "claude-3-5-haiku-20241022"],
        dataset="imdb",
        sample_size=50,
        task="sentiment",
        budget_limit=2.0
    )

    # Spam detection
    spam_config = BenchmarkConfig(
        name="spam_detection",
        description="SMS spam classification benchmark",
        models=["gpt-4o-mini", "openrouter/meta-llama/llama-3.1-8b-instruct"],
        dataset="sms_spam",
        sample_size=100,
        task="spam",
        labels=["spam", "ham"],
        label_definitions={
            "spam": "Unsolicited or deceptive promotional content",
            "ham": "Legitimate personal or transactional message"
        },
        budget_limit=1.0
    )

    # News topic classification
    news_config = BenchmarkConfig(
        name="news_classification",
        description="AG News topic classification",
        models=["gpt-4o-mini"],
        dataset="ag_news",
        sample_size=25,  # Smaller for 4-class task
        task="topic",
        labels=["world", "sports", "business", "sci_tech"],
        label_definitions={
            "world": "International news and global affairs",
            "sports": "Sports news and athletic competitions",
            "business": "Business, finance, and economy",
            "sci_tech": "Science and technology news"
        },
        budget_limit=1.0
    )

    # Cost-optimized comparison
    cost_optimized_config = BenchmarkConfig(
        name="cost_optimized",
        description="Compare cheap models for high-volume use",
        models=[
            "openrouter/meta-llama/llama-3.1-8b-instruct",
            "together_ai/Qwen/Qwen2.5-7B-Instruct",
            "gpt-4o-mini"
        ],
        dataset="imdb",
        sample_size=200,  # Larger sample since models are cheap
        task="sentiment",
        budget_limit=0.50  # Very tight budget
    )

    return {
        "sentiment": sentiment_config,
        "spam": spam_config,
        "news": news_config,
        "cost_optimized": cost_optimized_config
    }