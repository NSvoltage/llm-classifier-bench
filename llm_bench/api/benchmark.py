"""
Benchmark class for custom experiments and advanced configurations.
"""
import tempfile
import uuid
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, field

from .results import Results
from core.unified_config import BenchmarkConfig
from core.simplified_engine import run_unified_benchmark


class Benchmark:
    """
    Flexible benchmark class for custom experiments.

    Provides a builder-pattern interface for configuring complex benchmarks
    with custom prompts, models, datasets, and evaluation criteria.

    Example:
        >>> bench = llm_bench.Benchmark()
        >>> bench.add_prompt("Classify sentiment: {text}")
        >>> bench.add_models(["gpt-4o-mini", "claude-3-haiku"])
        >>> bench.set_dataset("imdb", sample_size=100)
        >>> bench.set_budget_limit(2.0)
        >>> results = bench.run()
    """

    def __init__(self, name: Optional[str] = None):
        """Initialize a new benchmark."""
        self.name = name or f"benchmark_{uuid.uuid4().hex[:8]}"
        self.description = ""
        self.models = []
        self.dataset = "imdb"
        self.split = "test"
        self.sample_size = 100
        self.task = "sentiment"
        self.labels = None
        self.label_definitions = {}
        self.prompt_template = None
        self.custom_data = None
        self.budget_limit = None
        self.model_config = {
            "temperature": 0.0,
            "max_tokens": 128
        }
        self.seed = 42
        self.output_dir = "./runs"
        self._custom_prompts = []

    def add_models(self, models: Union[str, List[str]]) -> 'Benchmark':
        """Add models to benchmark."""
        if isinstance(models, str):
            models = [models]
        self.models.extend(models)
        return self

    def add_model(self, model: str) -> 'Benchmark':
        """Add a single model to benchmark."""
        return self.add_models([model])

    def set_dataset(
        self,
        dataset: str,
        split: str = "test",
        sample_size: Optional[int] = None
    ) -> 'Benchmark':
        """Set the dataset configuration."""
        self.dataset = dataset
        self.split = split
        if sample_size is not None:
            self.sample_size = sample_size
        return self

    def set_custom_data(
        self,
        data: List[Dict[str, Any]],
        task: str = "custom"
    ) -> 'Benchmark':
        """Set custom dataset from list of examples."""
        self.custom_data = data
        self.dataset = "custom"
        self.task = task
        self.sample_size = len(data)

        # Auto-infer labels if not set
        if not self.labels and data:
            unique_labels = set()
            for example in data:
                if "label" in example and example["label"]:
                    unique_labels.add(example["label"])
            if unique_labels:
                self.labels = sorted(list(unique_labels))

        return self

    def set_task(
        self,
        task: str,
        labels: Optional[List[str]] = None,
        label_definitions: Optional[Dict[str, str]] = None
    ) -> 'Benchmark':
        """Set task configuration with labels and definitions."""
        self.task = task
        if labels:
            self.labels = labels
        if label_definitions:
            self.label_definitions = label_definitions

        # Apply task-specific defaults
        if task == "sentiment" and not labels:
            self.labels = ["positive", "negative"]
            self.label_definitions = self.label_definitions or {
                "positive": "Positive sentiment, approval, satisfaction",
                "negative": "Negative sentiment, criticism, dissatisfaction"
            }
        elif task == "spam" and not labels:
            self.labels = ["spam", "ham"]
            self.label_definitions = self.label_definitions or {
                "spam": "Unsolicited promotional or malicious content",
                "ham": "Legitimate, wanted communication"
            }

        return self

    def add_prompt(self, template: str) -> 'Benchmark':
        """Add a custom prompt template."""
        self._custom_prompts.append(template)
        self.prompt_template = template  # Use the latest one
        return self

    def set_prompt_template(self, template: str) -> 'Benchmark':
        """Set the prompt template."""
        self.prompt_template = template
        return self

    def set_budget_limit(self, limit: float) -> 'Benchmark':
        """Set budget limit in USD."""
        self.budget_limit = limit
        return self

    def set_model_config(self, **config) -> 'Benchmark':
        """Set model configuration parameters."""
        self.model_config.update(config)
        return self

    def set_temperature(self, temperature: float) -> 'Benchmark':
        """Set model temperature."""
        self.model_config["temperature"] = temperature
        return self

    def set_max_tokens(self, max_tokens: int) -> 'Benchmark':
        """Set maximum output tokens."""
        self.model_config["max_tokens"] = max_tokens
        return self

    def set_seed(self, seed: int) -> 'Benchmark':
        """Set random seed for reproducibility."""
        self.seed = seed
        return self

    def set_description(self, description: str) -> 'Benchmark':
        """Set benchmark description."""
        self.description = description
        return self

    def validate(self) -> List[str]:
        """Validate benchmark configuration."""
        errors = []

        if not self.models:
            errors.append("No models specified. Use add_models() or add_model().")

        if self.dataset == "custom" and not self.custom_data:
            errors.append("Custom dataset specified but no data provided. Use set_custom_data().")

        if not self.labels:
            errors.append("No labels specified. Use set_task() or provide labels.")

        if self.sample_size <= 0:
            errors.append("Sample size must be positive.")

        return errors

    def estimate_cost(self) -> float:
        """Estimate total cost for this benchmark."""
        from core.simplified_engine import estimate_run_cost

        # Create temporary config for estimation
        config = self._build_config()
        return estimate_run_cost(config, self.sample_size)

    def run(self, validate: bool = True) -> Results:
        """
        Run the benchmark and return results.

        Args:
            validate: Whether to validate configuration before running

        Returns:
            Results object with analysis capabilities

        Raises:
            ValueError: If configuration is invalid
        """
        if validate:
            errors = self.validate()
            if errors:
                raise ValueError(f"Benchmark configuration errors: {'; '.join(errors)}")

        # Build configuration
        config = self._build_config()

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

    def run_async(self):
        """Run benchmark asynchronously (placeholder for future implementation)."""
        raise NotImplementedError("Async execution not yet implemented")

    def _build_config(self) -> BenchmarkConfig:
        """Build BenchmarkConfig from current settings."""
        return BenchmarkConfig(
            name=self.name,
            description=self.description,
            models=self.models,
            dataset=self.dataset,
            split=self.split,
            sample_size=self.sample_size,
            task=self.task,
            labels=self.labels or ["positive", "negative"],  # Fallback
            label_definitions=self.label_definitions,
            prompt_template=self.prompt_template,
            budget_limit=self.budget_limit,
            model_config=self.model_config,
            seed=self.seed,
            output_dir=self.output_dir
        )

    def preview_config(self) -> Dict[str, Any]:
        """Preview the benchmark configuration."""
        config = self._build_config()
        return {
            "name": config.name,
            "models": config.models,
            "dataset": config.dataset,
            "sample_size": config.sample_size,
            "task": config.task,
            "labels": config.labels,
            "budget_limit": config.budget_limit,
            "model_config": config.model_config,
            "estimated_cost": self.estimate_cost() if self.models else 0.0
        }

    def save_config(self, filename: str) -> str:
        """Save benchmark configuration to YAML file."""
        config = self._build_config()
        config.to_yaml(filename)
        return filename

    def clone(self) -> 'Benchmark':
        """Create a copy of this benchmark."""
        new_bench = Benchmark(f"{self.name}_copy")
        new_bench.description = self.description
        new_bench.models = self.models.copy()
        new_bench.dataset = self.dataset
        new_bench.split = self.split
        new_bench.sample_size = self.sample_size
        new_bench.task = self.task
        new_bench.labels = self.labels.copy() if self.labels else None
        new_bench.label_definitions = self.label_definitions.copy()
        new_bench.prompt_template = self.prompt_template
        new_bench.custom_data = self.custom_data.copy() if self.custom_data else None
        new_bench.budget_limit = self.budget_limit
        new_bench.model_config = self.model_config.copy()
        new_bench.seed = self.seed
        new_bench.output_dir = self.output_dir
        new_bench._custom_prompts = self._custom_prompts.copy()
        return new_bench

    def __repr__(self):
        return f"Benchmark(name='{self.name}', models={len(self.models)}, dataset='{self.dataset}')"

    def _repr_html_(self):
        """Rich display for Jupyter notebooks."""
        config = self.preview_config()

        html = f"""
        <div style="border: 1px solid #ddd; padding: 15px; border-radius: 5px;">
            <h3>🔬 Benchmark Configuration</h3>
            <p><strong>Name:</strong> {config['name']}</p>
            <p><strong>Models:</strong> {', '.join(config['models']) if config['models'] else 'None specified'}</p>
            <p><strong>Dataset:</strong> {config['dataset']} ({config['sample_size']} examples)</p>
            <p><strong>Task:</strong> {config['task']} ({len(config['labels'])} labels)</p>
            <p><strong>Estimated Cost:</strong> ${config['estimated_cost']:.4f}</p>
            <div style="margin-top: 10px; padding: 10px; background-color: #f8f9fa; border-radius: 3px;">
                <strong>Ready to run?</strong> Call <code>.run()</code> to execute the benchmark.
            </div>
        </div>
        """
        return html


# Convenience functions for common benchmark types
def sentiment_benchmark(models: List[str], **kwargs) -> Benchmark:
    """Create a sentiment analysis benchmark."""
    return (Benchmark()
            .add_models(models)
            .set_task("sentiment")
            .set_dataset("imdb", **kwargs))


def spam_benchmark(models: List[str], **kwargs) -> Benchmark:
    """Create a spam detection benchmark."""
    return (Benchmark()
            .add_models(models)
            .set_task("spam")
            .set_dataset("sms_spam", **kwargs))


def topic_benchmark(models: List[str], **kwargs) -> Benchmark:
    """Create a topic classification benchmark."""
    return (Benchmark()
            .add_models(models)
            .set_task("topic")
            .set_dataset("ag_news", **kwargs))