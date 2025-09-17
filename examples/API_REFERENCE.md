# 🐍 Python API Reference

This document provides a comprehensive reference for the LLM Classifier Bench Python API.

## Quick Start

```python
import llm_bench

# Quick comparison
results = llm_bench.compare_models(
    models=["gpt-4o-mini", "claude-3-haiku"],
    dataset="imdb",
    sample_size=100
)

# Advanced benchmark
bench = llm_bench.Benchmark()
bench.add_models(["gpt-4o-mini"]).set_dataset("imdb").run()
```

## Core Functions

### `compare_models()`

**Quick model comparison - the main entry point for most users.**

```python
llm_bench.compare_models(
    models: List[str],
    dataset: str = "imdb",
    sample_size: int = 100,
    budget_limit: Optional[float] = None,
    task: str = "sentiment",
    split: str = "test",
    temperature: float = 0.0,
    max_tokens: int = 128,
    seed: int = 42,
    **kwargs
) -> Results
```

**Parameters:**
- `models`: List of model identifiers (any LiteLLM-supported model)
- `dataset`: Dataset to use ("imdb", "ag_news", "sms_spam", "20newsgroups")
- `sample_size`: Number of examples to evaluate
- `budget_limit`: Maximum cost in USD (None = no limit)
- `task`: Task type ("sentiment", "topic", "spam", "custom")
- `split`: Dataset split ("test", "train", "validation")
- `temperature`: Model temperature (0.0 = deterministic)
- `max_tokens`: Maximum output tokens
- `seed`: Random seed for reproducibility

**Returns:** `Results` object with analysis methods

**Example:**
```python
results = llm_bench.compare_models(
    models=["gpt-4o-mini", "claude-3-haiku"],
    dataset="imdb",
    sample_size=50,
    budget_limit=1.0
)
```

## Classes

### `Benchmark`

**Flexible benchmark builder for custom experiments.**

```python
bench = llm_bench.Benchmark(name="my_benchmark")
```

**Methods:**

#### Model Configuration
- `.add_models(models: List[str])` - Add models to test
- `.add_model(model: str)` - Add single model

#### Dataset Configuration
- `.set_dataset(dataset: str, split: str = "test", sample_size: int = None)`
- `.set_custom_data(data: List[Dict], task: str = "custom")`

#### Task Configuration
- `.set_task(task: str, labels: List[str] = None, label_definitions: Dict[str, str] = None)`
- `.set_prompt_template(template: str)`

#### Cost & Performance
- `.set_budget_limit(limit: float)`
- `.set_temperature(temperature: float)`
- `.set_max_tokens(max_tokens: int)`
- `.set_seed(seed: int)`

#### Execution
- `.estimate_cost() -> float`
- `.run() -> Results`
- `.validate() -> List[str]`

#### Utilities
- `.preview_config() -> Dict`
- `.save_config(filename: str)`
- `.clone() -> Benchmark`

**Example:**
```python
bench = llm_bench.Benchmark("sentiment_test") \
    .add_models(["gpt-4o-mini", "claude-3-haiku"]) \
    .set_dataset("imdb", sample_size=100) \
    .set_task("sentiment") \
    .set_budget_limit(2.0) \
    .set_temperature(0.0)

results = bench.run()
```

### `Results`

**Rich results object with analysis and visualization capabilities.**

#### Analysis Methods
- `.summary() -> pd.DataFrame` - Get metrics as DataFrame
- `.best_model(metric: str = "accuracy") -> str` - Find best model
- `.cost_analysis() -> Dict` - Detailed cost breakdown

#### Visualization
- `.plot_accuracy_vs_cost(show_labels: bool = True)` - Accuracy vs cost plot
- `.plot_metrics_comparison()` - Comprehensive dashboard

#### Export & Persistence
- `.export(filename: str, format: str = "html")` - Export to HTML/CSV/JSON
- `.save(name: str)` - Save for later loading
- `.load(name: str) -> Results` - Load saved results

**Example:**
```python
# Analysis
df = results.summary()
best = results.best_model('accuracy')
cost_info = results.cost_analysis()

# Visualization
results.plot_accuracy_vs_cost()

# Export
results.export("report.html")
results.save("experiment_1")
```

## Utility Functions

### Model & Dataset Discovery

```python
# List available models by provider
models = llm_bench.list_models()
# Returns: {"OpenAI": ["gpt-4o-mini", ...], "Anthropic": [...], ...}

# List available datasets
datasets = llm_bench.list_datasets()
# Returns: {"imdb": {"name": "IMDB Reviews", "task": "sentiment", ...}, ...}

# Get model information
info = llm_bench.get_model_info("gpt-4o-mini")
# Returns: {"identifier": "gpt-4o-mini", "provider": "OpenAI", "available": True}
```

### Cost Estimation

```python
# Estimate costs before running
estimate = llm_bench.estimate_cost(
    models=["gpt-4o-mini", "claude-3-haiku"],
    dataset="imdb",
    sample_size=100
)
# Returns: {"total_cost": 0.05, "cost_per_model": {...}, ...}

# Get budget-friendly model suggestions
suggestions = llm_bench.suggest_models_for_budget(
    budget_usd=1.0,
    sample_size=100
)
# Returns: ["gpt-4o-mini", "claude-3-haiku", ...]
```

### Credential Management

```python
# Check which credentials are available
creds = llm_bench.check_credentials()
# Returns: {"OpenAI": True, "Anthropic": False, ...}

# Get popular model combinations
combos = llm_bench.get_popular_model_combinations()
# Returns: {"budget_friendly": [...], "high_performance": [...], ...}
```

## Jupyter Integration

When using in Jupyter notebooks, objects display with rich HTML formatting:

```python
# Automatic rich display
results  # Shows formatted table with metrics

bench  # Shows configuration preview

# Enhanced display functions
llm_bench.display_model_comparison_table(results)
llm_bench.display_cost_breakdown(results)

# Interactive widget (requires ipywidgets)
llm_bench.create_quick_comparison_widget()
```

## Error Handling

The API includes robust error handling:

```python
try:
    results = llm_bench.compare_models(
        models=["invalid-model"],
        dataset="imdb"
    )
except ValueError as e:
    print(f"Configuration error: {e}")
except Exception as e:
    print(f"Benchmark failed: {e}")
```

Common errors:
- **ValueError**: Invalid configuration (missing models, invalid dataset, etc.)
- **ImportError**: Missing dependencies (LiteLLM, pandas, matplotlib)
- **ConnectionError**: Model API issues (invalid credentials, rate limits)
- **BudgetExceededError**: Cost limits reached during execution

## Configuration Examples

### Sentiment Analysis
```python
llm_bench.compare_models(
    models=["gpt-4o-mini", "claude-3-haiku"],
    dataset="imdb",
    task="sentiment",
    labels=["positive", "negative"]
)
```

### Topic Classification
```python
llm_bench.compare_models(
    models=["gpt-4o-mini"],
    dataset="ag_news",
    task="topic",
    labels=["world", "sports", "business", "sci_tech"]
)
```

### Custom Data
```python
custom_data = [
    {"text": "I love this!", "label": "positive"},
    {"text": "This is terrible", "label": "negative"}
]

bench = llm_bench.Benchmark() \
    .add_models(["gpt-4o-mini"]) \
    .set_custom_data(custom_data, task="sentiment")
```

### Custom Prompt
```python
bench = llm_bench.Benchmark() \
    .add_models(["gpt-4o-mini"]) \
    .set_dataset("imdb") \
    .set_prompt_template("""
Analyze the sentiment of this text: {text}

Respond with JSON:
{{"label": "positive/negative", "scores": {{"positive": 0.0, "negative": 0.0}}, "rationale_text": "explanation"}}
""")
```

## Installation Options

```bash
# Basic installation
pip install -e .

# With Python API features
pip install -e .[api]

# With Jupyter features
pip install -e .[jupyter]

# Everything
pip install -e .[all]
```

## Next Steps

- 📚 Try the [Quick Start Notebook](notebooks/quick_start.ipynb)
- 🔧 Run the [Basic Comparison Script](scripts/basic_comparison.py)
- 🌐 Use the CLI for automation: `llm-bench --help`
- 🎯 Integrate with your ML pipelines using the Python API