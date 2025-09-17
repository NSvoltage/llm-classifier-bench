# 🚀 LLM Classifier Bench (v0.1)

A **minimal, cost-effective** benchmarking harness for LLM classification tasks. Features unified access to 100+ models via LiteLLM, built-in cost protection, and simple one-command usage.

## ✨ Key Features

- **🔄 Unified Model Access**: 100+ models via LiteLLM - OpenAI, Anthropic, Bedrock, OpenRouter, Together AI, Local/Ollama
- **💰 Cost Protection**: Pre-run estimation, budget limits, real-time cost tracking
- **🎯 Simple Commands**: `compare`, `run`, `estimate`, `setup` - no complex configs needed
- **📊 Real Datasets**: IMDB, AG News, SMS Spam, 20 Newsgroups with smart sampling
- **🔐 Credential Management**: One-time setup, automatic validation, secure storage
- **📈 Rich Output**: Beautiful tables, progress tracking, detailed cost breakdowns

## 🚀 Quick Start

### 1. Install
```bash
git clone <repo>
cd llm-classifier-bench
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -e .[all]  # Installs all optional dependencies
```

### 2. Set up credentials (one-time)
```bash
llm-bench setup  # Interactive credential setup
```

### 3. Compare models instantly
```bash
# Quick 2-model comparison with budget protection
llm-bench compare gpt-4o-mini claude-3-haiku --dataset imdb --budget 2

# Estimate costs before running
llm-bench estimate --models gpt-4o-mini claude-3-sonnet --dataset ag_news --size 500

# Generate example configs
llm-bench examples
```

### 4. Run with configuration file
```bash
# Run from generated examples
llm-bench run examples/sentiment_comparison.yaml

# View results
llm-bench report ./runs/2024-01-15_14-30-22_abc123
```

## 📊 Available Datasets

| Dataset | ID | Task | Size | Labels |
|---------|----|----|------|---------|
| IMDB | `imdb` | Sentiment | 50K | positive, negative |
| AG News | `ag_news` | Topic | 120K | world, sports, business, sci_tech |
| SMS Spam | `sms_spam` | Spam | 5.6K | spam, ham |
| 20 Newsgroups | `20newsgroups` | Topic | 20K | 20 newsgroup categories |

All datasets support sampling with `--sample-size` or `sample_size` in YAML configs.

## 🤖 Supported Models (100+ via LiteLLM)

**Simple model identifiers work across all providers:**

| Provider | Example Models | Setup Command | Cost Range |
|----------|---------------|---------------|-------------|
| **AWS Bedrock** | `bedrock/anthropic.claude-3-haiku-20240307-v1:0` | `llm-bench setup` | $0.25-3.00/1M tokens |
| **OpenRouter** | `openrouter/meta-llama/llama-3.1-8b-instruct` | Add OPENROUTER_API_KEY | $0.06-15.00/1M tokens |
| **Together AI** | `together_ai/Qwen/Qwen2.5-7B-Instruct` | Add TOGETHER_API_KEY | $0.20-0.90/1M tokens |
| **OpenAI** | `gpt-4o-mini`, `gpt-4o`, `gpt-3.5-turbo` | Add OPENAI_API_KEY | $0.15-15.00/1M tokens |
| **Anthropic** | `claude-3-5-haiku-20241022`, `claude-3-5-sonnet-20241022` | Add ANTHROPIC_API_KEY | $0.25-15.00/1M tokens |
| **Local/Ollama** | `ollama/llama3.1:8b`, `ollama/qwen2.5:7b` | Install Ollama | Free |

**Why LiteLLM?**
- 🔄 **One interface** - same code for 100+ models
- 💰 **Auto cost tracking** - real costs, not estimates
- 🔄 **Built-in retries** - exponential backoff for rate limits
- ⚡ **Connection testing** - validates before expensive runs
- 🎯 **JSON mode** - structured outputs when supported

## 📝 Unified Configuration System

**Single YAML file replaces complex multi-file configs:**

```yaml
# examples/sentiment_comparison.yaml
name: "Sentiment Analysis Benchmark"
description: "Compare models on IMDB sentiment classification"

# Models to test (any LiteLLM-supported model)
models:
  - "gpt-4o-mini"
  - "claude-3-5-haiku-20241022"
  - "bedrock/anthropic.claude-3-haiku-20240307-v1:0"

# Dataset configuration
dataset: "imdb"
split: "test"
sample_size: 100

# Task setup
task: "sentiment"
labels: ["positive", "negative"]
label_definitions:
  positive: "Positive sentiment, approval, satisfaction"
  negative: "Negative sentiment, criticism, dissatisfaction"

# Cost protection
budget_limit: 5.0  # USD limit
require_approval: false  # Auto-approve under $0.50

# Generation settings
model_config:
  temperature: 0.0  # Deterministic
  max_tokens: 128

# Run settings
batch_size: 16
seed: 42
output_dir: "./runs"
```

**Run any config:**
```bash
llm-bench run examples/sentiment_comparison.yaml
```

## 🔧 Command Reference

### Compare Models
```bash
# Quick comparison with cost limit
llm-bench compare gpt-4o-mini claude-3-haiku --dataset imdb --budget 2

# Full options
llm-bench compare MODEL1 MODEL2 [MODEL3...] \
  --dataset DATASET \
  --split SPLIT \
  --sample-size N \
  --budget USD \
  --task TASK \
  --batch-size N
```

### Estimate Costs
```bash
# Before running expensive benchmarks
llm-bench estimate --models gpt-4 claude-3-opus --dataset ag_news --size 1000 --budget 10
```

### Setup & Examples
```bash
llm-bench setup     # Interactive credential setup
llm-bench examples  # Generate example configs
llm-bench report DIR  # View results
```

## 🔧 Model Output Contract

**Unified LiteLLM adapter automatically handles:**
```json
{
  "label": "spam",
  "scores": {"spam": 0.85, "ham": 0.15},
  "rationale_text": "Contains typical spam indicators...",
  "evidence_spans": null,
  "tokens_in": 45,
  "tokens_out": 20,
  "latency_ms": 150,
  "cost_usd": 0.0012
}
```

**Features:**
- 🔄 **Auto-retry** with exponential backoff for rate limits
- 📊 **Real cost tracking** via LiteLLM usage analytics
- 🎯 **JSON mode** for structured outputs (OpenAI models)
- ⚡ **Connection validation** before expensive runs
- 🛡️ **Error recovery** with graceful fallbacks

## 📁 Simplified Project Structure

```
llm-classifier-bench/
├── cli/                   # Simple command-line interface
├── core/                  # Unified engine and config system
│   ├── simplified_engine.py    # Main benchmark runner
│   ├── unified_config.py       # Single config format
│   ├── credential_manager.py   # Secure credential handling
│   └── cost_protection.py      # Budget management
├── adapters/
│   └── models/
│       └── unified_model.py    # Single LiteLLM adapter
├── examples/              # Generated example configs
├── runs/                  # Benchmark results
└── pyproject.toml        # Minimal dependencies
```

## 💰 Cost Protection Features

- **Pre-run estimation** with cost breakdown by model
- **Budget limits** with automatic stopping
- **User approval** for expensive runs (>$5)
- **Real-time tracking** to prevent overruns
- **Interactive options** when budget exceeded:
  - Reduce sample size
  - Remove expensive models
  - Increase budget
  - Override and proceed

## 🎯 Architecture Benefits

**Before (Complex):**
- 4+ YAML files per experiment
- Separate adapters for each provider
- Manual credential management
- No cost protection
- Complex CLI paths

**After (Simplified):**
- Single YAML config file
- Unified LiteLLM interface
- Automatic credential setup
- Built-in cost protection
- Simple `llm-bench` commands

**Result:** 90% less configuration overhead, universal model support, cost safety by default.