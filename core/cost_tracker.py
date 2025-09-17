"""
Cost tracking and analysis for LLM benchmarks.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional
import json
from pathlib import Path

@dataclass
class CostInfo:
    """Cost information for a model."""
    model_name: str
    provider: str
    input_cost_per_1k: float  # USD per 1K input tokens
    output_cost_per_1k: float  # USD per 1K output tokens

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate total cost for token usage."""
        input_cost = (input_tokens / 1000) * self.input_cost_per_1k
        output_cost = (output_tokens / 1000) * self.output_cost_per_1k
        return input_cost + output_cost

# Current pricing as of 2024 (USD per 1K tokens)
MODEL_COSTS = {
    # OpenAI
    "gpt-4o": CostInfo("gpt-4o", "openai", 2.50, 10.00),
    "gpt-4o-mini": CostInfo("gpt-4o-mini", "openai", 0.15, 0.60),
    "gpt-4-turbo": CostInfo("gpt-4-turbo", "openai", 10.00, 30.00),
    "gpt-4-turbo-preview": CostInfo("gpt-4-turbo-preview", "openai", 10.00, 30.00),
    "gpt-3.5-turbo": CostInfo("gpt-3.5-turbo", "openai", 0.50, 1.50),

    # Anthropic (Claude 3.5)
    "claude-3-5-sonnet-20241022": CostInfo("claude-3-5-sonnet", "anthropic", 3.00, 15.00),
    "claude-3-5-haiku-20241022": CostInfo("claude-3-5-haiku", "anthropic", 0.25, 1.25),

    # Anthropic (Claude 3)
    "claude-3-opus-20240229": CostInfo("claude-3-opus", "anthropic", 15.00, 75.00),
    "claude-3-sonnet-20240229": CostInfo("claude-3-sonnet", "anthropic", 3.00, 15.00),
    "claude-3-haiku-20240307": CostInfo("claude-3-haiku", "anthropic", 0.25, 1.25),

    # Ollama models (free but with compute costs)
    "llama3.1:8b": CostInfo("llama3.1:8b", "ollama", 0.00, 0.00),
    "llama3.1:70b": CostInfo("llama3.1:70b", "ollama", 0.00, 0.00),
    "qwen2.5:7b": CostInfo("qwen2.5:7b", "ollama", 0.00, 0.00),
    "gemma2:9b": CostInfo("gemma2:9b", "ollama", 0.00, 0.00),

    # Default for unknown models
    "unknown": CostInfo("unknown", "unknown", 0.00, 0.00),
}

class CostTracker:
    """Track costs across benchmark runs."""

    def __init__(self):
        self.total_cost = 0.0
        self.model_costs = {}
        self.predictions = []

    def add_prediction(self, model_name: str, input_tokens: int, output_tokens: int, latency_ms: int, actual_cost: float = None):
        """Add a prediction with cost calculation."""
        # Use actual cost from LiteLLM if available, otherwise estimate
        if actual_cost is not None:
            prediction_cost = actual_cost
        else:
            cost_info = MODEL_COSTS.get(model_name, MODEL_COSTS["unknown"])
            prediction_cost = cost_info.calculate_cost(input_tokens, output_tokens)

        self.total_cost += prediction_cost

        if model_name not in self.model_costs:
            self.model_costs[model_name] = {
                "total_cost": 0.0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_predictions": 0,
                "total_latency_ms": 0
            }

        self.model_costs[model_name]["total_cost"] += prediction_cost
        self.model_costs[model_name]["total_input_tokens"] += input_tokens
        self.model_costs[model_name]["total_output_tokens"] += output_tokens
        self.model_costs[model_name]["total_predictions"] += 1
        self.model_costs[model_name]["total_latency_ms"] += latency_ms

        self.predictions.append({
            "model": model_name,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": prediction_cost,
            "latency_ms": latency_ms
        })

    def get_summary(self) -> Dict:
        """Get cost summary."""
        summary = {
            "total_cost_usd": round(self.total_cost, 6),
            "total_predictions": len(self.predictions),
            "models": {}
        }

        for model, stats in self.model_costs.items():
            avg_latency = stats["total_latency_ms"] / stats["total_predictions"] if stats["total_predictions"] > 0 else 0
            cost_per_prediction = stats["total_cost"] / stats["total_predictions"] if stats["total_predictions"] > 0 else 0

            summary["models"][model] = {
                "total_cost_usd": round(stats["total_cost"], 6),
                "predictions": stats["total_predictions"],
                "avg_cost_per_prediction": round(cost_per_prediction, 6),
                "total_input_tokens": stats["total_input_tokens"],
                "total_output_tokens": stats["total_output_tokens"],
                "avg_latency_ms": round(avg_latency, 2),
                "cost_info": MODEL_COSTS.get(model, MODEL_COSTS["unknown"]).__dict__
            }

        return summary

    def save_detailed_log(self, filepath: str):
        """Save detailed cost log."""
        with open(filepath, "w") as f:
            json.dump({
                "summary": self.get_summary(),
                "predictions": self.predictions
            }, f, indent=2)

def get_cost_efficient_models() -> List[str]:
    """Get list of most cost-efficient models for classification."""
    efficient_models = [
        "claude-3-5-haiku-20241022",  # Best price/performance
        "gpt-4o-mini",              # OpenAI's cheapest capable model
        "claude-3-haiku-20240307",   # Previous gen, still very good
        "gpt-3.5-turbo",            # Baseline comparison
        "llama3.1:8b",              # Free open source
        "qwen2.5:7b",               # Free, very capable
    ]
    return efficient_models

def estimate_benchmark_cost(dataset_size: int, model_name: str, avg_prompt_tokens: int = 200, avg_output_tokens: int = 50) -> float:
    """Estimate total cost for a benchmark run."""
    cost_info = MODEL_COSTS.get(model_name, MODEL_COSTS["unknown"])
    total_cost = cost_info.calculate_cost(
        dataset_size * avg_prompt_tokens,
        dataset_size * avg_output_tokens
    )
    return total_cost