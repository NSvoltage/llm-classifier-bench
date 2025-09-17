"""
Simplified engine for unified configuration system.
Handles single-file configs and multi-model comparisons.
"""
import json
import time
import uuid
from pathlib import Path
from typing import List, Dict, Any
from jinja2 import Template
from rich.console import Console

console = Console()

from .unified_config import BenchmarkConfig
from .util import ensure_dir, set_seed, save_json
from .registry import get_dataset, get_model
from .types import Example, ModelOutput
from .contracts import ModelOutputSchema
from .cost_tracker import CostTracker
from .credential_manager import get_credential_manager
from .cost_protection import CostProtector
from metrics.classification import accuracy, f1_macro

def render_prompt_with_template(template_path: str, config: BenchmarkConfig, text: str) -> str:
    """Render a single prompt using the template and config."""
    if not Path(template_path).exists():
        # Fallback to simple template if file doesn't exist
        return f"""Classify this text into one of these categories: {', '.join(config.labels)}.

Label definitions:
{chr(10).join(f"- {label}: {definition}" for label, definition in config.label_definitions.items())}

Respond with valid JSON containing: label, scores, rationale_text.

Text: {text}"""

    with open(template_path, "r", encoding="utf-8") as f:
        template = Template(f.read())

    return template.render(
        labels=config.labels,
        label_definitions=config.label_definitions,
        text=text,
        fewshot=config.fewshot_examples or []
    )

def estimate_run_cost(config: BenchmarkConfig, num_examples: int) -> float:
    """Estimate total cost for the benchmark run."""
    total_cost = 0.0

    # Rough estimation: 200 tokens input, 50 tokens output per example
    estimated_input_tokens = num_examples * 200
    estimated_output_tokens = num_examples * 50

    for model_name in config.models:
        # Use LiteLLM's cost calculation if available
        try:
            import litellm
            # This is a rough estimate - actual costs will be tracked during run
            model_cost = litellm.completion_cost(
                model=model_name,
                prompt_tokens=estimated_input_tokens,
                completion_tokens=estimated_output_tokens
            )
            total_cost += model_cost
        except Exception:
            # Fallback rough estimate
            total_cost += (estimated_input_tokens + estimated_output_tokens) * 0.001 / 1000

    return total_cost

def run_unified_benchmark(config_path: str) -> str:
    """
    Run a benchmark using unified configuration.

    Args:
        config_path: Path to unified YAML configuration file

    Returns:
        Path to run results directory
    """
    # Load and validate config
    config = BenchmarkConfig.from_yaml(config_path)
    validation_errors = config.validate()
    if validation_errors:
        raise ValueError(f"Configuration errors: {'; '.join(validation_errors)}")

    # Set seed for reproducible results
    set_seed(config.seed)

    # Create run directory
    run_id = time.strftime("%Y-%m-%d_%H-%M-%S_") + uuid.uuid4().hex[:6]
    run_dir = Path(config.output_dir) / run_id
    ensure_dir(str(run_dir))

    print(f"🚀 Starting benchmark: {config.name}")
    print(f"📁 Results will be saved to: {run_dir}")

    # Validate credentials
    print("🔐 Validating credentials...")
    cred_manager = get_credential_manager()
    creds_valid, cred_errors = cred_manager.validate_credentials(config.models)

    if not creds_valid:
        print("❌ Credential validation failed:")
        for error in cred_errors:
            print(f"   • {error}")
        print("\n💡 Set up credentials with: llm-bench setup")
        raise ValueError("Missing required credentials")

    print("✅ Credentials validated")

    # Test model connections
    print("🌐 Testing model connections...")
    available_models = []
    for model_name in config.models:
        success, message = cred_manager.test_connection(model_name)
        if success:
            print(f"   ✅ {model_name}: {message}")
            available_models.append(model_name)
        else:
            print(f"   ❌ {model_name}: {message}")

    if not available_models:
        raise ValueError("No models are accessible. Check your credentials and model names.")

    # Update config to only use available models
    config.models = available_models

    # Save frozen config
    config.to_yaml(str(run_dir / "config.yaml"))

    # Load dataset
    print(f"📊 Loading dataset: {config.dataset} ({config.split} split)")
    dataset = get_dataset(config.dataset, sample_size=config.sample_size)
    examples = list(dataset.load(config.split))
    print(f"   Loaded {len(examples)} examples")

    # Cost protection and approval
    estimated_cost = estimate_run_cost(config, len(examples))
    cost_protector = CostProtector(config)

    if not cost_protector.check_and_approve_costs(estimated_cost, len(examples)):
        console.print("[red]❌ Run cancelled by user or budget protection[/red]")
        return None

    # Initialize cost tracker
    cost_tracker = CostTracker()
    all_results = {}

    # Run each model
    for model_idx, model_name in enumerate(config.models, 1):
        print(f"\n🤖 Model {model_idx}/{len(config.models)}: {model_name}")

        try:
            # Load model
            model = get_model(model_name, **config.model_config)

            # Test connection
            print("   Testing connection...", end="")
            if hasattr(model, 'test_connection') and not model.test_connection():
                print(" ❌ Failed")
                print(f"   Skipping {model_name} - connection failed")
                continue
            print(" ✅")

            # Render prompts
            print(f"   Rendering {len(examples)} prompts...")
            prompts = []
            for example in examples:
                prompt = render_prompt_with_template(
                    config.prompt_template,
                    config,
                    example.text
                )
                prompts.append(prompt)

            # Run predictions
            print(f"   Running predictions...")
            outputs: List[ModelOutput] = model.predict(prompts)

            # Track costs
            model_total_cost = 0.0
            for output in outputs:
                actual_cost = getattr(output, 'cost_usd', None)
                if actual_cost:
                    model_total_cost += actual_cost

                cost_tracker.add_prediction(
                    model_name=model_name,
                    input_tokens=output.tokens_in,
                    output_tokens=output.tokens_out,
                    latency_ms=output.latency_ms,
                    actual_cost=actual_cost
                )

            # Check budget during run
            if not cost_protector.track_running_cost(model_total_cost):
                print(f"   🛑 Stopping due to budget limit")
                break

            # Validate outputs
            validated_outputs = []
            for output in outputs:
                try:
                    validated = ModelOutputSchema.model_validate(output.__dict__).model_dump()
                    validated_outputs.append(validated)
                except Exception as e:
                    print(f"   Warning: Invalid output format: {e}")
                    # Create fallback output
                    validated_outputs.append({
                        "label": "error",
                        "scores": {},
                        "rationale_text": f"Validation error: {e}",
                        "evidence_spans": None,
                        "tokens_in": output.tokens_in,
                        "tokens_out": output.tokens_out,
                        "latency_ms": output.latency_ms
                    })

            # Calculate metrics
            gold_labels = [example.label for example in examples]
            pred_labels = [output["label"] for output in validated_outputs]

            # Filter out error predictions for metrics
            valid_pairs = [(g, p) for g, p in zip(gold_labels, pred_labels) if p != "error"]
            if valid_pairs:
                valid_gold, valid_pred = zip(*valid_pairs)
                model_accuracy = accuracy(list(valid_gold), list(valid_pred))
                model_f1 = f1_macro(list(valid_gold), list(valid_pred))
            else:
                model_accuracy = 0.0
                model_f1 = 0.0

            # Save model results
            model_dir = run_dir / f"model_{model_idx}_{model_name.replace('/', '_')}"
            ensure_dir(str(model_dir))

            with open(model_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
                for output in validated_outputs:
                    f.write(json.dumps(output, ensure_ascii=False) + "\n")

            model_cost = cost_tracker.get_summary()["models"].get(model_name, {}).get("total_cost_usd", 0)

            model_results = {
                "model": model_name,
                "accuracy": model_accuracy,
                "f1_macro": model_f1,
                "total_cost_usd": model_cost,
                "predictions": len(validated_outputs),
                "errors": len([p for p in pred_labels if p == "error"]),
                "avg_latency_ms": sum(o.latency_ms for o in outputs) / len(outputs) if outputs else 0
            }

            save_json(str(model_dir / "metrics.json"), model_results)
            all_results[model_name] = model_results

            print(f"   ✅ Accuracy: {model_accuracy:.3f}, F1: {model_f1:.3f}, Cost: ${model_cost:.4f}")

            # Check budget after each model
            current_cost = cost_tracker.get_summary()["total_cost_usd"]
            if config.budget_limit and current_cost > config.budget_limit:
                print(f"\n💰 Budget limit ${config.budget_limit:.2f} exceeded (${current_cost:.4f})")
                print("   Stopping remaining models")
                break

        except Exception as e:
            print(f"   ❌ Error with {model_name}: {str(e)}")
            all_results[model_name] = {
                "model": model_name,
                "error": str(e),
                "accuracy": 0.0,
                "f1_macro": 0.0,
                "total_cost_usd": 0.0
            }

    # Save overall results
    final_cost = cost_tracker.get_summary()["total_cost_usd"]
    overall_results = {
        "config": config.__dict__,
        "total_cost_usd": final_cost,
        "models": all_results,
        "dataset_size": len(examples),
        "run_id": run_id
    }

    save_json(str(run_dir / "summary.json"), overall_results)
    cost_tracker.save_detailed_log(str(run_dir / "cost_analysis.json"))

    print(f"\n🎉 Benchmark completed!")
    print(f"💰 Total cost: ${final_cost:.4f}")
    print(f"📊 Results saved to: {run_dir}")

    return str(run_dir)