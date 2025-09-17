#!/usr/bin/env python3
"""
Basic model comparison example using LLM Classifier Bench Python API.

This script demonstrates how to:
1. Compare multiple models on a dataset
2. Analyze results and costs
3. Save results for later use
4. Handle errors gracefully

Run with: python examples/scripts/basic_comparison.py
"""

import sys
import os
from pathlib import Path

# Add the package to Python path for development
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    import llm_bench
except ImportError as e:
    print(f"❌ Failed to import llm_bench: {e}")
    print("💡 Make sure to install the package first: pip install -e .")
    sys.exit(1)


def main():
    """Run a basic model comparison."""
    print("🚀 LLM Classifier Bench - Basic Comparison Example")
    print(f"📦 Using version: {llm_bench.__version__}")

    # Check credentials
    print("\n🔐 Checking credentials...")
    creds = llm_bench.check_credentials()
    available_providers = [provider for provider, available in creds.items() if available]

    if not available_providers:
        print("❌ No API credentials found!")
        print("💡 Set up credentials with: llm-bench setup")
        print("   Or set environment variables like OPENAI_API_KEY")
        return

    print(f"✅ Available providers: {', '.join(available_providers)}")

    # Get budget-friendly models
    print("\n💰 Finding budget-friendly models...")
    budget = 1.0  # $1 budget
    sample_size = 50  # Small sample for demo

    suggested_models = llm_bench.suggest_models_for_budget(
        budget_usd=budget,
        sample_size=sample_size
    )

    if not suggested_models:
        print("❌ No models fit in the budget!")
        return

    # Use top 2 suggested models
    models_to_test = suggested_models[:2]
    print(f"🎯 Testing models: {', '.join(models_to_test)}")

    # Estimate costs first
    print("\n📊 Estimating costs...")
    cost_estimate = llm_bench.estimate_cost(
        models=models_to_test,
        dataset="imdb",
        sample_size=sample_size
    )

    print(f"💵 Estimated total cost: ${cost_estimate['total_cost']:.4f}")
    print(f"💵 Cost per example: ${cost_estimate['cost_per_example']:.4f}")

    if cost_estimate['total_cost'] > budget:
        print(f"⚠️  Estimated cost exceeds budget of ${budget}")
        response = input("Continue anyway? (y/N): ").strip().lower()
        if response != 'y':
            print("❌ Cancelled by user")
            return

    # Run the comparison
    print(f"\n🚀 Running comparison on IMDB dataset ({sample_size} examples)...")

    try:
        results = llm_bench.compare_models(
            models=models_to_test,
            dataset="imdb",
            sample_size=sample_size,
            budget_limit=budget,
            seed=42  # For reproducible results
        )

        print("✅ Benchmark completed!")

    except Exception as e:
        print(f"❌ Benchmark failed: {str(e)}")
        return

    # Analyze results
    print("\n📈 Results Analysis:")
    print("=" * 50)

    # Summary metrics
    df = results.summary()
    print("\n📊 Summary Metrics:")
    print(df[['model', 'accuracy', 'f1_macro', 'total_cost_usd', 'avg_latency_ms']].to_string(index=False))

    # Best models
    print(f"\n🏆 Best accuracy: {results.best_model('accuracy')}")
    print(f"💰 Most cost efficient: {results.best_model('cost_efficiency')}")

    # Cost analysis
    cost_analysis = results.cost_analysis()
    print(f"\n💵 Total actual cost: ${cost_analysis['total_cost']:.4f}")
    print(f"💵 Average cost per prediction: ${cost_analysis['average_cost_per_prediction']:.4f}")

    if cost_analysis['most_expensive'] != cost_analysis['most_cost_efficient']:
        print(f"💡 {cost_analysis['most_cost_efficient']} offers better value than {cost_analysis['most_expensive']}")

    # Save results
    print("\n💾 Saving results...")
    experiment_name = f"basic_comparison_{len(models_to_test)}_models"
    results.save(experiment_name)
    print(f"✅ Results saved as: {experiment_name}")

    # Export to different formats
    try:
        results.export("comparison_report.html", format="html")
        print("📄 HTML report exported: comparison_report.html")

        results.export("comparison_data.csv", format="csv")
        print("📄 CSV data exported: comparison_data.csv")

    except Exception as e:
        print(f"⚠️  Export warning: {e}")

    # Final recommendations
    print("\n🎯 Recommendations:")

    if len(df) >= 2:
        best_accuracy_model = results.best_model('accuracy')
        best_cost_model = results.best_model('cost_efficiency')

        if best_accuracy_model == best_cost_model:
            print(f"✨ {best_accuracy_model} is both accurate and cost-efficient!")
        else:
            best_acc = df[df['model'] == best_accuracy_model]['accuracy'].iloc[0]
            best_cost_acc = df[df['model'] == best_cost_model]['accuracy'].iloc[0]
            cost_savings = df[df['model'] == best_accuracy_model]['total_cost_usd'].iloc[0] - df[df['model'] == best_cost_model]['total_cost_usd'].iloc[0]

            print(f"🎯 For highest accuracy: {best_accuracy_model} ({best_acc:.3f})")
            print(f"💰 For cost efficiency: {best_cost_model} ({best_cost_acc:.3f}, saves ${cost_savings:.4f})")

    print("\n🚀 Next steps:")
    print("- Try more models with: llm_bench.compare_models()")
    print("- Customize prompts with: llm_bench.Benchmark()")
    print("- View results with: llm_bench.Results.load(experiment_name)")
    print("- Use the CLI for automation: llm-bench compare ...")


if __name__ == "__main__":
    main()