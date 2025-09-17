"""
Cost analysis CLI for comparing model efficiency.
"""
import argparse
import json
from pathlib import Path
from typing import List, Dict
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from core.cost_tracker import get_cost_efficient_models, estimate_benchmark_cost

console = Console()

def analyze_run_costs(run_dirs: List[str]):
    """Analyze costs across multiple benchmark runs."""

    runs_data = []

    for run_dir in run_dirs:
        run_path = Path(run_dir)
        if not run_path.exists():
            console.print(f"[red]Warning:[/red] Run directory not found: {run_dir}")
            continue

        # Load metrics and cost data
        metrics_path = run_path / "metrics.json"
        cost_path = run_path / "cost_analysis.json"
        config_path = run_path / "config.freeze.json"

        if not all(p.exists() for p in [metrics_path, cost_path, config_path]):
            console.print(f"[red]Warning:[/red] Missing files in: {run_dir}")
            continue

        metrics = json.loads(metrics_path.read_text())
        cost_data = json.loads(cost_path.read_text())
        config = json.loads(config_path.read_text())

        runs_data.append({
            "run_id": run_path.name,
            "metrics": metrics,
            "cost": cost_data,
            "config": config
        })

    if not runs_data:
        console.print("[red]No valid run data found![/red]")
        return

    # Create comparison table
    table = Table(title="💰 Cost-Performance Analysis", show_header=True, header_style="bold magenta")
    table.add_column("Run", style="cyan", width=20)
    table.add_column("Model", style="white", width=25)
    table.add_column("Dataset", style="green", width=15)
    table.add_column("Accuracy", justify="right", style="yellow")
    table.add_column("F1 Score", justify="right", style="yellow")
    table.add_column("Total Cost", justify="right", style="red")
    table.add_column("Cost/Pred", justify="right", style="red")
    table.add_column("Avg Latency", justify="right", style="blue")

    # Sort by cost efficiency (performance per dollar)
    def cost_efficiency_score(run):
        accuracy = run["metrics"].get("accuracy", 0)
        cost_per_pred = run["metrics"].get("cost_per_prediction", 0.001)  # Avoid division by zero
        return accuracy / cost_per_pred if cost_per_pred > 0 else accuracy * 1000

    runs_data.sort(key=cost_efficiency_score, reverse=True)

    for run in runs_data:
        metrics = run["metrics"]
        config = run["config"]["run"]

        # Extract model name from cost data
        cost_summary = run["cost"]["summary"]
        model_name = list(cost_summary["models"].keys())[0] if cost_summary["models"] else "Unknown"

        table.add_row(
            run["run_id"][:18] + "...",
            model_name,
            config.get("dataset", ""),
            f"{metrics.get('accuracy', 0):.3f}",
            f"{metrics.get('f1_macro', 0):.3f}",
            f"${metrics.get('total_cost_usd', 0):.4f}",
            f"${metrics.get('cost_per_prediction', 0):.6f}",
            f"{metrics.get('avg_latency_ms', 0):.0f}ms"
        )

    console.print(table)

    # Show cost efficiency ranking
    console.print("\n[bold green]🏆 Cost Efficiency Ranking (Performance per Dollar)[/bold green]")
    for i, run in enumerate(runs_data[:5], 1):
        accuracy = run["metrics"].get("accuracy", 0)
        cost = run["metrics"].get("total_cost_usd", 0)
        model_name = list(run["cost"]["summary"]["models"].keys())[0]
        efficiency = cost_efficiency_score(run)

        if cost == 0:
            efficiency_str = "∞ (Free)"
        else:
            efficiency_str = f"{efficiency:.0f}"

        console.print(f"  {i}. [cyan]{model_name}[/cyan] - Efficiency Score: [yellow]{efficiency_str}[/yellow]")

def estimate_costs(dataset_size: int, models: List[str]):
    """Estimate costs for different models and dataset sizes."""

    console.print(f"\n💡 [bold]Cost Estimates for {dataset_size:,} predictions[/bold]\n")

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Model", style="cyan", width=30)
    table.add_column("Provider", style="white", width=12)
    table.add_column("Estimated Cost", justify="right", style="yellow")
    table.add_column("Cost per 1K", justify="right", style="green")

    for model in models:
        cost = estimate_benchmark_cost(dataset_size, model)
        cost_per_1k = (cost / dataset_size) * 1000 if dataset_size > 0 else 0

        if "ollama" in model or cost == 0:
            provider = "Ollama"
            cost_str = "Free"
            cost_1k_str = "Free"
        else:
            provider = "API"
            cost_str = f"${cost:.4f}"
            cost_1k_str = f"${cost_per_1k:.4f}"

        table.add_row(model, provider, cost_str, cost_1k_str)

    console.print(table)

def main():
    parser = argparse.ArgumentParser(description="Analyze benchmark costs and efficiency")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Compare runs command
    compare_parser = subparsers.add_parser("compare", help="Compare costs across runs")
    compare_parser.add_argument("run_dirs", nargs="+", help="Run directories to compare")

    # Estimate costs command
    estimate_parser = subparsers.add_parser("estimate", help="Estimate costs for models")
    estimate_parser.add_argument("--dataset-size", type=int, default=1000,
                                 help="Number of predictions to estimate")
    estimate_parser.add_argument("--models", nargs="*",
                                 default=get_cost_efficient_models(),
                                 help="Models to estimate costs for")

    # Show efficient models
    efficient_parser = subparsers.add_parser("efficient", help="Show most cost-efficient models")

    args = parser.parse_args()

    if args.command == "compare":
        analyze_run_costs(args.run_dirs)
    elif args.command == "estimate":
        estimate_costs(args.dataset_size, args.models)
    elif args.command == "efficient":
        console.print("\n[bold green]💰 Most Cost-Efficient Models for Classification[/bold green]\n")

        models = get_cost_efficient_models()
        for i, model in enumerate(models, 1):
            cost_1k = estimate_benchmark_cost(1000, model)
            if cost_1k == 0:
                cost_str = "[green]Free (Ollama)[/green]"
            else:
                cost_str = f"${cost_1k:.4f}/1K predictions"
            console.print(f"  {i}. [cyan]{model}[/cyan] - {cost_str}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()