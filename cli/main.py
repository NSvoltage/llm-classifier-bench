"""
Simplified CLI for LLM benchmarking.
Provides intuitive commands: run, compare, estimate, setup.
"""
import argparse
import sys
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from core.simplified_engine import run_unified_benchmark, estimate_run_cost
from core.unified_config import BenchmarkConfig, create_example_configs
from core.credential_manager import get_credential_manager

console = Console()

def cmd_run(args):
    """Run a benchmark from a configuration file."""
    config_path = args.config

    if not Path(config_path).exists():
        console.print(f"[red]❌ Configuration file not found: {config_path}[/red]")
        sys.exit(1)

    try:
        run_dir = run_unified_benchmark(config_path)
        console.print(f"\n[green]🎉 Benchmark completed![/green]")
        console.print(f"[cyan]📊 View results: llm-bench report {run_dir}[/cyan]")
    except Exception as e:
        console.print(f"[red]❌ Benchmark failed: {str(e)}[/red]")
        sys.exit(1)

def cmd_compare(args):
    """Quick model comparison without config file."""
    # Create a temporary config from command line arguments
    config = BenchmarkConfig(
        name=f"compare_{len(args.models)}_models",
        description=f"Compare {', '.join(args.models)} on {args.dataset}",
        models=args.models,
        dataset=args.dataset,
        split=args.split,
        sample_size=args.sample_size,
        budget_limit=args.budget,
        task=args.task,
        batch_size=args.batch_size
    )

    # Create temporary config file
    temp_config = Path("temp_compare_config.yaml")
    config.to_yaml(str(temp_config))

    try:
        run_dir = run_unified_benchmark(str(temp_config))
        console.print(f"\n[green]🎉 Comparison completed![/green]")
        console.print(f"[cyan]📊 View results: llm-bench report {run_dir}[/cyan]")
    except Exception as e:
        console.print(f"[red]❌ Comparison failed: {str(e)}[/red]")
        sys.exit(1)
    finally:
        # Clean up temp file
        if temp_config.exists():
            temp_config.unlink()

def cmd_estimate(args):
    """Estimate costs for a benchmark run."""
    # Create config for estimation
    config = BenchmarkConfig(
        models=args.models,
        dataset=args.dataset,
        sample_size=args.size
    )

    try:
        estimated_cost = estimate_run_cost(config, args.size)

        table = Table(title="💰 Cost Estimation", show_header=True, header_style="bold magenta")
        table.add_column("Model", style="cyan")
        table.add_column("Estimated Cost", justify="right", style="yellow")

        total_cost = 0.0
        for model in args.models:
            # Rough per-model estimate
            model_cost = estimated_cost / len(args.models)
            total_cost += model_cost
            table.add_row(model, f"${model_cost:.4f}")

        table.add_row("", "")  # Separator
        table.add_row("[bold]Total[/bold]", f"[bold]${total_cost:.4f}[/bold]")

        console.print(table)
        console.print(f"\n[blue]📊 Based on {args.size} predictions per model[/blue]")

        if args.budget and total_cost > args.budget:
            console.print(f"[red]⚠️  Estimated cost exceeds budget (${args.budget:.2f})[/red]")
        else:
            console.print(f"[green]✅ Within budget limits[/green]")

    except Exception as e:
        console.print(f"[red]❌ Estimation failed: {str(e)}[/red]")
        sys.exit(1)

def cmd_setup(args):
    """Interactive credential setup."""
    cred_manager = get_credential_manager()
    cred_manager.setup_interactive()

def cmd_examples(args):
    """Generate example configuration files."""
    examples = create_example_configs()

    console.print("[bold cyan]📝 Creating example configurations...[/bold cyan]\n")

    examples_dir = Path("examples")
    examples_dir.mkdir(exist_ok=True)

    for name, config in examples.items():
        config_path = examples_dir / f"{name}.yaml"
        config.to_yaml(str(config_path))
        console.print(f"✅ Created: {config_path}")

    console.print(f"\n[green]🎉 Example configurations created in ./examples/[/green]")
    console.print("[blue]Run with: llm-bench run examples/sentiment.yaml[/blue]")

def cmd_report(args):
    """Show benchmark results."""
    run_dir = Path(args.run_dir)

    if not run_dir.exists():
        console.print(f"[red]❌ Run directory not found: {run_dir}[/red]")
        sys.exit(1)

    # Load summary
    summary_file = run_dir / "summary.json"
    if not summary_file.exists():
        console.print(f"[red]❌ Summary file not found: {summary_file}[/red]")
        sys.exit(1)

    import json
    with open(summary_file) as f:
        summary = json.load(f)

    # Display results
    console.print(f"\n[bold cyan]📊 Benchmark Results: {run_dir.name}[/bold cyan]\n")

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Model", style="cyan")
    table.add_column("Accuracy", justify="right", style="yellow")
    table.add_column("F1 Score", justify="right", style="yellow")
    table.add_column("Cost", justify="right", style="red")
    table.add_column("Latency", justify="right", style="blue")

    for model_name, results in summary["models"].items():
        if "error" in results:
            table.add_row(
                model_name,
                "ERROR",
                "ERROR",
                "$0.00",
                "N/A"
            )
        else:
            table.add_row(
                model_name,
                f"{results['accuracy']:.3f}",
                f"{results['f1_macro']:.3f}",
                f"${results['total_cost_usd']:.4f}",
                f"{results['avg_latency_ms']:.0f}ms"
            )

    console.print(table)
    console.print(f"\n[bold]Total Cost: ${summary['total_cost_usd']:.4f}[/bold]")

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="llm-bench",
        description="Simple, cost-effective LLM benchmarking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run a benchmark from config file
  llm-bench run examples/sentiment.yaml

  # Quick model comparison
  llm-bench compare gpt-4o-mini claude-3-haiku --dataset imdb --budget 2

  # Estimate costs before running
  llm-bench estimate --models gpt-4o-mini --dataset imdb --size 1000

  # Set up API credentials
  llm-bench setup

  # Generate example configs
  llm-bench examples
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run benchmark from config file")
    run_parser.add_argument("config", help="Path to configuration file")

    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Quick model comparison")
    compare_parser.add_argument("models", nargs="+", help="Models to compare")
    compare_parser.add_argument("--dataset", default="imdb", help="Dataset to use")
    compare_parser.add_argument("--split", default="test", help="Dataset split")
    compare_parser.add_argument("--sample-size", type=int, default=50, help="Number of examples")
    compare_parser.add_argument("--budget", type=float, help="Budget limit (USD)")
    compare_parser.add_argument("--task", default="sentiment", help="Task type")
    compare_parser.add_argument("--batch-size", type=int, default=16, help="Batch size")

    # Estimate command
    estimate_parser = subparsers.add_parser("estimate", help="Estimate benchmark costs")
    estimate_parser.add_argument("--models", nargs="+", required=True, help="Models to estimate")
    estimate_parser.add_argument("--dataset", default="imdb", help="Dataset to use")
    estimate_parser.add_argument("--size", type=int, default=100, help="Number of predictions")
    estimate_parser.add_argument("--budget", type=float, help="Budget to check against")

    # Setup command
    setup_parser = subparsers.add_parser("setup", help="Set up API credentials")

    # Examples command
    examples_parser = subparsers.add_parser("examples", help="Generate example configurations")

    # Report command
    report_parser = subparsers.add_parser("report", help="Show benchmark results")
    report_parser.add_argument("run_dir", help="Path to run directory")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Route to appropriate command handler
    if args.command == "run":
        cmd_run(args)
    elif args.command == "compare":
        cmd_compare(args)
    elif args.command == "estimate":
        cmd_estimate(args)
    elif args.command == "setup":
        cmd_setup(args)
    elif args.command == "examples":
        cmd_examples(args)
    elif args.command == "report":
        cmd_report(args)

if __name__ == "__main__":
    main()