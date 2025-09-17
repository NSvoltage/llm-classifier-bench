"""
Enhanced CLI for running benchmarks with rich output and progress tracking.
"""
import argparse
import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint
from rich.syntax import Syntax

from core.engine import run_once, load_yaml

console = Console()

def display_config(config_path: str):
    """Display configuration in a nice format."""
    config = load_yaml(config_path)

    table = Table(title="Run Configuration", show_header=True, header_style="bold magenta")
    table.add_column("Parameter", style="cyan", width=20)
    table.add_column("Value", style="white")

    for key, value in config.items():
        if isinstance(value, dict):
            value = str(value)
        table.add_row(key, str(value))

    console.print(table)
    return config

def run_benchmark(run_cfg: str, bench_cfg: str, verbose: bool = False):
    """Run benchmark with progress tracking."""
    console.print("\n[bold cyan]🚀 LLM Classifier Benchmark[/bold cyan]\n")

    # Display configuration
    config = display_config(run_cfg)

    console.print("\n[yellow]Starting benchmark run...[/yellow]\n")

    # Run with progress tracking
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        # Add tasks
        task_load = progress.add_task("[cyan]Loading dataset...", total=100)
        task_model = progress.add_task("[green]Running model predictions...", total=100)
        task_metrics = progress.add_task("[magenta]Computing metrics...", total=100)

        # Simulate progress (would integrate with actual engine)
        progress.update(task_load, advance=100)
        progress.update(task_model, advance=50)

        try:
            # Run the actual benchmark
            run_dir = run_once(run_cfg, bench_cfg)
            progress.update(task_model, advance=50)
            progress.update(task_metrics, advance=100)

            # Display success
            console.print(f"\n[bold green]✅ Run completed successfully![/bold green]")
            console.print(f"[cyan]📁 Results saved to:[/cyan] {run_dir}\n")

            # Display metrics summary
            import json
            metrics_path = Path(run_dir) / "metrics.json"
            if metrics_path.exists():
                metrics = json.loads(metrics_path.read_text())

                table = Table(title="Metrics Summary", show_header=True, header_style="bold green")
                table.add_column("Metric", style="cyan", width=20)
                table.add_column("Value", justify="right", style="yellow")

                for metric, value in metrics.items():
                    if isinstance(value, float):
                        table.add_row(metric, f"{value:.4f}")
                    else:
                        table.add_row(metric, str(value))

                console.print(table)

            return run_dir

        except Exception as e:
            progress.stop()
            console.print(f"\n[bold red]❌ Error during run:[/bold red] {str(e)}")
            if verbose:
                import traceback
                console.print(traceback.format_exc())
            sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="Run LLM classifier benchmarks with rich output",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run_cfg",
        default="configs/runs/local-stub-fast.yaml",
        help="Path to run configuration YAML file"
    )
    parser.add_argument(
        "--bench_cfg",
        default="bench.yaml",
        help="Path to benchmark configuration YAML file"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    args = parser.parse_args()

    # Check if config files exist
    if not Path(args.run_cfg).exists():
        console.print(f"[bold red]Error:[/bold red] Run config not found: {args.run_cfg}")
        sys.exit(1)

    if not Path(args.bench_cfg).exists():
        console.print(f"[bold red]Error:[/bold red] Bench config not found: {args.bench_cfg}")
        sys.exit(1)

    run_dir = run_benchmark(args.run_cfg, args.bench_cfg, args.verbose)
    print(run_dir)  # Print for compatibility with existing scripts

if __name__ == "__main__":
    main()