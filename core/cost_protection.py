"""
Advanced cost protection with user approval and real-time monitoring.
"""
from typing import List, Dict, Optional, Tuple
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.prompt import Confirm

from .unified_config import BenchmarkConfig

console = Console()

class CostProtector:
    """Manages cost protection and user approval for expensive runs."""

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.approved_budget = None
        self.running_cost = 0.0

    def check_and_approve_costs(self, estimated_cost: float, num_examples: int) -> bool:
        """
        Check costs and get user approval if needed.

        Args:
            estimated_cost: Estimated total cost
            num_examples: Number of examples to process

        Returns:
            True if approved to proceed, False otherwise
        """
        # Show cost breakdown
        self._display_cost_breakdown(estimated_cost, num_examples)

        # Check against budget limit
        if self.config.budget_limit and estimated_cost > self.config.budget_limit:
            console.print(f"[red]⚠️  Estimated cost ${estimated_cost:.4f} exceeds budget limit ${self.config.budget_limit:.2f}[/red]")

            # Offer options
            console.print("\n[yellow]Options:[/yellow]")
            console.print("1. Reduce sample size")
            console.print("2. Remove expensive models")
            console.print("3. Increase budget limit")
            console.print("4. Proceed anyway")

            choice = console.input("\nChoose option [1-4]: ").strip()

            if choice == "1":
                return self._handle_reduce_sample_size()
            elif choice == "2":
                return self._handle_remove_models()
            elif choice == "3":
                return self._handle_increase_budget()
            elif choice == "4":
                return self._get_override_approval(estimated_cost)
            else:
                console.print("[red]Invalid choice. Cancelling.[/red]")
                return False

        # Check for expensive runs (>$5) even without budget limit
        elif estimated_cost > 5.0:
            console.print(f"[yellow]⚠️  This run will cost approximately ${estimated_cost:.2f}[/yellow]")
            return Confirm.ask("Proceed with this expensive run?")

        # Automatic approval for cheap runs
        elif estimated_cost < 0.50:
            console.print(f"[green]✅ Estimated cost ${estimated_cost:.4f} - proceeding automatically[/green]")
            self.approved_budget = estimated_cost * 1.5  # 50% buffer
            return True

        else:
            # Moderate cost - simple confirmation
            return Confirm.ask(f"Proceed with estimated cost of ${estimated_cost:.4f}?")

    def _display_cost_breakdown(self, total_cost: float, num_examples: int):
        """Display detailed cost breakdown."""
        table = Table(title="💰 Cost Breakdown", show_header=True, header_style="bold magenta")
        table.add_column("Model", style="cyan")
        table.add_column("Examples", justify="right", style="white")
        table.add_column("Est. Cost", justify="right", style="yellow")
        table.add_column("Cost/1K", justify="right", style="green")

        cost_per_model = total_cost / len(self.config.models) if self.config.models else 0

        for model in self.config.models:
            cost_per_1k = (cost_per_model / num_examples) * 1000 if num_examples > 0 else 0
            table.add_row(
                model,
                str(num_examples),
                f"${cost_per_model:.4f}",
                f"${cost_per_1k:.4f}"
            )

        table.add_row("", "", "", "")  # Separator
        table.add_row(
            "[bold]Total[/bold]",
            f"[bold]{num_examples * len(self.config.models)}[/bold]",
            f"[bold]${total_cost:.4f}[/bold]",
            ""
        )

        console.print(table)

    def _handle_reduce_sample_size(self) -> bool:
        """Handle reducing sample size to fit budget."""
        if not self.config.budget_limit:
            return False

        # Calculate max affordable sample size
        cost_per_example = self._estimate_cost_per_example()
        max_affordable = int(self.config.budget_limit / cost_per_example)

        if max_affordable < 10:
            console.print(f"[red]Budget too low. Minimum 10 examples needed, budget allows {max_affordable}[/red]")
            return False

        console.print(f"[blue]Reducing sample size to {max_affordable} examples (fits budget)[/blue]")
        self.config.sample_size = max_affordable
        return True

    def _handle_remove_models(self) -> bool:
        """Handle removing expensive models."""
        if len(self.config.models) <= 1:
            console.print("[red]Cannot remove models - at least one model required[/red]")
            return False

        # Simple approach: remove half the models
        original_count = len(self.config.models)
        self.config.models = self.config.models[:max(1, len(self.config.models) // 2)]

        console.print(f"[blue]Reduced from {original_count} to {len(self.config.models)} models[/blue]")
        console.print(f"[blue]Testing models: {', '.join(self.config.models)}[/blue]")
        return True

    def _handle_increase_budget(self) -> bool:
        """Handle increasing budget limit."""
        try:
            new_budget = float(console.input("Enter new budget limit (USD): $"))
            if new_budget <= 0:
                console.print("[red]Budget must be positive[/red]")
                return False

            self.config.budget_limit = new_budget
            console.print(f"[green]Budget increased to ${new_budget:.2f}[/green]")
            return True

        except ValueError:
            console.print("[red]Invalid budget amount[/red]")
            return False

    def _get_override_approval(self, estimated_cost: float) -> bool:
        """Get explicit approval to override budget."""
        console.print(f"[red]This will exceed your budget by ${estimated_cost - self.config.budget_limit:.2f}[/red]")
        return Confirm.ask("Are you sure you want to proceed?")

    def _estimate_cost_per_example(self) -> float:
        """Estimate cost per example across all models."""
        # Rough estimate: 200 input + 50 output tokens per example
        # Average cost: $1/1M tokens across providers
        tokens_per_example = 250
        cost_per_example = (tokens_per_example / 1_000_000) * 1.0 * len(self.config.models)
        return cost_per_example

    def track_running_cost(self, additional_cost: float) -> bool:
        """
        Track running costs and stop if budget exceeded.

        Args:
            additional_cost: Cost to add to running total

        Returns:
            True if within budget, False if should stop
        """
        self.running_cost += additional_cost

        # Check against approved budget (with some tolerance)
        if self.approved_budget and self.running_cost > self.approved_budget * 1.2:
            console.print(f"[red]🛑 Running cost ${self.running_cost:.4f} significantly exceeds approved budget[/red]")
            return False

        # Check against config budget limit
        if self.config.budget_limit and self.running_cost > self.config.budget_limit:
            console.print(f"[red]🛑 Budget limit ${self.config.budget_limit:.2f} exceeded (${self.running_cost:.4f})[/red]")
            return False

        return True

    def get_cost_summary(self) -> Dict:
        """Get final cost summary."""
        return {
            "estimated_budget": self.approved_budget,
            "actual_cost": self.running_cost,
            "budget_limit": self.config.budget_limit,
            "within_budget": (
                self.config.budget_limit is None or
                self.running_cost <= self.config.budget_limit
            ),
            "cost_efficiency": (
                (self.approved_budget - self.running_cost) / self.approved_budget
                if self.approved_budget and self.approved_budget > 0 else 0
            )
        }