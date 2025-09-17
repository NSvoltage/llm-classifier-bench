"""
Enhanced Results class with rich analysis and visualization capabilities.
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict


@dataclass
class ModelResult:
    """Single model's results from a benchmark run."""
    model: str
    accuracy: float
    f1_macro: float
    total_cost_usd: float
    predictions: int
    errors: int
    avg_latency_ms: float
    error_message: Optional[str] = None


class Results:
    """
    Rich results object with analysis and visualization capabilities.

    Provides pandas integration, plotting functions, export capabilities,
    and detailed cost analysis for benchmark results.
    """

    def __init__(
        self,
        model_results: Dict[str, ModelResult],
        config: Dict[str, Any],
        run_dir: Optional[str] = None,
        total_cost: float = 0.0,
        dataset_size: int = 0
    ):
        self.model_results = model_results
        self.config = config
        self.run_dir = run_dir
        self.total_cost = total_cost
        self.dataset_size = dataset_size
        self._summary_df = None
        self._detailed_predictions = None

    @classmethod
    def from_run_dir(cls, run_dir: str) -> 'Results':
        """Create Results object from a benchmark run directory."""
        run_path = Path(run_dir)

        # Load summary
        summary_file = run_path / "summary.json"
        if not summary_file.exists():
            raise FileNotFoundError(f"Summary file not found: {summary_file}")

        with open(summary_file) as f:
            summary = json.load(f)

        # Parse model results
        model_results = {}
        for model_name, results in summary.get("models", {}).items():
            if "error" in results:
                model_results[model_name] = ModelResult(
                    model=model_name,
                    accuracy=0.0,
                    f1_macro=0.0,
                    total_cost_usd=0.0,
                    predictions=0,
                    errors=1,
                    avg_latency_ms=0.0,
                    error_message=results["error"]
                )
            else:
                model_results[model_name] = ModelResult(
                    model=model_name,
                    accuracy=results.get("accuracy", 0.0),
                    f1_macro=results.get("f1_macro", 0.0),
                    total_cost_usd=results.get("total_cost_usd", 0.0),
                    predictions=results.get("predictions", 0),
                    errors=results.get("errors", 0),
                    avg_latency_ms=results.get("avg_latency_ms", 0.0)
                )

        return cls(
            model_results=model_results,
            config=summary.get("config", {}),
            run_dir=run_dir,
            total_cost=summary.get("total_cost_usd", 0.0),
            dataset_size=summary.get("dataset_size", 0)
        )

    def summary(self) -> pd.DataFrame:
        """Get summary metrics as a pandas DataFrame."""
        if self._summary_df is None:
            data = []
            for result in self.model_results.values():
                data.append(asdict(result))

            self._summary_df = pd.DataFrame(data)

            # Add derived metrics
            if len(self._summary_df) > 0:
                self._summary_df['cost_per_prediction'] = (
                    self._summary_df['total_cost_usd'] / self._summary_df['predictions'].replace(0, 1)
                )
                self._summary_df['accuracy_per_dollar'] = (
                    self._summary_df['accuracy'] / self._summary_df['total_cost_usd'].replace(0, 1)
                )
                self._summary_df['success_rate'] = (
                    (self._summary_df['predictions'] - self._summary_df['errors']) /
                    self._summary_df['predictions'].replace(0, 1)
                )

        return self._summary_df

    def best_model(self, metric: str = "accuracy") -> str:
        """Get the best performing model by a specific metric."""
        df = self.summary()
        if len(df) == 0:
            return None

        if metric == "cost_efficiency":
            # Best accuracy per dollar
            return df.loc[df['accuracy_per_dollar'].idxmax(), 'model']
        else:
            return df.loc[df[metric].idxmax(), 'model']

    def cost_analysis(self) -> Dict[str, Any]:
        """Detailed cost analysis across models."""
        df = self.summary()

        analysis = {
            "total_cost": self.total_cost,
            "cost_per_model": df['total_cost_usd'].to_dict(),
            "cost_per_prediction": df['cost_per_prediction'].to_dict(),
            "most_expensive": df.loc[df['total_cost_usd'].idxmax(), 'model'] if len(df) > 0 else None,
            "most_cost_efficient": df.loc[df['accuracy_per_dollar'].idxmax(), 'model'] if len(df) > 0 else None,
            "average_cost_per_prediction": df['cost_per_prediction'].mean(),
            "cost_savings_vs_most_expensive": {}
        }

        if len(df) > 1:
            max_cost = df['total_cost_usd'].max()
            for _, row in df.iterrows():
                savings = max_cost - row['total_cost_usd']
                analysis["cost_savings_vs_most_expensive"][row['model']] = savings

        return analysis

    def plot_accuracy_vs_cost(self, show_labels: bool = True, figsize: tuple = (10, 6)):
        """Plot accuracy vs cost scatter plot."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available. Install with: pip install matplotlib")
            return None

        df = self.summary()
        if len(df) == 0:
            print("No results to plot")
            return None

        fig, ax = plt.subplots(figsize=figsize)

        # Create scatter plot
        scatter = ax.scatter(
            df['total_cost_usd'],
            df['accuracy'],
            s=100,
            alpha=0.7,
            c=df['avg_latency_ms'],
            cmap='viridis'
        )

        # Add model labels
        if show_labels:
            for _, row in df.iterrows():
                ax.annotate(
                    row['model'],
                    (row['total_cost_usd'], row['accuracy']),
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=9
                )

        ax.set_xlabel('Total Cost (USD)')
        ax.set_ylabel('Accuracy')
        ax.set_title('Model Performance vs Cost')
        ax.grid(True, alpha=0.3)

        # Add colorbar for latency
        cbar = plt.colorbar(scatter)
        cbar.set_label('Avg Latency (ms)')

        plt.tight_layout()
        return fig

    def plot_metrics_comparison(self, figsize: tuple = (12, 8)):
        """Plot comprehensive metrics comparison."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available. Install with: pip install matplotlib")
            return None

        df = self.summary()
        if len(df) == 0:
            print("No results to plot")
            return None

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Model Comparison Dashboard', fontsize=16)

        # Accuracy comparison
        axes[0, 0].bar(df['model'], df['accuracy'])
        axes[0, 0].set_title('Accuracy by Model')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # Cost comparison
        axes[0, 1].bar(df['model'], df['total_cost_usd'])
        axes[0, 1].set_title('Cost by Model')
        axes[0, 1].set_ylabel('Cost (USD)')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # F1 Score
        axes[1, 0].bar(df['model'], df['f1_macro'])
        axes[1, 0].set_title('F1 Score by Model')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].tick_params(axis='x', rotation=45)

        # Latency
        axes[1, 1].bar(df['model'], df['avg_latency_ms'])
        axes[1, 1].set_title('Average Latency by Model')
        axes[1, 1].set_ylabel('Latency (ms)')
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        return fig

    def export(self, filename: str, format: str = "html"):
        """Export results to various formats."""
        if format.lower() == "html":
            self._export_html(filename)
        elif format.lower() == "csv":
            self.summary().to_csv(filename, index=False)
        elif format.lower() == "json":
            with open(filename, 'w') as f:
                json.dump({
                    'summary': self.summary().to_dict('records'),
                    'config': self.config,
                    'cost_analysis': self.cost_analysis()
                }, f, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def _export_html(self, filename: str):
        """Export interactive HTML report."""
        df = self.summary()
        cost_analysis = self.cost_analysis()

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>LLM Benchmark Results</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .metric {{ background: #f5f5f5; padding: 10px; margin: 10px 0; border-radius: 5px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .best {{ background-color: #d4edda; }}
            </style>
        </head>
        <body>
            <h1>LLM Benchmark Results</h1>

            <div class="metric">
                <h3>Summary</h3>
                <p><strong>Total Cost:</strong> ${cost_analysis['total_cost']:.4f}</p>
                <p><strong>Best Model (Accuracy):</strong> {self.best_model('accuracy')}</p>
                <p><strong>Most Cost Efficient:</strong> {self.best_model('cost_efficiency')}</p>
                <p><strong>Dataset Size:</strong> {self.dataset_size} examples</p>
            </div>

            <h3>Detailed Results</h3>
            {df.to_html(classes='table', escape=False)}

            <h3>Configuration</h3>
            <pre>{json.dumps(self.config, indent=2)}</pre>
        </body>
        </html>
        """

        with open(filename, 'w') as f:
            f.write(html_content)

    def save(self, name: str):
        """Save results for later loading."""
        save_dir = Path("./saved_results") / name
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save summary and config
        with open(save_dir / "results.json", 'w') as f:
            json.dump({
                'model_results': {k: asdict(v) for k, v in self.model_results.items()},
                'config': self.config,
                'total_cost': self.total_cost,
                'dataset_size': self.dataset_size
            }, f, indent=2)

        # Save DataFrame
        self.summary().to_csv(save_dir / "summary.csv", index=False)

        print(f"Results saved to: {save_dir}")

    @classmethod
    def load(cls, name: str) -> 'Results':
        """Load previously saved results."""
        save_dir = Path("./saved_results") / name
        results_file = save_dir / "results.json"

        if not results_file.exists():
            raise FileNotFoundError(f"Saved results not found: {results_file}")

        with open(results_file) as f:
            data = json.load(f)

        model_results = {}
        for model_name, result_data in data['model_results'].items():
            model_results[model_name] = ModelResult(**result_data)

        return cls(
            model_results=model_results,
            config=data['config'],
            total_cost=data['total_cost'],
            dataset_size=data['dataset_size']
        )

    def __repr__(self):
        return f"Results(models={len(self.model_results)}, total_cost=${self.total_cost:.4f})"

    def _repr_html_(self):
        """Rich display for Jupyter notebooks."""
        df = self.summary()
        cost_analysis = self.cost_analysis()

        html = f"""
        <div style="border: 1px solid #ddd; padding: 15px; border-radius: 5px;">
            <h3>🎯 Benchmark Results</h3>
            <p><strong>Models:</strong> {len(self.model_results)} |
               <strong>Total Cost:</strong> ${self.total_cost:.4f} |
               <strong>Best:</strong> {self.best_model('accuracy')}</p>
            {df.to_html(max_rows=10)}
            <p style="margin-top: 10px; font-size: 0.9em; color: #666;">
                💡 Use .plot_accuracy_vs_cost() for visualization, .cost_analysis() for detailed cost breakdown
            </p>
        </div>
        """
        return html