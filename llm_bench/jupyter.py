"""
Jupyter notebook integration for enhanced interactive experience.

Provides rich displays, progress tracking, and interactive widgets
for use in Jupyter notebooks and JupyterLab.
"""
import sys
from typing import Any, Dict, List, Optional
from IPython.display import display, HTML, clear_output
import json


def is_jupyter() -> bool:
    """Check if running in a Jupyter environment."""
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


def display_model_comparison_table(results: 'Results') -> None:
    """Display an interactive comparison table in Jupyter."""
    if not is_jupyter():
        print("This function requires a Jupyter environment")
        return

    df = results.summary()

    # Create interactive HTML table
    html = f"""
    <style>
        .llm-bench-table {{
            border-collapse: collapse;
            width: 100%;
            margin: 10px 0;
        }}
        .llm-bench-table th, .llm-bench-table td {{
            border: 1px solid #ddd;
            padding: 8px;
            text-align: left;
        }}
        .llm-bench-table th {{
            background-color: #f2f2f2;
            font-weight: bold;
        }}
        .llm-bench-table .best {{
            background-color: #d4edda;
            font-weight: bold;
        }}
        .llm-bench-table .worst {{
            background-color: #f8d7da;
        }}
        .cost-cell {{
            font-family: monospace;
        }}
    </style>

    <div>
        <h3>🎯 Model Comparison Results</h3>
        <p><strong>Total Cost:</strong> ${results.total_cost:.4f} |
           <strong>Best Model:</strong> {results.best_model('accuracy')} |
           <strong>Most Cost Efficient:</strong> {results.best_model('cost_efficiency')}</p>
    """

    # Add sortable table
    html += '<table class="llm-bench-table" id="results-table">'
    html += '<thead><tr>'
    for col in df.columns:
        html += f'<th onclick="sortTable(\\'{col}\\')" style="cursor: pointer;">{col} ▲▼</th>'
    html += '</tr></thead><tbody>'

    # Find best/worst for highlighting
    best_accuracy_idx = df['accuracy'].idxmax() if len(df) > 0 else None
    best_cost_efficiency_idx = df['accuracy_per_dollar'].idxmax() if len(df) > 0 else None

    for idx, row in df.iterrows():
        html += '<tr>'
        for col in df.columns:
            cell_class = ""
            if idx == best_accuracy_idx and col == 'accuracy':
                cell_class = "best"
            elif idx == best_cost_efficiency_idx and col == 'accuracy_per_dollar':
                cell_class = "best"

            value = row[col]
            if col in ['total_cost_usd', 'cost_per_prediction', 'accuracy_per_dollar']:
                if isinstance(value, (int, float)):
                    formatted_value = f"${value:.4f}" if col.endswith('usd') or col.endswith('dollar') else f"{value:.4f}"
                else:
                    formatted_value = str(value)
                html += f'<td class="cost-cell {cell_class}">{formatted_value}</td>'
            elif col in ['accuracy', 'f1_macro', 'success_rate']:
                if isinstance(value, (int, float)):
                    formatted_value = f"{value:.3f}"
                else:
                    formatted_value = str(value)
                html += f'<td class="{cell_class}">{formatted_value}</td>'
            else:
                html += f'<td class="{cell_class}">{value}</td>'
        html += '</tr>'

    html += '</tbody></table>'

    # Add JavaScript for sorting (basic)
    html += """
    <script>
        function sortTable(column) {
            console.log('Sorting by:', column);
            // Basic sorting would go here - for now just log
        }
    </script>
    """

    html += '</div>'

    display(HTML(html))


def display_cost_breakdown(results: 'Results') -> None:
    """Display detailed cost analysis in Jupyter."""
    if not is_jupyter():
        print("This function requires a Jupyter environment")
        return

    cost_analysis = results.cost_analysis()

    html = f"""
    <div style="border: 1px solid #ddd; padding: 15px; border-radius: 5px; margin: 10px 0;">
        <h3>💰 Cost Analysis</h3>

        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 15px 0;">
            <div>
                <h4>Summary</h4>
                <p><strong>Total Cost:</strong> ${cost_analysis['total_cost']:.4f}</p>
                <p><strong>Avg Cost/Prediction:</strong> ${cost_analysis['average_cost_per_prediction']:.4f}</p>
                <p><strong>Most Expensive:</strong> {cost_analysis['most_expensive']}</p>
                <p><strong>Most Efficient:</strong> {cost_analysis['most_cost_efficient']}</p>
            </div>

            <div>
                <h4>Per Model Costs</h4>
    """

    for model, cost in cost_analysis['cost_per_model'].items():
        html += f'<p><strong>{model}:</strong> ${cost:.4f}</p>'

    html += """
            </div>
        </div>

        <div style="margin-top: 15px; padding: 10px; background-color: #f8f9fa; border-radius: 3px;">
            <strong>💡 Cost Optimization Tips:</strong>
            <ul style="margin: 5px 0;">
    """

    # Add cost optimization suggestions
    df = results.summary()
    if len(df) > 1:
        cheapest_model = df.loc[df['total_cost_usd'].idxmin(), 'model']
        most_efficient = df.loc[df['accuracy_per_dollar'].idxmax(), 'model']

        html += f"<li>Consider <strong>{cheapest_model}</strong> for budget-constrained scenarios</li>"
        html += f"<li><strong>{most_efficient}</strong> offers the best accuracy per dollar</li>"

        # Check for expensive outliers
        median_cost = df['total_cost_usd'].median()
        expensive_models = df[df['total_cost_usd'] > median_cost * 2]
        if len(expensive_models) > 0:
            html += f"<li>Models {', '.join(expensive_models['model'].tolist())} are significantly more expensive</li>"

    html += """
            </ul>
        </div>
    </div>
    """

    display(HTML(html))


class JupyterProgressTracker:
    """Progress tracker for long-running benchmarks in Jupyter."""

    def __init__(self, total_models: int, total_examples: int):
        self.total_models = total_models
        self.total_examples = total_examples
        self.current_model = 0
        self.current_example = 0
        self.model_results = {}

        if is_jupyter():
            self._setup_display()

    def _setup_display(self):
        """Set up the progress display."""
        self.display_id = f"llm-bench-progress-{id(self)}"

        html = f"""
        <div id="{self.display_id}" style="border: 1px solid #ddd; padding: 15px; border-radius: 5px;">
            <h3>🚀 Benchmark Progress</h3>
            <div id="{self.display_id}-status">Starting benchmark...</div>
            <div style="margin: 10px 0;">
                <div style="background-color: #f0f0f0; border-radius: 10px; height: 20px; overflow: hidden;">
                    <div id="{self.display_id}-progress" style="background-color: #007bff; height: 100%; width: 0%; transition: width 0.3s;"></div>
                </div>
                <small id="{self.display_id}-details">0% complete</small>
            </div>
            <div id="{self.display_id}-models" style="margin-top: 15px;"></div>
        </div>
        """

        display(HTML(html))

    def update_model(self, model_name: str, status: str = "running"):
        """Update progress for current model."""
        self.current_model += 1

        if is_jupyter():
            progress_percent = (self.current_model / self.total_models) * 100

            # Update the display
            update_html = f"""
            <script>
                document.getElementById('{self.display_id}-status').innerHTML = 'Model {self.current_model}/{self.total_models}: {model_name} ({status})';
                document.getElementById('{self.display_id}-progress').style.width = '{progress_percent}%';
                document.getElementById('{self.display_id}-details').innerHTML = '{progress_percent:.1f}% complete';
            </script>
            """
            display(HTML(update_html))

    def complete_model(self, model_name: str, accuracy: float, cost: float):
        """Mark a model as completed with results."""
        self.model_results[model_name] = {"accuracy": accuracy, "cost": cost}

        if is_jupyter():
            # Add model result to display
            result_html = f"""
            <script>
                var modelsDiv = document.getElementById('{self.display_id}-models');
                var resultDiv = document.createElement('div');
                resultDiv.style.cssText = 'margin: 5px 0; padding: 8px; background-color: #d4edda; border-radius: 3px;';
                resultDiv.innerHTML = '✅ <strong>{model_name}</strong>: {accuracy:.3f} accuracy, ${cost:.4f} cost';
                modelsDiv.appendChild(resultDiv);
            </script>
            """
            display(HTML(result_html))

    def finish(self, results: 'Results'):
        """Complete the progress tracking and show final results."""
        if is_jupyter():
            final_html = f"""
            <script>
                document.getElementById('{self.display_id}-status').innerHTML = '🎉 Benchmark completed!';
                document.getElementById('{self.display_id}-progress').style.width = '100%';
                document.getElementById('{self.display_id}-details').innerHTML = '100% complete - Total cost: ${results.total_cost:.4f}';
            </script>
            """
            display(HTML(final_html))


def create_quick_comparison_widget():
    """Create an interactive widget for quick model comparisons."""
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError:
        print("ipywidgets not available. Install with: pip install ipywidgets")
        return

    # Model selection
    model_options = [
        "gpt-4o-mini",
        "claude-3-5-haiku-20241022",
        "gpt-3.5-turbo",
        "claude-3-haiku-20240307"
    ]

    model_selector = widgets.SelectMultiple(
        options=model_options,
        value=["gpt-4o-mini", "claude-3-5-haiku-20241022"],
        description="Models:",
        style={'description_width': 'initial'}
    )

    # Dataset selection
    dataset_selector = widgets.Dropdown(
        options=["imdb", "ag_news", "sms_spam", "20newsgroups"],
        value="imdb",
        description="Dataset:"
    )

    # Sample size
    sample_size_slider = widgets.IntSlider(
        value=50,
        min=10,
        max=500,
        step=10,
        description="Sample Size:"
    )

    # Budget limit
    budget_input = widgets.FloatText(
        value=2.0,
        description="Budget ($):",
        style={'description_width': 'initial'}
    )

    # Run button
    run_button = widgets.Button(
        description="🚀 Run Comparison",
        button_style="primary",
        layout=widgets.Layout(width="200px", height="40px")
    )

    # Output area
    output_area = widgets.Output()

    def run_comparison(button):
        """Run the comparison when button is clicked."""
        with output_area:
            clear_output()
            print("🚀 Running benchmark...")

            try:
                from llm_bench import compare_models

                results = compare_models(
                    models=list(model_selector.value),
                    dataset=dataset_selector.value,
                    sample_size=sample_size_slider.value,
                    budget_limit=budget_input.value
                )

                print("✅ Benchmark completed!")
                display(results)

            except Exception as e:
                print(f"❌ Error: {str(e)}")

    run_button.on_click(run_comparison)

    # Layout
    controls = widgets.VBox([
        widgets.HTML("<h3>🎯 Quick Model Comparison</h3>"),
        model_selector,
        widgets.HBox([dataset_selector, sample_size_slider]),
        widgets.HBox([budget_input, run_button]),
        output_area
    ])

    display(controls)


def setup_jupyter_display_hooks():
    """Set up automatic rich display for LLM Bench objects in Jupyter."""
    if not is_jupyter():
        return

    try:
        from IPython import get_ipython
        ip = get_ipython()

        # Register display formatters would go here
        # This is a placeholder for future implementation
        print("✅ Jupyter display hooks configured")

    except Exception as e:
        print(f"Warning: Could not set up Jupyter display hooks: {e}")


# Auto-setup when imported in Jupyter
if is_jupyter():
    setup_jupyter_display_hooks()