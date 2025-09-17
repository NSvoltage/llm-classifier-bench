import json, time, uuid, yaml
from pathlib import Path
from typing import List, Dict
from jinja2 import Template

from .util import ensure_dir, set_seed, save_json
from .registry import get_dataset, get_model
from .types import Example, ModelOutput
from .contracts import ModelOutputSchema
from .cost_tracker import CostTracker
from metrics.classification import accuracy, f1_macro

def render_prompts(template_path: str, task_cfg: Dict, examples: List[Example], fewshot: List[Dict]) -> List[str]:
    with open(template_path, "r", encoding="utf-8") as f:
        tmpl = Template(f.read())
    labels = task_cfg["labels"]
    defs = task_cfg["label_definitions"]
    shots = fewshot or []
    prompts = []
    for ex in examples:
        prompt = tmpl.render(
            labels=labels,
            label_definitions=defs,
            text=ex.text,
            fewshot=shots
        )
        prompts.append(prompt)
    return prompts

def load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_fewshot(path: str) -> List[Dict]:
    if not path: return []
    import json
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def run_once(run_cfg_path: str, bench_cfg_path: str) -> str:
    bench_cfg = load_yaml(bench_cfg_path)
    cfg = load_yaml(run_cfg_path)
    set_seed(cfg.get("seed", bench_cfg["project"]["seed"]))
    run_id = time.strftime("%Y-%m-%d_%H-%M-%S_") + uuid.uuid4().hex[:6]
    run_dir = Path(bench_cfg["project"]["runs_dir"]) / run_id
    ensure_dir(str(run_dir))

    # freeze config
    save_json(str(run_dir / "config.freeze.json"), {"bench": bench_cfg, "run": cfg})

    # Load dataset with optional sampling
    sample_size = cfg.get("sample_size")
    dataset_name = cfg["dataset"]
    ds = get_dataset(dataset_name, sample_size=sample_size)
    examples = list(ds.load(cfg["split"]))

    # Render prompts
    few = load_fewshot(cfg.get("fewshot_file"))
    prompts = render_prompts(cfg["prompt_template"], load_yaml(cfg["task_cfg"]), examples, few)

    # Load model using simplified approach
    model_name = cfg["model"]
    model_config = cfg.get("model_config", {})
    model = get_model(model_name, **model_config)

    # Initialize cost tracker
    cost_tracker = CostTracker()

    outputs: List[ModelOutput] = model.predict(prompts)

    # Track costs for each prediction
    model_name = getattr(model, 'model_id', 'unknown')
    for output in outputs:
        # Get actual cost if available (from LiteLLM)
        actual_cost = getattr(output, 'cost_usd', None)
        cost_tracker.add_prediction(
            model_name=model_name,
            input_tokens=output.tokens_in,
            output_tokens=output.tokens_out,
            latency_ms=output.latency_ms,
            actual_cost=actual_cost
        )

    # validate contract
    validated = [ModelOutputSchema.model_validate(o.__dict__).model_dump() for o in outputs]
    with open(run_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for row in validated:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # metrics
    gold = [e.label for e in examples]
    pred = [o["label"] for o in validated]
    metrics = {
        "accuracy": accuracy(gold, pred),
        "f1_macro": f1_macro(gold, pred),
    }

    # Add cost information to metrics
    cost_summary = cost_tracker.get_summary()
    metrics.update({
        "total_cost_usd": cost_summary["total_cost_usd"],
        "cost_per_prediction": cost_summary["total_cost_usd"] / len(examples) if examples else 0,
        "total_input_tokens": sum(o.tokens_in for o in outputs),
        "total_output_tokens": sum(o.tokens_out for o in outputs),
        "avg_latency_ms": sum(o.latency_ms for o in outputs) / len(outputs) if outputs else 0
    })

    save_json(str(run_dir / "metrics.json"), metrics)

    # Save detailed cost analysis
    cost_tracker.save_detailed_log(str(run_dir / "cost_analysis.json"))

    return str(run_dir)