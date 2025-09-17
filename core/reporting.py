import json
from pathlib import Path

def render_markdown(run_dir: str) -> str:
    rd = Path(run_dir)
    metrics = json.loads((rd / "metrics.json").read_text())
    cfg = json.loads((rd / "config.freeze.json").read_text())
    lines = []
    lines.append(f"# Run Report — {rd.name}\n")
    lines.append("## Summary")
    lines.append(f"- Task: {cfg['run']['task']}")
    lines.append(f"- Dataset: {cfg['run']['dataset']} ({cfg['run']['split']})")
    lines.append(f"- Provider CFG: {cfg['run']['provider_cfg']}")
    lines.append("\n## Metrics")
    for k,v in metrics.items(): lines.append(f"- **{k}**: {v:.4f}")
    return "\n".join(lines)