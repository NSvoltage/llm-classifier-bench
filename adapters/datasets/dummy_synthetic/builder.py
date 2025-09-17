import json, random
from pathlib import Path
from core.util import sha256_file

SPAM_TEMPLATES = [
  "WIN a {prize} now! Click {url} to claim.",
  "Your account is suspended. Verify at {url}.",
  "Exclusive offer: {prize} free if you respond today."
]
HAM_TEMPLATES = [
  "Lunch at {time} near {place}?",
  "Your order {order_id} has shipped.",
  "Can you review the doc by {time}?"
]

VARS = {
  "prize": ["iPhone", "gift card", "cruise"],
  "url": ["http://examp1e.com", "http://secure-update.net"],
  "time": ["noon", "1pm", "tomorrow"],
  "place": ["Main St", "2nd Ave"],
  "order_id": ["#A12", "#B34", "#C56"]
}

def sample(tpl: str) -> str:
  out = tpl
  for k,vals in VARS.items():
    out = out.replace("{"+k+"}", random.choice(vals))
  return out

def build_split(n: int, rng: random.Random):
  rows = []
  for i in range(n):
    if rng.random() < 0.5:
      text = sample(rng.choice(SPAM_TEMPLATES))
      label = "spam"
    else:
      text = sample(rng.choice(HAM_TEMPLATES))
      label = "ham"
    rows.append({"id": f"ex{i}", "text": text, "label": label, "meta": {}})
  return rows

def write_jsonl(path: str, rows):
  with open(path, "w", encoding="utf-8") as f:
    for r in rows:
      f.write(json.dumps(r, ensure_ascii=False) + "\n")

def build(base_dir: str, seed: int = 13):
  rng = random.Random(seed)
  base = Path(base_dir)
  base.mkdir(parents=True, exist_ok=True)
  for split, n in [("train", 40), ("dev", 10), ("test", 20)]:
    write_jsonl(str(base / f"{split}.jsonl"), build_split(n, rng))
  # hash test split for manifest
  h = sha256_file(str(base / "test.jsonl"))
  man_path = base / "manifest.yaml"

  # Create manifest if it doesn't exist
  if not man_path.exists():
    manifest_content = """dataset_id: naman/dummy_synthetic@0.1.0
task: spam
license: CC-BY-4.0
splits: { train: 40, dev: 10, test: 20 }
schema: { fields: [id, text, label, meta] }
labels: [spam, ham]
source: { kind: synthetic, generator: "dummy_synthetic/builder.py" }
hash: { content_sha256: "" }  # builder fills this
notes: "Tiny synthetic set for smoke tests."
"""
    man_path.write_text(manifest_content)

  txt = man_path.read_text()
  man_path.write_text(txt.replace('content_sha256: ""', f"content_sha256: \"{h}\""))