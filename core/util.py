import hashlib, json, os, random
from pathlib import Path
from typing import Any, Dict

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)

def set_seed(seed: int) -> None:
    random.seed(seed)

def save_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)