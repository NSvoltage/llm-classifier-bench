import json
from pathlib import Path
from typing import Iterable
from core.types import Example
from core.interfaces import DatasetAdapter

class Adapter(DatasetAdapter):
    def __init__(self):
        self.base = Path(__file__).parent

    def load(self, split: str) -> Iterable[Example]:
        with open(self.base / f"{split}.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                yield Example(id=row["id"], text=row["text"], label=row.get("label"), meta=row.get("meta", {}))