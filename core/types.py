from dataclasses import dataclass
from typing import Any, Dict, List, Optional

@dataclass
class Example:
    id: str
    text: str
    label: Optional[str] = None
    meta: Dict[str, Any] = None

@dataclass
class ModelOutput:
    label: str
    scores: Dict[str, float]
    rationale_text: Optional[str]
    evidence_spans: Optional[List[Dict[str, Any]]]
    tokens_in: int
    tokens_out: int
    latency_ms: int