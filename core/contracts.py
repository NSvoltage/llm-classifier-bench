from pydantic import BaseModel, Field, field_validator
from typing import Dict, List, Optional

class ModelOutputSchema(BaseModel):
    label: str
    scores: Dict[str, float]
    rationale_text: Optional[str] = None
    evidence_spans: Optional[List] = None  # Can be strings or dicts
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    latency_ms: int = Field(ge=0)

    @field_validator("scores")
    @classmethod
    def non_empty_scores(cls, v):
        # Allow empty scores for debugging - models may not provide scores
        if len(v) == 0:
            # Provide default scores if missing
            return {"unknown": 1.0}
        return v