import time
from typing import List
from core.types import ModelOutput
from core.interfaces import ModelAdapter

SPAM_HINTS = ("win", "unsubscribe", "prize", "verify", "claim", "free", "click")

class StubAdapter(ModelAdapter):
    model_id = "stub/minimal"

    def predict(self, prompts: List[str]) -> List[ModelOutput]:
        outs = []
        for p in prompts:
            t0 = time.time()
            # Extract message: everything after 'MESSAGE:' (naive but fine)
            msg = p.split("MESSAGE:", 1)[-1].lower()
            is_spam = any(h in msg for h in SPAM_HINTS)
            label = "spam" if is_spam else "ham"
            scores = {"spam": 0.85 if is_spam else 0.15, "ham": 0.15 if is_spam else 0.85}
            rationale = "Contains typical spam cue words." if is_spam else "No spam cues; conversational or transactional."
            latency_ms = int((time.time() - t0) * 1000)
            outs.append(ModelOutput(
                label=label,
                scores=scores,
                rationale_text=rationale,
                evidence_spans=None,
                tokens_in=len(p.split()),
                tokens_out=40,
                latency_ms=latency_ms
            ))
        return outs