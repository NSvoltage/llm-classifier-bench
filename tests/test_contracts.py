from core.contracts import ModelOutputSchema

def test_schema_ok():
    obj = {
        "label":"spam",
        "scores":{"spam":0.9,"ham":0.1},
        "rationale_text":"cue words",
        "evidence_spans":None,
        "tokens_in":10,
        "tokens_out":20,
        "latency_ms":5
    }
    ModelOutputSchema.model_validate(obj)