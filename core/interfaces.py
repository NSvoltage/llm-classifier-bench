from typing import Iterable, Protocol, List
from .types import Example, ModelOutput

class DatasetAdapter(Protocol):
    def load(self, split: str) -> Iterable[Example]: ...

class ModelAdapter(Protocol):
    model_id: str
    def predict(self, prompts: List[str]) -> List[ModelOutput]: ...