from typing import List
from sklearn.metrics import accuracy_score, f1_score

def accuracy(gold: List[str], pred: List[str]) -> float:
    return float(accuracy_score(gold, pred))

def f1_macro(gold: List[str], pred: List[str]) -> float:
    return float(f1_score(gold, pred, average="macro"))