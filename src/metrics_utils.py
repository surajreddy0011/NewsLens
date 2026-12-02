"""
metrics_utils.py
----------------
Shared evaluation helpers so every classifier is scored in exactly the same way.
"""
import json

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

import config as C


def classification_metrics(y_true, y_pred, name: str, extra: dict | None = None) -> dict:
    """Compute Accuracy, macro Precision / Recall / F1 and per-class F1, and save to JSON."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_class = f1_score(y_true, y_pred, average=None)
    out = {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(p), 4),
        "recall_macro": round(float(r), 4),
        "f1_macro": round(float(f), 4),
        "f1_per_class": {C.AG_LABELS[i]: round(float(v), 4) for i, v in enumerate(per_class)},
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if extra:
        out.update(extra)
    fname = name.lower().replace(" ", "_").replace("+", "").replace("/", "_")
    with open(C.RESULTS_DIR / f"cls_{fname}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "confusion_matrix"}, indent=2))
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
