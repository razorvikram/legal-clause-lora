from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(y_true, y_pred) -> dict:
    """Micro-F1 equals accuracy for single-label data; macro-F1 shows rare-class quality.
    Both are the official LexGLUE metrics for LEDGAR."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def worst_classes(y_true, y_pred, names, k: int = 5) -> list[tuple[str, float, int]]:
    """Lowest per-class F1 with support, for the error analysis in the README."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    per = f1_score(y_true, y_pred, labels=range(len(names)), average=None, zero_division=0)
    support = np.bincount(y_true, minlength=len(names))
    order = [i for i in np.argsort(per) if support[i] > 0][:k]
    return [(names[i], round(float(per[i]), 3), int(support[i])) for i in order]
