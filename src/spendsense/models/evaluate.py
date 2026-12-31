"""Metrics shared by every categoriser, so models are compared on identical terms."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from spendsense.config import CATEGORIES


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy, macro-F1 over the classes present in ``y_true``, and per-class scores."""
    present = np.unique(y_true)
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=present, average=None,
                                                 zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro",
                                   zero_division=0)),
        "per_class": {
            CATEGORIES[c]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                            "support": int(n[i])}
            for i, c in enumerate(present)
        },
    }


def top_confusions(y_true: np.ndarray, y_pred: np.ndarray, k: int = 10) -> list[dict]:
    """Most frequent (true, predicted) error pairs."""
    wrong = y_true != y_pred
    n = len(CATEGORIES)
    counts = np.bincount(y_true[wrong] * n + y_pred[wrong], minlength=n * n)
    return [{"true": CATEGORIES[i // n], "pred": CATEGORIES[i % n], "n": int(counts[i])}
            for i in np.argsort(-counts)[:k] if counts[i]]
