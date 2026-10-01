"""Node-level binary classification metrics."""

from __future__ import annotations


import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | None]:
    """Compute node-level ROC-AUC, precision, recall, and F1."""
    truth = labels.astype(np.int64)
    predicted = probabilities >= threshold
    positive_count = int(truth.sum())
    negative_count = int(truth.size - positive_count)
    roc_auc = (
        float(roc_auc_score(truth, probabilities))
        if positive_count and negative_count
        else None
    )
    precision = float(precision_score(truth, predicted, zero_division=0))
    recall = float(recall_score(truth, predicted, zero_division=0))
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
