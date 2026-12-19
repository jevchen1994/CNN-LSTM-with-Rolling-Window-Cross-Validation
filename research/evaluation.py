from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def align_predictions(
    predictions: pd.Series,
    targets: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    if predictions.index.has_duplicates or targets.index.has_duplicates:
        raise ValueError("predictions and targets must have unique indices")

    common_index = predictions.index.intersection(targets.index)
    if common_index.empty:
        raise ValueError("predictions and targets have no common dates")

    aligned_predictions = predictions.loc[common_index].astype(float)
    aligned_targets = targets.loc[common_index].astype(int)
    valid = aligned_predictions.notna() & aligned_targets.notna()
    return aligned_predictions.loc[valid], aligned_targets.loc[valid]


def classification_metrics(
    targets: pd.Series,
    probabilities: pd.Series,
    threshold: float = 0.5,
) -> dict[str, Any]:
    aligned_probabilities, aligned_targets = align_predictions(
        probabilities,
        targets,
    )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    labels = (aligned_probabilities >= threshold).astype(int)
    metrics: dict[str, Any] = {
        "n_observations": int(len(aligned_targets)),
        "accuracy": float(accuracy_score(aligned_targets, labels)),
        "balanced_accuracy": float(
            balanced_accuracy_score(aligned_targets, labels)
        ),
        "precision": float(precision_score(aligned_targets, labels, zero_division=0)),
        "recall": float(recall_score(aligned_targets, labels, zero_division=0)),
        "f1": float(f1_score(aligned_targets, labels, zero_division=0)),
        "brier": float(brier_score_loss(aligned_targets, aligned_probabilities)),
        "log_loss": float(
            log_loss(
                aligned_targets,
                aligned_probabilities,
                labels=[0, 1],
            )
        ),
    }

    if aligned_targets.nunique() == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(aligned_targets, aligned_probabilities)
        )
    else:
        metrics["roc_auc"] = np.nan

    return metrics
