"""Evaluation helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_mapping: dict[str, int],
) -> dict:
    """Compute accuracy, classification report, and confusion matrix."""
    label_names = [name for name, _ in sorted(label_mapping.items(), key=lambda item: item[1])]

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "labels": label_names,
    }


def save_metrics(metrics: dict, output_path: str | Path) -> None:
    """Save metrics as JSON."""
    output_path = Path(output_path)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
