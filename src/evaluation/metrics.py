from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import csv
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


logger = logging.getLogger(__name__)


@dataclass
class BinaryEvaluationResult:
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float | None
    confusion: np.ndarray
    report: str


def _resolve_probabilities(model: Any, features: np.ndarray) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]
    return None


def evaluate_binary_classifier(
    model_name: str,
    model: Any,
    features: np.ndarray,
    labels: Sequence[int] | np.ndarray,
    target_names: Sequence[str] = ("Non-Violence", "Violence"),
) -> BinaryEvaluationResult:
    """Evaluate a binary classifier on feature vectors."""

    predictions = model.predict(features)
    probabilities = _resolve_probabilities(model, features)

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    confusion = confusion_matrix(labels, predictions, labels=[0, 1])
    report = classification_report(labels, predictions, target_names=list(target_names), digits=4, zero_division=0)

    roc_auc: float | None = None
    if probabilities is not None:
        try:
            roc_auc = roc_auc_score(labels, probabilities)
        except ValueError:
            roc_auc = None

    return BinaryEvaluationResult(
        model_name=model_name,
        accuracy=float(accuracy),
        precision=float(precision),
        recall=float(recall),
        f1_score=float(f1),
        roc_auc=roc_auc,
        confusion=confusion,
        report=report,
    )


def save_model_comparison(results: Sequence[BinaryEvaluationResult], output_path: str | Path) -> Path:
    """Persist a model comparison table to CSV."""

    rows = [
        {
            "Model": result.model_name,
            "Accuracy": result.accuracy,
            "Precision": result.precision,
            "Recall": result.recall,
            "F1-score": result.f1_score,
            "ROC-AUC": result.roc_auc,
        }
        for result in results
    ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output


def save_confusion_matrix(confusion: np.ndarray, output_path: str | Path, title: str) -> Path:
    """Save a confusion matrix plot if Matplotlib is available."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        np.savetxt(output.with_suffix(".csv"), confusion, delimiter=",", fmt="%d")
        logger.warning("Matplotlib/seaborn unavailable; saved confusion matrix as CSV instead: %s", output.with_suffix(".csv"))
        return output.with_suffix(".csv")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output
