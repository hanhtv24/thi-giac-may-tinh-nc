from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import csv
import logging

try:
    import matplotlib

    # Force a non-interactive backend before pyplot is ever imported
    # anywhere in the process. This module runs headless (CLI / CI /
    # training servers) and a broken or absent Tk installation must not be
    # able to crash plotting - matplotlib itself stays an optional
    # dependency (see the CSV fallbacks below).
    matplotlib.use("Agg")
except ImportError:  # pragma: no cover - exercised only without matplotlib
    pass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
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
    average_precision: float | None = None
    split: str = "test"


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
    split: str = "test",
) -> BinaryEvaluationResult:
    """Evaluate a binary classifier on feature vectors.

    ``split`` is just a label ("train"/"val"/"test") carried through to the
    output CSV so training-set and test-set metrics can be told apart -
    without it, over/underfitting cannot be diagnosed from the report alone.
    """

    predictions = model.predict(features)
    probabilities = _resolve_probabilities(model, features)

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    confusion = confusion_matrix(labels, predictions, labels=[0, 1])
    report = classification_report(labels, predictions, target_names=list(target_names), digits=4, zero_division=0)

    roc_auc: float | None = None
    average_precision: float | None = None
    if probabilities is not None:
        try:
            roc_auc = roc_auc_score(labels, probabilities)
        except ValueError:
            roc_auc = None
        try:
            average_precision = average_precision_score(labels, probabilities)
        except ValueError:
            average_precision = None

    return BinaryEvaluationResult(
        model_name=model_name,
        accuracy=float(accuracy),
        precision=float(precision),
        recall=float(recall),
        f1_score=float(f1),
        roc_auc=roc_auc,
        confusion=confusion,
        report=report,
        average_precision=average_precision,
        split=split,
    )


def save_model_comparison(results: Sequence[BinaryEvaluationResult], output_path: str | Path) -> Path:
    """Persist a model comparison table to CSV."""

    rows = [
        {
            "Model": result.model_name,
            "Split": result.split,
            "Accuracy": result.accuracy,
            "Precision": result.precision,
            "Recall": result.recall,
            "F1-score": result.f1_score,
            "ROC-AUC": result.roc_auc,
            "Average-Precision": result.average_precision,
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


def _save_roc_points_as_csv(curves: Sequence[tuple[str, Sequence[int], Sequence[float]]], output: Path) -> Path:
    csv_path = output.with_suffix(".csv")
    rows = []
    for name, y_true, y_score in curves:
        fpr, tpr, thresh = roc_curve(y_true, y_score)
        rows.append(pd.DataFrame({"model": name, "fpr": fpr, "tpr": tpr, "threshold": thresh}))
    pd.concat(rows, ignore_index=True).to_csv(csv_path, index=False)
    logger.warning("Matplotlib unavailable; saved ROC curve points as CSV instead: %s", csv_path)
    return csv_path


def _save_pr_points_as_csv(curves: Sequence[tuple[str, Sequence[int], Sequence[float]]], output: Path) -> Path:
    csv_path = output.with_suffix(".csv")
    rows = []
    for name, y_true, y_score in curves:
        precision, recall, thresh = precision_recall_curve(y_true, y_score)
        thresh = np.append(thresh, np.nan)  # thresholds has len(precision) - 1 entries
        rows.append(pd.DataFrame({"model": name, "precision": precision, "recall": recall, "threshold": thresh}))
    pd.concat(rows, ignore_index=True).to_csv(csv_path, index=False)
    logger.warning("Matplotlib unavailable; saved PR curve points as CSV instead: %s", csv_path)
    return csv_path


def save_roc_curve(
    curves: Sequence[tuple[str, Sequence[int], Sequence[float]]],
    output_path: str | Path,
    title: str = "ROC Curve",
) -> Path:
    """Plot one or more ROC curves (e.g. SVM vs Random Forest) on one figure.

    ``curves`` is a list of ``(model_name, y_true, y_score)`` tuples so
    several models can be overlaid on the same plot for direct comparison.
    """

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return _save_roc_points_as_csv(curves, output)

    fig, ax = plt.subplots(figsize=(5, 5))
    for name, y_true, y_score in curves:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def save_pr_curve(
    curves: Sequence[tuple[str, Sequence[int], Sequence[float]]],
    output_path: str | Path,
    title: str = "Precision-Recall Curve",
) -> Path:
    """Plot one or more Precision-Recall curves on one figure.

    PR curves matter more than ROC when the positive class (Violence) is
    rare in the deployment distribution, even though RWF-2000 itself is
    class-balanced - see the "Dataset" discussion in the report.
    """

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return _save_pr_points_as_csv(curves, output)

    fig, ax = plt.subplots(figsize=(5, 5))
    for name, y_true, y_score in curves:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


@dataclass
class ThresholdAnalysisResult:
    thresholds: np.ndarray
    precision: np.ndarray
    recall: np.ndarray
    f1: np.ndarray
    best_threshold_for_recall: float
    best_threshold_f1: float


def threshold_analysis(
    labels: Sequence[int] | np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    min_recall: float = 0.9,
) -> ThresholdAnalysisResult:
    """Sweep the decision threshold instead of using the default 0.5.

    In a security context, missing a real violent event (False Negative) is
    far more costly than one extra false alarm (False Positive), so the
    operating threshold should usually be chosen to guarantee a minimum
    Recall, accepting a lower Precision in exchange. This returns:
      - the threshold that reaches ``min_recall`` (if any), which trades
        Precision for Recall;
      - the threshold that maximizes F1, as a neutral reference point.
    """

    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    thresholds = np.linspace(0.01, 0.99, 99)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        preds = (probabilities >= t).astype(int)
        precisions.append(precision_score(labels, preds, zero_division=0))
        recalls.append(recall_score(labels, preds, zero_division=0))
        f1s.append(f1_score(labels, preds, zero_division=0))

    precisions, recalls, f1s = np.array(precisions), np.array(recalls), np.array(f1s)

    feasible = np.where(recalls >= min_recall)[0]
    best_threshold_for_recall = float(thresholds[feasible[-1]]) if len(feasible) else float(thresholds[np.argmax(recalls)])
    best_threshold_f1 = float(thresholds[int(np.argmax(f1s))])

    return ThresholdAnalysisResult(
        thresholds=thresholds,
        precision=precisions,
        recall=recalls,
        f1=f1s,
        best_threshold_for_recall=best_threshold_for_recall,
        best_threshold_f1=best_threshold_f1,
    )


def mcnemar_test(
    labels: Sequence[int] | np.ndarray,
    predictions_a: Sequence[int] | np.ndarray,
    predictions_b: Sequence[int] | np.ndarray,
) -> tuple[float, float]:
    """McNemar's test for comparing two classifiers on the *same* test set.

    Returns ``(statistic, p_value)``. A small p-value (< 0.05) means the
    difference between model A and model B is unlikely to be due to chance
    - required before claiming "model A is better than model B" from a
    single accuracy number.
    """

    from statsmodels.stats.contingency_tables import mcnemar

    labels = np.asarray(labels)
    predictions_a = np.asarray(predictions_a)
    predictions_b = np.asarray(predictions_b)

    a_correct = predictions_a == labels
    b_correct = predictions_b == labels

    only_a_correct = int(np.sum(a_correct & ~b_correct))
    only_b_correct = int(np.sum(~a_correct & b_correct))
    both_correct = int(np.sum(a_correct & b_correct))
    both_wrong = int(np.sum(~a_correct & ~b_correct))

    table = [[both_correct, only_a_correct], [only_b_correct, both_wrong]]
    result = mcnemar(table, exact=(only_a_correct + only_b_correct) < 25, correction=True)
    return float(result.statistic), float(result.pvalue)
