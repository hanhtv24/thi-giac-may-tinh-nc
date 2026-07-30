from pathlib import Path

import numpy as np

from src.evaluation.metrics import (
    mcnemar_test,
    save_pr_curve,
    save_roc_curve,
    threshold_analysis,
)


def test_save_roc_curve_creates_file(tmp_path: Path) -> None:
    y_true = [0, 0, 1, 1, 0, 1, 1, 0]
    y_score_a = [0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.6, 0.4]
    y_score_b = [0.2, 0.3, 0.6, 0.7, 0.4, 0.55, 0.5, 0.45]

    output = save_roc_curve([("A", y_true, y_score_a), ("B", y_true, y_score_b)], tmp_path / "roc.png")
    assert output.exists()


def test_save_pr_curve_creates_file(tmp_path: Path) -> None:
    y_true = [0, 0, 1, 1, 0, 1, 1, 0]
    y_score = [0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.6, 0.4]

    output = save_pr_curve([("A", y_true, y_score)], tmp_path / "pr.png")
    assert output.exists()


def test_threshold_analysis_recall_priority() -> None:
    # Perfectly separable scores: negatives near 0, positives near 1.
    labels = [0] * 20 + [1] * 20
    probabilities = list(np.linspace(0.0, 0.3, 20)) + list(np.linspace(0.7, 1.0, 20))

    result = threshold_analysis(labels, probabilities, min_recall=0.95)

    # The 20 positive scores start at 0.7, so any threshold up to ~0.71
    # still keeps recall >= 0.95 (at most one positive sample missed).
    assert result.best_threshold_for_recall <= 0.72
    assert 0.0 < result.best_threshold_f1 < 1.0
    assert result.recall.max() >= 0.95


def test_mcnemar_test_identical_predictions_gives_high_p_value() -> None:
    labels = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    preds_a = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    preds_b = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]

    _, p_value = mcnemar_test(labels, preds_a, preds_b)
    assert p_value == 1.0


def test_mcnemar_test_different_predictions_runs() -> None:
    labels = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    preds_a = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]  # all correct
    preds_b = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # all wrong

    statistic, p_value = mcnemar_test(labels, preds_a, preds_b)
    assert statistic >= 0
    assert 0.0 <= p_value <= 1.0
