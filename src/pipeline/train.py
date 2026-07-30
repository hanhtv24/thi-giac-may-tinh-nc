from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging
import joblib

import numpy as np
import pandas as pd

from src.config import Config
from src.evaluation.metrics import (
    BinaryEvaluationResult,
    evaluate_binary_classifier,
    save_confusion_matrix,
    save_model_comparison,
    save_pr_curve,
    save_roc_curve,
)
from src.models.random_forest_model import build_random_forest_pipeline
from src.models.svm_model import build_svm_pipeline
from src.pipeline.extract_features import FeatureDataset


logger = logging.getLogger(__name__)


LABEL_TO_INT = {
    "fight": 1,
    "violence": 1,
    "violent": 1,
    "nonfight": 0,
    "non-violence": 0,
    "nonviolence": 0,
    "non_violence": 0,
    "nonviolent": 0,
}


def normalize_label(label: str) -> str:
    return label.strip().lower().replace(" ", "").replace("_", "-")


def encode_labels(labels: list[str]) -> np.ndarray:
    encoded = []
    for label in labels:
        normalized = normalize_label(label)
        if normalized not in LABEL_TO_INT:
            raise ValueError(f"Unsupported label: {label}")
        encoded.append(LABEL_TO_INT[normalized])
    return np.asarray(encoded, dtype=np.int64)


@dataclass
class TrainedModels:
    svm_path: Path
    random_forest_path: Path


def load_feature_dataset(path: str | Path) -> FeatureDataset:
    feature_path = Path(path)
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")
    return FeatureDataset.load(feature_path)


def _validate_dataset(dataset: FeatureDataset, split_name: str) -> None:
    if dataset.features.size == 0 or not dataset.labels:
        raise ValueError(f"{split_name} feature dataset is empty")


def load_trained_models(model_dir: str | Path = "models") -> tuple[object, object]:
    """Load the saved SVM and Random Forest models from disk."""

    model_path = Path(model_dir)
    svm_path = model_path / "svm_pipeline.joblib"
    rf_path = model_path / "random_forest.joblib"
    if not svm_path.exists():
        raise FileNotFoundError(f"Missing trained SVM model: {svm_path}")
    if not rf_path.exists():
        raise FileNotFoundError(f"Missing trained Random Forest model: {rf_path}")
    return joblib.load(svm_path), joblib.load(rf_path)


def train_models_from_features(
    train_features: str | Path,
    test_features: str | Path,
    model_dir: str | Path = "models",
    random_state: int = 42,
) -> TrainedModels:
    """Train SVM and Random Forest models from saved feature datasets."""

    train_dataset = load_feature_dataset(train_features)
    test_dataset = load_feature_dataset(test_features)
    _validate_dataset(train_dataset, "Train")
    _validate_dataset(test_dataset, "Test")

    x_train = train_dataset.features
    y_train = encode_labels(train_dataset.labels)
    x_test = test_dataset.features
    y_test = encode_labels(test_dataset.labels)

    output_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    svm_model = build_svm_pipeline(random_state=random_state)
    rf_model = build_random_forest_pipeline(random_state=random_state)

    svm_model.fit(x_train, y_train)
    rf_model.fit(x_train, y_train)

    svm_path = output_dir / "svm_pipeline.joblib"
    rf_path = output_dir / "random_forest.joblib"
    joblib.dump(svm_model, svm_path)
    joblib.dump(rf_model, rf_path)

    logger.info("Saved SVM model to %s", svm_path)
    logger.info("Saved Random Forest model to %s", rf_path)

    # Keep a quick training-set check in logs for phase 3 visibility.
    logger.info("Train samples: %d | Test samples: %d", x_train.shape[0], x_test.shape[0])
    return TrainedModels(svm_path=svm_path, random_forest_path=rf_path)


def evaluate_models_from_features(
    train_features: str | Path,
    test_features: str | Path,
    model_dir: str | Path = "models",
    results_dir: str | Path = "results/metrics",
) -> list[BinaryEvaluationResult]:
    """Train and evaluate models, then persist comparison artifacts."""

    train_dataset = load_feature_dataset(train_features)
    test_dataset = load_feature_dataset(test_features)
    _validate_dataset(train_dataset, "Train")
    _validate_dataset(test_dataset, "Test")

    x_train = train_dataset.features
    y_train = encode_labels(train_dataset.labels)
    x_test = test_dataset.features
    y_test = encode_labels(test_dataset.labels)

    output_model_dir = Path(model_dir)
    output_model_dir.mkdir(parents=True, exist_ok=True)
    output_results_dir = Path(results_dir)
    output_results_dir.mkdir(parents=True, exist_ok=True)

    svm_model, rf_model = load_trained_models(output_model_dir)

    # Evaluate on both splits: comparing train-vs-test metrics is how
    # overfitting is diagnosed (a large gap = the model memorized the 1600
    # training clips instead of generalizing).
    svm_test = evaluate_binary_classifier("SVM", svm_model, x_test, y_test, split="test")
    rf_test = evaluate_binary_classifier("Random Forest", rf_model, x_test, y_test, split="test")
    svm_train = evaluate_binary_classifier("SVM", svm_model, x_train, y_train, split="train")
    rf_train = evaluate_binary_classifier("Random Forest", rf_model, x_train, y_train, split="train")

    all_results = [svm_test, rf_test, svm_train, rf_train]
    comparison_path = save_model_comparison(all_results, output_results_dir / "model_comparison.csv")

    save_confusion_matrix(svm_test.confusion, output_results_dir / "svm_confusion_matrix.png", "SVM Confusion Matrix (test)")
    save_confusion_matrix(
        rf_test.confusion, output_results_dir / "random_forest_confusion_matrix.png", "Random Forest Confusion Matrix (test)"
    )

    svm_proba = svm_model.predict_proba(x_test)[:, 1]
    rf_proba = rf_model.predict_proba(x_test)[:, 1]
    save_roc_curve(
        [("SVM", y_test, svm_proba), ("Random Forest", y_test, rf_proba)],
        output_results_dir / "roc_curve.png",
    )
    save_pr_curve(
        [("SVM", y_test, svm_proba), ("Random Forest", y_test, rf_proba)],
        output_results_dir / "pr_curve.png",
    )

    for result in (svm_test, rf_test):
        report_path = output_results_dir / f"{result.model_name.lower().replace(' ', '_')}_classification_report.txt"
        report_path.write_text(result.report, encoding="utf-8")

    logger.info("Saved model comparison to %s", comparison_path)
    logger.info(
        "Overfitting check - SVM: train acc=%.4f test acc=%.4f (gap=%.4f) | RF: train acc=%.4f test acc=%.4f (gap=%.4f)",
        svm_train.accuracy,
        svm_test.accuracy,
        svm_train.accuracy - svm_test.accuracy,
        rf_train.accuracy,
        rf_test.accuracy,
        rf_train.accuracy - rf_test.accuracy,
    )
    return all_results


def grid_search_svm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: dict | None = None,
    cv: int = 5,
    scoring: str = "f1",
    random_state: int = 42,
):
    """Grid-search SVM hyperparameters on the *training* split only.

    Must be called with a training set that does NOT include the held-out
    test videos (see ``scripts/make_val_split.py``) - otherwise the
    resulting "best" hyperparameters are chosen using test information,
    which invalidates the final comparison against published baselines.
    """

    from sklearn.model_selection import GridSearchCV

    param_grid = param_grid or {
        "svc__C": [0.1, 1, 10, 100],
        "svc__gamma": ["scale", 0.001, 0.01],
        "svc__kernel": ["rbf", "linear"],
    }
    search = GridSearchCV(
        build_svm_pipeline(random_state=random_state),
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    return search


def grid_search_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: dict | None = None,
    cv: int = 5,
    scoring: str = "f1",
    random_state: int = 42,
):
    """Grid-search Random Forest hyperparameters on the training split only."""

    from sklearn.model_selection import GridSearchCV

    param_grid = param_grid or {
        "n_estimators": [100, 300, 500],
        "max_depth": [None, 10, 20],
    }
    search = GridSearchCV(
        build_random_forest_pipeline(random_state=random_state),
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    return search


def save_grid_search_results(search, output_path: str | Path) -> Path:
    """Persist the full grid-search results table (every parameter
    combination tried, with mean/std CV score) - required to show the
    hyperparameter search was actually done, not just its final answer."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(search.cv_results_)
    results_df.to_csv(output, index=False)
    logger.info("Best params: %s (CV score=%.4f)", search.best_params_, search.best_score_)
    return output


__all__ = [
    "TrainedModels",
    "encode_labels",
    "evaluate_models_from_features",
    "grid_search_random_forest",
    "grid_search_svm",
    "load_feature_dataset",
    "normalize_label",
    "save_grid_search_results",
    "train_models_from_features",
]