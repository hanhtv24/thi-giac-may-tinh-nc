from pathlib import Path

import numpy as np

from src.pipeline.extract_features import FeatureDataset
from src.pipeline.train import encode_labels, evaluate_models_from_features, train_models_from_features


def make_feature_dataset(feature_size: int = 8) -> FeatureDataset:
    features = np.asarray(
        [
            np.zeros(feature_size, dtype=np.float32),
            np.ones(feature_size, dtype=np.float32),
            np.full(feature_size, 2.0, dtype=np.float32),
            np.full(feature_size, 3.0, dtype=np.float32),
        ]
    )
    labels = ["NonFight", "Fight", "NonFight", "Fight"]
    video_paths = ["a.mp4", "b.mp4", "c.mp4", "d.mp4"]
    return FeatureDataset(features=features, labels=labels, video_paths=video_paths)


def test_encode_labels_supports_project_labels() -> None:
    encoded = encode_labels(["Fight", "NonFight", "Violence", "Non-Violence"])
    assert encoded.tolist() == [1, 0, 1, 0]


def test_train_and_evaluate_models(tmp_path: Path) -> None:
    train_dataset = make_feature_dataset()
    test_dataset = make_feature_dataset()

    train_path = tmp_path / "train_features.pkl"
    test_path = tmp_path / "test_features.pkl"
    train_dataset.save(train_path)
    test_dataset.save(test_path)

    model_dir = tmp_path / "models"
    results_dir = tmp_path / "results"

    trained = train_models_from_features(train_path, test_path, model_dir=model_dir)
    assert trained.svm_path.exists()
    assert trained.random_forest_path.exists()

    results = evaluate_models_from_features(train_path, test_path, model_dir=model_dir, results_dir=results_dir)
    # 2 models (SVM, RF) x 2 splits (train, test) evaluated for overfitting diagnostics.
    assert len(results) == 4
    assert {r.split for r in results} == {"train", "test"}
    assert (results_dir / "model_comparison.csv").exists()
    assert (results_dir / "svm_classification_report.txt").exists()