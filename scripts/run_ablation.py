"""Run the ablation studies required by Chapter 4 (Bảng 4.2, 4.3, 4.4) in
one command instead of hand-editing config.yaml and re-running the CLI
several times.

Three ablations, selectable with --study:
  num_frames   -- Bảng 4.2: {8, 16, 32, 64} frames/video
  backbone     -- Bảng 4.4: {MobileNetV2, ResNet50}
  pooling      -- Bảng 4.3: {mean, max, mean_std} aggregation strategies
                  (uses the sequence-feature pipeline, no re-extraction of
                  frames needed once the sequence features are cached)

Usage:
    python scripts/run_ablation.py --study num_frames --config configs/config.yaml
    python scripts/run_ablation.py --study backbone
    python scripts/run_ablation.py --study pooling

Every run appends one row to results/metrics/ablation_<study>.csv so the
study can be stopped and resumed.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.dataset import DatasetScanner
from src.features.cnn_extractor import CNNFeatureExtractor
from src.models.random_forest_model import build_random_forest_pipeline
from src.models.svm_model import build_svm_pipeline
from src.pipeline.extract_features import FeatureExtractionPipeline
from src.pipeline.sequence_features import (
    POOLING_STRATEGIES,
    SequenceFeatureExtractionPipeline,
    pool_sequence_dataset,
)
from src.pipeline.train import encode_labels
from src.preprocessing.frame_extractor import FrameExtractor
from src.evaluation.metrics import evaluate_binary_classifier


def _fit_and_eval(x_train, y_train, x_test, y_test) -> dict:
    svm = build_svm_pipeline()
    svm.fit(x_train, y_train)
    result = evaluate_binary_classifier("SVM", svm, x_test, y_test)
    return {
        "accuracy": result.accuracy,
        "precision": result.precision,
        "recall": result.recall,
        "f1_score": result.f1_score,
        "roc_auc": result.roc_auc,
    }


def run_num_frames_ablation(cfg, values: list[int], output_path: Path) -> None:
    rows = []
    for num_frames in values:
        t0 = time.perf_counter()
        scanner = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"])
        frame_extractor = FrameExtractor(num_frames=num_frames, image_size=cfg.preprocessing.get("image_size", 224))
        cnn_extractor = CNNFeatureExtractor(
            model_name=cfg.cnn.get("model_name", "MobileNetV2"),
            weights=cfg.cnn.get("weights", "imagenet"),
            input_size=cfg.cnn.get("input_size", 224),
        )
        pipeline = FeatureExtractionPipeline(scanner, frame_extractor, cnn_extractor, output_dir=f"data/features/nf_{num_frames}")
        train_ds = pipeline.extract_split("train")
        test_ds = pipeline.extract_split("test")

        metrics = _fit_and_eval(
            train_ds.features, encode_labels(train_ds.labels), test_ds.features, encode_labels(test_ds.labels)
        )
        metrics.update({"num_frames": num_frames, "elapsed_s": time.perf_counter() - t0})
        rows.append(metrics)
        print(metrics)

    pd.DataFrame(rows).to_csv(output_path, index=False)


def run_backbone_ablation(cfg, values: list[str], output_path: Path) -> None:
    rows = []
    for backbone in values:
        t0 = time.perf_counter()
        scanner = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"])
        frame_extractor = FrameExtractor(
            num_frames=cfg.preprocessing.get("num_frames", 16), image_size=cfg.preprocessing.get("image_size", 224)
        )
        cnn_extractor = CNNFeatureExtractor(model_name=backbone, weights="imagenet", input_size=cfg.cnn.get("input_size", 224))
        pipeline = FeatureExtractionPipeline(scanner, frame_extractor, cnn_extractor, output_dir=f"data/features/bb_{backbone}")
        train_ds = pipeline.extract_split("train")
        test_ds = pipeline.extract_split("test")

        metrics = _fit_and_eval(
            train_ds.features, encode_labels(train_ds.labels), test_ds.features, encode_labels(test_ds.labels)
        )
        metrics.update({"backbone": backbone, "elapsed_s": time.perf_counter() - t0})
        rows.append(metrics)
        print(metrics)

    pd.DataFrame(rows).to_csv(output_path, index=False)


def run_pooling_ablation(cfg, feature_dir: Path, output_path: Path) -> None:
    from src.pipeline.sequence_features import SequenceFeatureDataset

    train_seq = SequenceFeatureDataset.load(feature_dir / "train_sequence_features.pkl")
    test_seq = SequenceFeatureDataset.load(feature_dir / "test_sequence_features.pkl")

    y_train = encode_labels(train_seq.labels)
    y_test = encode_labels(test_seq.labels)

    rows = []
    for strategy in POOLING_STRATEGIES:
        x_train = pool_sequence_dataset(train_seq, strategy)
        x_test = pool_sequence_dataset(test_seq, strategy)
        metrics = _fit_and_eval(x_train, y_train, x_test, y_test)
        metrics["pooling_strategy"] = strategy
        rows.append(metrics)
        print(metrics)

    pd.DataFrame(rows).to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablation studies for Chapter 4")
    parser.add_argument("--study", required=True, choices=["num_frames", "backbone", "pooling"])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--feature-dir", default="data/features", help="Only used by --study pooling")
    parser.add_argument("--output-dir", default="results/metrics")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.study == "num_frames":
        run_num_frames_ablation(cfg, [8, 16, 32, 64], output_dir / "ablation_num_frames.csv")
    elif args.study == "backbone":
        run_backbone_ablation(cfg, ["MobileNetV2", "ResNet50"], output_dir / "ablation_backbone.csv")
    elif args.study == "pooling":
        run_pooling_ablation(cfg, Path(args.feature_dir), output_dir / "ablation_pooling.csv")


if __name__ == "__main__":
    main()
