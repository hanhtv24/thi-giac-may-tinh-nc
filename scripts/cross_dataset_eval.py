"""Cross-dataset generalization: evaluate a model trained on RWF-2000
zero-shot on a different violence dataset (e.g. RLVS), with NO retraining.

Expects the target dataset laid out the same way as RWF-2000::

    <root>/Fight/*.mp4 (or NonFight/*.mp4)

or a train/test-style layout - pass --label-dirs to override the label
folder names if e.g. RLVS uses "Violence"/"NonViolence" instead.

Usage:
    python scripts/cross_dataset_eval.py --config configs/config.yaml \
        --target-dir data/external/RLVS --model-dir models --model svm
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data.dataset import DatasetScanner
from src.features.cnn_extractor import CNNFeatureExtractor
from src.pipeline.train import encode_labels, load_trained_models
from src.preprocessing.frame_extractor import FrameExtractor
from src.evaluation.metrics import evaluate_binary_classifier, save_confusion_matrix, save_model_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot cross-dataset evaluation")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--target-dir", required=True, help="Root of the external dataset (e.g. RLVS)")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--model", default="svm", choices=["svm", "random_forest"])
    parser.add_argument("--output-dir", default="results/metrics")
    args = parser.parse_args()

    cfg = load_config(args.config)
    target_root = Path(args.target_dir)

    # Reuse DatasetScanner by pointing both "train_dir" and "test_dir" at the
    # same external root and only using the "train" scan result - simplest
    # way to reuse the exact same Fight/NonFight folder-scanning logic.
    scanner = DatasetScanner(train_dir=target_root, test_dir=target_root)
    items = scanner.scan()["train"]
    if not items:
        raise SystemExit(f"No videos found under {target_root}. Check the folder layout (expects Fight/NonFight subfolders).")

    frame_extractor = FrameExtractor(
        num_frames=cfg.preprocessing.get("num_frames", 16), image_size=cfg.preprocessing.get("image_size", 224)
    )
    cnn_extractor = CNNFeatureExtractor(
        model_name=cfg.cnn.get("model_name", "MobileNetV2"),
        weights=cfg.cnn.get("weights", "imagenet"),
        input_size=cfg.cnn.get("input_size", 224),
    )

    features, labels = [], []
    for video_path, label in items:
        frames = frame_extractor.sample_frames(video_path)
        if not frames:
            continue
        features.append(cnn_extractor.extract_video_feature(frames))
        labels.append(label)

    x = np.vstack(features)
    y = encode_labels(labels)

    svm_model, rf_model = load_trained_models(args.model_dir)
    model = svm_model if args.model == "svm" else rf_model

    result = evaluate_binary_classifier(f"{args.model} (cross-dataset: {target_root.name})", model, x, y, split="cross_dataset")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_model_comparison([result], output_dir / f"cross_dataset_{target_root.name}.csv")
    save_confusion_matrix(
        result.confusion, output_dir / f"cross_dataset_{target_root.name}_confusion_matrix.png", f"Cross-dataset: {target_root.name}"
    )

    print(f"Accuracy on {target_root.name}: {result.accuracy:.4f}")
    print(f"Recall (Violence) on {target_root.name}: {result.recall:.4f}")
    print(f"Compare against in-domain (RWF-2000 test) accuracy to quantify the generalization gap.")


if __name__ == "__main__":
    main()
