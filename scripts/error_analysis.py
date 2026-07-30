"""Systematic error analysis: break misclassified test videos into FN/FP,
save a labeled contact-sheet image (4 frames per video) for a sample of
each so Chapter 4 doesn't just dump a metrics table (the report's original
sin, per the internal review).

Usage:
    python scripts/error_analysis.py --config configs/config.yaml \
        --feature-file data/features/test_features.pkl \
        --model-dir models --model svm --num-cases 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import load_config
from src.pipeline.extract_features import FeatureDataset
from src.pipeline.train import encode_labels, load_trained_models
from src.preprocessing.frame_extractor import FrameExtractor


def classify_errors(y_true: np.ndarray, y_pred: np.ndarray, video_paths: list[str]) -> dict:
    false_negatives = [p for p, t, pred in zip(video_paths, y_true, y_pred) if t == 1 and pred == 0]
    false_positives = [p for p, t, pred in zip(video_paths, y_true, y_pred) if t == 0 and pred == 1]
    return {"false_negatives": false_negatives, "false_positives": false_positives}


def save_contact_sheet(video_path: str, frame_extractor: FrameExtractor, output_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = frame_extractor.sample_frames(video_path)
    if not frames:
        return
    indices = np.linspace(0, len(frames) - 1, num=4, dtype=int)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, idx in zip(axes, indices):
        ax.imshow(frames[idx])
        ax.set_title(f"frame {idx}", fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="FN/FP breakdown + fail-case contact sheets")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--feature-file", default="data/features/test_features.pkl")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--model", default="svm", choices=["svm", "random_forest"])
    parser.add_argument("--num-cases", type=int, default=6)
    parser.add_argument("--output-dir", default="results/figures/fail_cases")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset = FeatureDataset.load(args.feature_file)
    y_true = encode_labels(dataset.labels)

    svm_model, rf_model = load_trained_models(args.model_dir)
    model = svm_model if args.model == "svm" else rf_model
    y_pred = model.predict(dataset.features)

    errors = classify_errors(y_true, y_pred, dataset.video_paths)
    print(f"False negatives (missed Violence): {len(errors['false_negatives'])}")
    print(f"False positives (false alarms):    {len(errors['false_positives'])}")

    frame_extractor = FrameExtractor(
        num_frames=cfg.preprocessing.get("num_frames", 16), image_size=cfg.preprocessing.get("image_size", 224)
    )
    output_dir = Path(args.output_dir)
    half = max(1, args.num_cases // 2)

    for i, video_path in enumerate(errors["false_negatives"][:half]):
        save_contact_sheet(
            video_path, frame_extractor, output_dir / f"fn_{i:02d}.png", f"FALSE NEGATIVE (missed Violence): {Path(video_path).name}"
        )
    for i, video_path in enumerate(errors["false_positives"][:half]):
        save_contact_sheet(
            video_path, frame_extractor, output_dir / f"fp_{i:02d}.png", f"FALSE POSITIVE (false alarm): {Path(video_path).name}"
        )

    print(f"Contact sheets saved to {output_dir}/")
    print("Next step: manually annotate each contact sheet with a failure reason")
    print("(occlusion / short violent action / crowd / lighting / sports-like motion)")
    print("and tabulate into docs/report/04_thuc_nghiem.md, mục 'Phân tích lỗi'.")


if __name__ == "__main__":
    main()
