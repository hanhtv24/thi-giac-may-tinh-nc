"""Measure end-to-end inference cost: per-stage latency, FPS, model size,
and peak memory - the numbers Chapter 4 / Bảng 4.1 (cost columns) and the
Accuracy-vs-FPS slide need, and which the original project had zero of.

Usage:
    python scripts/benchmark_latency.py --config configs/config.yaml \
        --model-dir models --num-videos 30

Writes results/metrics/latency_benchmark.csv with one row per stage
(frame_extraction, feature_extraction, classification, end_to_end) and a
summary row with FPS (= 1 / end_to_end_seconds_per_video, NOT frames/sec of
the raw video), model size on disk, and peak RSS memory during inference.
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path
from statistics import mean, stdev

import pandas as pd

from src.config import load_config
from src.data.dataset import DatasetScanner
from src.features.cnn_extractor import CNNFeatureExtractor
from src.pipeline.train import load_trained_models
from src.preprocessing.frame_extractor import FrameExtractor


def model_file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024) if path.exists() else float("nan")


def benchmark_video(
    video_path: Path,
    frame_extractor: FrameExtractor,
    cnn_extractor: CNNFeatureExtractor,
    model,
) -> dict:
    t0 = time.perf_counter()
    frames = frame_extractor.sample_frames(video_path)
    t1 = time.perf_counter()

    if not frames:
        return {}

    features = cnn_extractor.extract_frame_features(frames)
    video_feature = features.mean(axis=0, keepdims=True)
    t2 = time.perf_counter()

    _ = model.predict_proba(video_feature)
    t3 = time.perf_counter()

    return {
        "video_path": str(video_path),
        "frame_extraction_s": t1 - t0,
        "feature_extraction_s": t2 - t1,
        "classification_s": t3 - t2,
        "end_to_end_s": t3 - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark inference latency/FPS/memory/model size")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--model", default="svm", choices=["svm", "random_forest"])
    parser.add_argument("--num-videos", type=int, default=30)
    parser.add_argument("--output", default="results/metrics/latency_benchmark.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    scanner = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"])
    scans = scanner.scan()
    videos = [path for path, _ in (scans.get("test") or scans.get("train") or [])][: args.num_videos]

    if not videos:
        raise SystemExit(
            "No videos found to benchmark. Populate data/raw/{train,test} first "
            "(see README.md / docs/EXPERIMENTS_RUNBOOK.md)."
        )

    frame_extractor = FrameExtractor(
        num_frames=cfg.preprocessing.get("num_frames", 16), image_size=cfg.preprocessing.get("image_size", 224)
    )
    cnn_extractor = CNNFeatureExtractor(
        model_name=cfg.cnn.get("model_name", "MobileNetV2"),
        weights=cfg.cnn.get("weights", "imagenet"),
        input_size=cfg.cnn.get("input_size", 224),
    )
    svm_model, rf_model = load_trained_models(args.model_dir)
    model = svm_model if args.model == "svm" else rf_model

    tracemalloc.start()
    rows = []
    for video_path in videos:
        row = benchmark_video(video_path, frame_extractor, cnn_extractor, model)
        if row:
            rows.append(row)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if not rows:
        raise SystemExit("Benchmark produced no rows (all videos failed to decode).")

    df = pd.DataFrame(rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    model_path = Path(args.model_dir) / (
        "svm_pipeline.joblib" if args.model == "svm" else "random_forest.joblib"
    )
    summary = {
        "model": args.model,
        "num_videos": len(rows),
        "mean_end_to_end_s": mean(df["end_to_end_s"]),
        "std_end_to_end_s": stdev(df["end_to_end_s"]) if len(df) > 1 else 0.0,
        "fps_videos_per_s": 1.0 / mean(df["end_to_end_s"]),
        "mean_frame_extraction_s": mean(df["frame_extraction_s"]),
        "mean_feature_extraction_s": mean(df["feature_extraction_s"]),
        "mean_classification_s": mean(df["classification_s"]),
        "model_size_mb": model_file_size_mb(model_path),
        "peak_memory_mb": peak_bytes / (1024 * 1024),
    }
    summary_path = output_path.with_name(output_path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nPer-video timings saved to {output_path}")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
