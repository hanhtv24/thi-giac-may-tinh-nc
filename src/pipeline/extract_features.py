from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging
import pickle
from typing import Iterable

import numpy as np
from tqdm import tqdm

from src.config import Config
from src.data.dataset import DatasetScanner
from src.preprocessing.frame_extractor import FrameExtractor
from src.features.cnn_extractor import CNNFeatureExtractor


logger = logging.getLogger(__name__)


@dataclass
class FeatureDataset:
    """Container for extracted features and metadata."""

    features: np.ndarray
    labels: list[str]
    video_paths: list[str]

    def to_dict(self) -> dict:
        return {
            "features": self.features,
            "labels": self.labels,
            "video_paths": self.video_paths,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureDataset":
        return cls(
            features=np.asarray(data.get("features", np.empty((0, 0), dtype=np.float32))),
            labels=list(data.get("labels", [])),
            video_paths=list(data.get("video_paths", [])),
        )

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as handle:
            pickle.dump(self.to_dict(), handle)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "FeatureDataset":
        with Path(path).open("rb") as handle:
            data = pickle.load(handle)
        return cls.from_dict(data)


class FeatureExtractionPipeline:
    """Extract and persist video-level CNN features."""

    def __init__(
        self,
        dataset_scanner: DatasetScanner,
        frame_extractor: FrameExtractor,
        cnn_extractor: CNNFeatureExtractor,
        output_dir: str | Path = "data/features",
    ) -> None:
        self.dataset_scanner = dataset_scanner
        self.frame_extractor = frame_extractor
        self.cnn_extractor = cnn_extractor
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_split(self, split: str) -> FeatureDataset:
        """Extract features for one dataset split."""

        scans = self.dataset_scanner.scan()
        items = scans.get(split, [])
        features: list[np.ndarray] = []
        labels: list[str] = []
        video_paths: list[str] = []

        for video_path, label in tqdm(items, desc=f"Extracting features ({split})", unit="video"):
            try:
                frames = self.frame_extractor.sample_frames(video_path)
                if not frames:
                    logger.warning("Skipping %s because no frames were sampled", video_path)
                    continue
                vector = self.cnn_extractor.extract_video_feature(frames)
            except Exception as exc:  # pragma: no cover - defensive logging for corrupted videos
                logger.exception("Failed to extract features from %s: %s", video_path, exc)
                continue

            features.append(np.asarray(vector, dtype=np.float32))
            labels.append(label)
            video_paths.append(str(video_path))

        if not features:
            return FeatureDataset(
                features=np.empty((0, 0), dtype=np.float32),
                labels=[],
                video_paths=[],
            )

        return FeatureDataset(
            features=np.vstack(features),
            labels=labels,
            video_paths=video_paths,
        )

    def extract_and_save(self, split: str = "train") -> Path:
        """Extract features for a split and persist them to disk."""

        dataset = self.extract_split(split)
        output_path = self.output_dir / f"{split}_features.pkl"
        dataset.save(output_path)
        logger.info("Saved %s features to %s", split, output_path)
        return output_path


def build_default_feature_pipeline(
    cfg: Config,
    output_dir: str | Path | None = None,
) -> FeatureExtractionPipeline:
    """Build a feature extraction pipeline from the project config."""

    dataset = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"])
    frame_extractor = FrameExtractor(
        num_frames=cfg.preprocessing.get("num_frames", 16),
        image_size=cfg.preprocessing.get("image_size", 224),
    )
    cnn_cfg = cfg.cnn
    cnn_extractor = CNNFeatureExtractor(
        model_name=cnn_cfg.get("model_name", "MobileNetV2"),
        weights=cnn_cfg.get("weights", "imagenet"),
        input_size=cnn_cfg.get("input_size", 224),
    )
    resolved_output_dir = output_dir or cfg.feature_extraction.get("output_dir", "data/features")
    return FeatureExtractionPipeline(dataset, frame_extractor, cnn_extractor, output_dir=resolved_output_dir)


def extract_features_for_splits(pipeline: FeatureExtractionPipeline, split: str = "all") -> list[Path]:
    """Extract features for one or both splits."""

    if split == "all":
        splits: Iterable[str] = ("train", "test")
    else:
        splits = (split,)
    return [pipeline.extract_and_save(name) for name in splits]


__all__ = [
    "FeatureDataset",
    "FeatureExtractionPipeline",
    "build_default_feature_pipeline",
    "extract_features_for_splits",
]