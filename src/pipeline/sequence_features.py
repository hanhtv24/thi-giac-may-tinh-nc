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
from src.features.cnn_extractor import CNNFeatureExtractor
from src.preprocessing.frame_extractor import FrameExtractor

logger = logging.getLogger(__name__)


@dataclass
class SequenceFeatureDataset:
    """Per-frame (not mean-pooled) feature sequences for one dataset split.

    ``features`` has shape ``(num_videos, num_frames, feature_dim)``. This
    is the raw material needed for:
      - pooling-strategy ablation (mean / max / mean+std / learned BiLSTM),
      - the temporal head in ``src/models/temporal_head.py``.

    Videos are padded/truncated to a fixed ``num_frames`` so the array is
    rectangular; in practice ``FrameExtractor`` already returns a fixed
    count for most videos, but very short clips can yield fewer frames.
    """

    features: np.ndarray
    labels: list[str]
    video_paths: list[str]

    def to_dict(self) -> dict:
        return {"features": self.features, "labels": self.labels, "video_paths": self.video_paths}

    @classmethod
    def from_dict(cls, data: dict) -> "SequenceFeatureDataset":
        return cls(
            features=np.asarray(data.get("features", np.empty((0, 0, 0), dtype=np.float32))),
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
    def load(cls, path: str | Path) -> "SequenceFeatureDataset":
        with Path(path).open("rb") as handle:
            data = pickle.load(handle)
        return cls.from_dict(data)


def _pad_or_truncate(seq: np.ndarray, target_len: int) -> np.ndarray:
    n, dim = seq.shape[0], seq.shape[1]
    if n == target_len:
        return seq
    if n > target_len:
        return seq[:target_len]
    pad = np.zeros((target_len - n, dim), dtype=seq.dtype)
    return np.vstack([seq, pad])


class SequenceFeatureExtractionPipeline:
    """Like ``FeatureExtractionPipeline`` but keeps the full per-frame
    embedding sequence instead of mean-pooling it into one vector."""

    def __init__(
        self,
        dataset_scanner: DatasetScanner,
        frame_extractor: FrameExtractor,
        cnn_extractor: CNNFeatureExtractor,
        output_dir: str | Path = "data/features",
        num_frames: int = 16,
    ) -> None:
        self.dataset_scanner = dataset_scanner
        self.frame_extractor = frame_extractor
        self.cnn_extractor = cnn_extractor
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_frames = num_frames

    def extract_split(self, split: str) -> SequenceFeatureDataset:
        scans = self.dataset_scanner.scan()
        items = scans.get(split, [])
        sequences: list[np.ndarray] = []
        labels: list[str] = []
        video_paths: list[str] = []

        for video_path, label in tqdm(items, desc=f"Extracting sequences ({split})", unit="video"):
            try:
                frames = self.frame_extractor.sample_frames(video_path)
                if not frames:
                    logger.warning("Skipping %s because no frames were sampled", video_path)
                    continue
                frame_features = self.cnn_extractor.extract_frame_features(frames)
            except Exception as exc:  # pragma: no cover - defensive logging for corrupted videos
                logger.exception("Failed to extract sequence from %s: %s", video_path, exc)
                continue

            sequences.append(_pad_or_truncate(np.asarray(frame_features, dtype=np.float32), self.num_frames))
            labels.append(label)
            video_paths.append(str(video_path))

        if not sequences:
            return SequenceFeatureDataset(features=np.empty((0, self.num_frames, 0), dtype=np.float32), labels=[], video_paths=[])

        return SequenceFeatureDataset(features=np.stack(sequences), labels=labels, video_paths=video_paths)

    def extract_and_save(self, split: str = "train") -> Path:
        dataset = self.extract_split(split)
        output_path = self.output_dir / f"{split}_sequence_features.pkl"
        dataset.save(output_path)
        logger.info("Saved %s sequence features to %s", split, output_path)
        return output_path


def build_sequence_pipeline(cfg: Config, output_dir: str | Path | None = None) -> SequenceFeatureExtractionPipeline:
    dataset = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"])
    num_frames = cfg.preprocessing.get("num_frames", 16)
    frame_extractor = FrameExtractor(num_frames=num_frames, image_size=cfg.preprocessing.get("image_size", 224))
    cnn_cfg = cfg.cnn
    cnn_extractor = CNNFeatureExtractor(
        model_name=cnn_cfg.get("model_name", "MobileNetV2"),
        weights=cnn_cfg.get("weights", "imagenet"),
        input_size=cnn_cfg.get("input_size", 224),
    )
    resolved_output_dir = output_dir or cfg.feature_extraction.get("output_dir", "data/features")
    return SequenceFeatureExtractionPipeline(dataset, frame_extractor, cnn_extractor, output_dir=resolved_output_dir, num_frames=num_frames)


def extract_sequences_for_splits(pipeline: SequenceFeatureExtractionPipeline, split: str = "all") -> list[Path]:
    splits: Iterable[str] = ("train", "test") if split == "all" else (split,)
    return [pipeline.extract_and_save(name) for name in splits]


# ---------------------------------------------------------------------------
# Pooling strategies (ablation E-09: mean vs max vs mean+std vs learned head)
# ---------------------------------------------------------------------------

def pool_mean(seq: np.ndarray) -> np.ndarray:
    """Reproduces the project's original baseline aggregation."""

    return seq.mean(axis=0)


def pool_max(seq: np.ndarray) -> np.ndarray:
    return seq.max(axis=0)


def pool_mean_std(seq: np.ndarray) -> np.ndarray:
    """Mean + per-dimension standard deviation, doubling the vector size.

    Std captures how much each channel *varies* across the 16 sampled
    frames - a cheap, non-learned proxy for "how much motion happened"
    that plain mean-pooling throws away entirely.
    """

    return np.concatenate([seq.mean(axis=0), seq.std(axis=0)])


POOLING_STRATEGIES = {
    "mean": pool_mean,
    "max": pool_max,
    "mean_std": pool_mean_std,
}


def pool_sequence_dataset(dataset: SequenceFeatureDataset, strategy: str) -> "np.ndarray":
    if strategy not in POOLING_STRATEGIES:
        raise ValueError(f"Unknown pooling strategy: {strategy}. Choices: {list(POOLING_STRATEGIES)}")
    fn = POOLING_STRATEGIES[strategy]
    return np.vstack([fn(seq) for seq in dataset.features]) if len(dataset.features) else np.empty((0, 0))


__all__ = [
    "SequenceFeatureDataset",
    "SequenceFeatureExtractionPipeline",
    "build_sequence_pipeline",
    "extract_sequences_for_splits",
    "pool_mean",
    "pool_max",
    "pool_mean_std",
    "POOLING_STRATEGIES",
    "pool_sequence_dataset",
]
