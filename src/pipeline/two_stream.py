from __future__ import annotations

from pathlib import Path
import logging
from typing import Iterable

import numpy as np
from tqdm import tqdm

from src.config import Config
from src.data.dataset import DatasetScanner
from src.features.cnn_extractor import CNNFeatureExtractor
from src.features.motion_extractor import MotionFeatureExtractor, concat_features
from src.pipeline.extract_features import FeatureDataset
from src.preprocessing.frame_extractor import FrameExtractor

logger = logging.getLogger(__name__)


class TwoStreamFeatureExtractionPipeline:
    """Appearance + motion late-fusion feature extraction.

    Produces the same :class:`~src.pipeline.extract_features.FeatureDataset`
    container as the original appearance-only pipeline (so it is a drop-in
    replacement for ``train.py``/``predict.py``), except each video's
    feature vector is ``concat([appearance_vector, motion_vector])`` instead
    of just ``appearance_vector``. This is the project's main research
    contribution: quantifying how much accuracy the appearance-only
    baseline leaves on the table by discarding temporal information.
    """

    def __init__(
        self,
        dataset_scanner: DatasetScanner,
        frame_extractor: FrameExtractor,
        appearance_extractor: CNNFeatureExtractor,
        motion_extractor: MotionFeatureExtractor,
        output_dir: str | Path = "data/features",
    ) -> None:
        self.dataset_scanner = dataset_scanner
        self.frame_extractor = frame_extractor
        self.appearance_extractor = appearance_extractor
        self.motion_extractor = motion_extractor
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_split(self, split: str) -> FeatureDataset:
        scans = self.dataset_scanner.scan()
        items = scans.get(split, [])
        features: list[np.ndarray] = []
        labels: list[str] = []
        video_paths: list[str] = []

        for video_path, label in tqdm(items, desc=f"Extracting two-stream features ({split})", unit="video"):
            try:
                frames = self.frame_extractor.sample_frames(video_path)
                if len(frames) < 2:
                    logger.warning("Skipping %s: need >= 2 frames for motion stream", video_path)
                    continue
                appearance_vec = self.appearance_extractor.extract_video_feature(frames)
                motion_vec = self.motion_extractor.extract_video_motion_feature(frames)
            except Exception as exc:  # pragma: no cover - defensive logging for corrupted videos
                logger.exception("Failed to extract two-stream features from %s: %s", video_path, exc)
                continue

            features.append(concat_features(appearance_vec, motion_vec).astype(np.float32))
            labels.append(label)
            video_paths.append(str(video_path))

        if not features:
            return FeatureDataset(features=np.empty((0, 0), dtype=np.float32), labels=[], video_paths=[])

        return FeatureDataset(features=np.vstack(features), labels=labels, video_paths=video_paths)

    def extract_and_save(self, split: str = "train") -> Path:
        dataset = self.extract_split(split)
        output_path = self.output_dir / f"{split}_features_twostream.pkl"
        dataset.save(output_path)
        logger.info("Saved %s two-stream features to %s", split, output_path)
        return output_path


def build_two_stream_pipeline(
    cfg: Config,
    motion_mode: str = "optical_flow",
    output_dir: str | Path | None = None,
) -> TwoStreamFeatureExtractionPipeline:
    dataset = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"])
    frame_extractor = FrameExtractor(
        num_frames=cfg.preprocessing.get("num_frames", 16),
        image_size=cfg.preprocessing.get("image_size", 224),
    )
    cnn_cfg = cfg.cnn
    appearance_extractor = CNNFeatureExtractor(
        model_name=cnn_cfg.get("model_name", "MobileNetV2"),
        weights=cnn_cfg.get("weights", "imagenet"),
        input_size=cnn_cfg.get("input_size", 224),
    )
    # Sharing the exact same trained backbone for the motion stream keeps
    # memory usage low and is standard practice for this kind of late-fusion
    # two-stream setup on CPU-only hardware.
    motion_extractor = MotionFeatureExtractor(appearance_extractor, mode=motion_mode)

    resolved_output_dir = output_dir or cfg.feature_extraction.get("output_dir", "data/features")
    return TwoStreamFeatureExtractionPipeline(
        dataset, frame_extractor, appearance_extractor, motion_extractor, output_dir=resolved_output_dir
    )


def extract_two_stream_for_splits(pipeline: TwoStreamFeatureExtractionPipeline, split: str = "all") -> list[Path]:
    splits: Iterable[str] = ("train", "test") if split == "all" else (split,)
    return [pipeline.extract_and_save(name) for name in splits]


__all__ = [
    "TwoStreamFeatureExtractionPipeline",
    "build_two_stream_pipeline",
    "extract_two_stream_for_splits",
]
