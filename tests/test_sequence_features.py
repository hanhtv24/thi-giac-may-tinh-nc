from pathlib import Path

import cv2
import numpy as np

from src.data.dataset import DatasetScanner
from src.features.cnn_extractor import CNNFeatureExtractor
from src.pipeline.sequence_features import (
    SequenceFeatureDataset,
    SequenceFeatureExtractionPipeline,
    pool_mean,
    pool_mean_std,
    pool_max,
    pool_sequence_dataset,
)
from src.preprocessing.frame_extractor import FrameExtractor


class FakeModel:
    def __init__(self, feature_size: int = 8) -> None:
        self.feature_size = feature_size

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        # Distinct per-frame values so pooling strategies are distinguishable.
        return np.arange(batch.shape[0] * self.feature_size, dtype=np.float32).reshape(
            batch.shape[0], self.feature_size
        )


def make_sample_video(path: Path, frames: int = 8, w: int = 64, h: int = 48, fps: int = 5) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for index in range(frames):
        image = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(image, str(index), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(image)
    writer.release()


def test_sequence_pipeline_extract_and_save(tmp_path: Path) -> None:
    train_dir = tmp_path / "raw" / "train"
    test_dir = tmp_path / "raw" / "test"
    for base in (train_dir, test_dir):
        (base / "Fight").mkdir(parents=True, exist_ok=True)
        (base / "NonFight").mkdir(parents=True, exist_ok=True)

    make_sample_video(train_dir / "Fight" / "fight_1.mp4")
    make_sample_video(train_dir / "NonFight" / "nonfight_1.mp4")

    scanner = DatasetScanner(train_dir=train_dir, test_dir=test_dir)
    frame_extractor = FrameExtractor(num_frames=4, image_size=32)
    cnn_extractor = CNNFeatureExtractor(
        input_size=32,
        model_factory=lambda: FakeModel(feature_size=8),
        preprocess_input=lambda batch: batch,
    )
    pipeline = SequenceFeatureExtractionPipeline(
        dataset_scanner=scanner,
        frame_extractor=frame_extractor,
        cnn_extractor=cnn_extractor,
        output_dir=tmp_path / "features",
        num_frames=4,
    )

    dataset = pipeline.extract_split("train")
    assert dataset.features.shape == (2, 4, 8)
    assert dataset.labels == ["Fight", "NonFight"]

    output_path = pipeline.extract_and_save("train")
    assert output_path.exists()

    loaded = SequenceFeatureDataset.load(output_path)
    assert loaded.features.shape == (2, 4, 8)


def test_pooling_strategies_shapes_and_values() -> None:
    seq = np.array(
        [
            [1.0, 10.0],
            [3.0, 10.0],
            [5.0, 10.0],
        ]
    )

    assert np.allclose(pool_mean(seq), [3.0, 10.0])
    assert np.allclose(pool_max(seq), [5.0, 10.0])
    mean_std = pool_mean_std(seq)
    assert mean_std.shape == (4,)
    assert np.allclose(mean_std[:2], [3.0, 10.0])
    assert np.allclose(mean_std[2:], [np.std(seq[:, 0]), 0.0])


def test_pool_sequence_dataset() -> None:
    dataset = SequenceFeatureDataset(
        features=np.stack([np.ones((3, 2)), np.zeros((3, 2))]),
        labels=["Fight", "NonFight"],
        video_paths=["a.mp4", "b.mp4"],
    )
    pooled = pool_sequence_dataset(dataset, "mean")
    assert pooled.shape == (2, 2)
    assert np.allclose(pooled[0], [1.0, 1.0])
    assert np.allclose(pooled[1], [0.0, 0.0])
