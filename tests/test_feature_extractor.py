from pathlib import Path

import cv2
import numpy as np

from src.data.dataset import DatasetScanner
from src.features.cnn_extractor import CNNFeatureExtractor
from src.pipeline.extract_features import FeatureDataset, FeatureExtractionPipeline
from src.preprocessing.frame_extractor import FrameExtractor


def make_sample_video(path: Path, frames: int = 8, w: int = 64, h: int = 48, fps: int = 5) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for index in range(frames):
        image = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(image, str(index), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(image)
    writer.release()


class FakeModel:
    def __init__(self, feature_size: int = 8) -> None:
        self.feature_size = feature_size

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        return np.full((batch.shape[0], self.feature_size), 1.0, dtype=np.float32)


def test_cnn_feature_extractor_with_fake_backend() -> None:
    extractor = CNNFeatureExtractor(
        input_size=32,
        model_factory=lambda: FakeModel(feature_size=8),
        preprocess_input=lambda batch: batch,
    )
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(4)]

    frame_features = extractor.extract_frame_features(frames)
    video_feature = extractor.extract_video_feature(frames)

    assert frame_features.shape == (4, 8)
    assert video_feature.shape == (8,)
    assert np.allclose(video_feature, 1.0)


def test_feature_pipeline_extract_and_save(tmp_path: Path) -> None:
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
    pipeline = FeatureExtractionPipeline(
        dataset_scanner=scanner,
        frame_extractor=frame_extractor,
        cnn_extractor=cnn_extractor,
        output_dir=tmp_path / "features",
    )

    dataset = pipeline.extract_split("train")
    assert dataset.features.shape == (2, 8)
    assert dataset.labels == ["Fight", "NonFight"]

    output_path = pipeline.extract_and_save("train")
    assert output_path.exists()

    loaded = FeatureDataset.load(output_path)
    assert loaded.features.shape == (2, 8)
    assert loaded.video_paths[0].endswith("fight_1.mp4")