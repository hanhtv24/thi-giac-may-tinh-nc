from pathlib import Path

import cv2
import numpy as np

from src.data.dataset import DatasetScanner
from src.features.cnn_extractor import CNNFeatureExtractor
from src.features.motion_extractor import MotionFeatureExtractor
from src.pipeline.two_stream import TwoStreamFeatureExtractionPipeline
from src.preprocessing.frame_extractor import FrameExtractor


class FakeModel:
    def __init__(self, feature_size: int = 8) -> None:
        self.feature_size = feature_size

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        return np.full((batch.shape[0], self.feature_size), 1.0, dtype=np.float32)


def make_sample_video(path: Path, frames: int = 8, w: int = 64, h: int = 48, fps: int = 5) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for index in range(frames):
        image = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.rectangle(image, (index * 3, 5), (index * 3 + 8, 15), (255, 255, 255), -1)
        writer.write(image)
    writer.release()


def test_two_stream_pipeline_extract_and_save(tmp_path: Path) -> None:
    train_dir = tmp_path / "raw" / "train"
    test_dir = tmp_path / "raw" / "test"
    for base in (train_dir, test_dir):
        (base / "Fight").mkdir(parents=True, exist_ok=True)
        (base / "NonFight").mkdir(parents=True, exist_ok=True)

    make_sample_video(train_dir / "Fight" / "fight_1.mp4")
    make_sample_video(train_dir / "NonFight" / "nonfight_1.mp4")

    scanner = DatasetScanner(train_dir=train_dir, test_dir=test_dir)
    frame_extractor = FrameExtractor(num_frames=4, image_size=32)
    appearance_extractor = CNNFeatureExtractor(
        input_size=32,
        model_factory=lambda: FakeModel(feature_size=8),
        preprocess_input=lambda batch: batch,
    )
    motion_extractor = MotionFeatureExtractor(appearance_extractor, mode="frame_diff")

    pipeline = TwoStreamFeatureExtractionPipeline(
        dataset_scanner=scanner,
        frame_extractor=frame_extractor,
        appearance_extractor=appearance_extractor,
        motion_extractor=motion_extractor,
        output_dir=tmp_path / "features",
    )

    dataset = pipeline.extract_split("train")
    # appearance (8) concat motion (8) = 16-dim vector per video
    assert dataset.features.shape == (2, 16)
    assert dataset.labels == ["Fight", "NonFight"]
    assert np.allclose(dataset.features[:, :8], 1.0)
    assert np.allclose(dataset.features[:, 8:], 1.0)

    output_path = pipeline.extract_and_save("train")
    assert output_path.exists()
    assert output_path.name == "train_features_twostream.pkl"
