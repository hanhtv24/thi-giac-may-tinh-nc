from pathlib import Path

import cv2
import joblib
import numpy as np

from src.features.cnn_extractor import CNNFeatureExtractor
from src.pipeline.predict import VideoPredictor, predict_video_from_config
from src.preprocessing.frame_extractor import FrameExtractor
from src.config import Config


def make_sample_video(path: Path, frames: int = 8, w: int = 64, h: int = 48, fps: int = 5) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for index in range(frames):
        image = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(image, str(index), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(image)
    writer.release()


class FakeModel:
    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        scores = np.linspace(0.2, 0.8, batch.shape[0], dtype=np.float32)
        return np.column_stack([1.0 - scores, scores])


class FakeCNNModel:
    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        return np.ones((batch.shape[0], 8), dtype=np.float32)


def test_video_predictor_aggregates_frame_probabilities(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    make_sample_video(video_path)

    predictor = VideoPredictor(
        frame_extractor=FrameExtractor(num_frames=4, image_size=32),
        cnn_extractor=CNNFeatureExtractor(
            input_size=32,
            model_factory=lambda: FakeCNNModel(),
            preprocess_input=lambda batch: batch,
        ),
        model=FakeModel(),
        model_name="svm",
    )

    result = predictor.predict(video_path)

    assert result.video_path.endswith("sample.mp4")
    assert result.predicted_label in {"Violence", "Non-Violence"}
    assert len(result.frame_probabilities) == 4
    assert 0.0 <= result.confidence <= 1.0


def test_predict_video_from_config_with_saved_model(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    make_sample_video(video_path)

    svm_model = FakeModel()
    rf_model = FakeModel()
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    joblib.dump(svm_model, model_dir / "svm_pipeline.joblib")
    joblib.dump(rf_model, model_dir / "random_forest.joblib")

    cfg = Config(
        dataset={"train_dir": "data/raw/train", "test_dir": "data/raw/test"},
        preprocessing={"num_frames": 4, "image_size": 32},
        cnn={"model_name": "MobileNetV2", "weights": "imagenet", "input_size": 32},
        feature_extraction={"output_dir": "data/features"},
        model={"test_size": 0.2, "random_state": 42},
    )

    result = predict_video_from_config(
        cfg,
        video_path,
        model_name="svm",
        model_dir=model_dir,
        cnn_extractor=CNNFeatureExtractor(
            input_size=32,
            model_factory=lambda: FakeCNNModel(),
            preprocess_input=lambda batch: batch,
        ),
    )
    assert result.video_path.endswith("sample.mp4")
    assert len(result.frame_probabilities) == 4