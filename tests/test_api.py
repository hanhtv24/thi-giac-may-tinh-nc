from pathlib import Path

import cv2
import joblib
import numpy as np
import yaml
from fastapi.testclient import TestClient

from src.api import app as api_module


class FakeCNNModel:
    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        return np.ones((batch.shape[0], 8), dtype=np.float32)


class FakeClassifier:
    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        scores = np.full(batch.shape[0], 0.8, dtype=np.float32)
        return np.column_stack([1.0 - scores, scores])


def make_sample_video(path: Path, frames: int = 8, w: int = 64, h: int = 48, fps: int = 5) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for index in range(frames):
        image = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(image, str(index), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(image)
    writer.release()


def test_predict_endpoint_returns_expected_shape(tmp_path: Path, monkeypatch) -> None:
    # Build a tiny fake config + fake trained models so the API can run
    # without TensorFlow or a real dataset.
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset": {"train_dir": "data/raw/train", "test_dir": "data/raw/test"},
                "preprocessing": {"num_frames": 4, "image_size": 32},
                "cnn": {"model_name": "MobileNetV2", "weights": "imagenet", "input_size": 32},
                "feature_extraction": {"output_dir": "data/features"},
                "model": {"test_size": 0.2, "random_state": 42},
            }
        ),
        encoding="utf-8",
    )

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    joblib.dump(FakeClassifier(), model_dir / "svm_pipeline.joblib")
    joblib.dump(FakeClassifier(), model_dir / "random_forest.joblib")

    video_path = tmp_path / "sample.mp4"
    make_sample_video(video_path)

    monkeypatch.setattr(api_module, "CONFIG_PATH", str(config_path))
    monkeypatch.setattr(api_module, "MODEL_DIR", str(model_dir))

    import src.pipeline.predict as predict_module

    original_cnn_extractor_cls = predict_module.CNNFeatureExtractor
    monkeypatch.setattr(
        predict_module,
        "CNNFeatureExtractor",
        lambda *a, **k: original_cnn_extractor_cls(
            input_size=32, model_factory=lambda: FakeCNNModel(), preprocess_input=lambda batch: batch
        ),
    )

    client = TestClient(api_module.app)
    with video_path.open("rb") as handle:
        response = client.post("/predict", files={"file": ("sample.mp4", handle, "video/mp4")}, params={"model": "svm"})

    assert response.status_code == 200
    body = response.json()
    assert body["predicted_label"] in {"Violence", "Non-Violence"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["frame_probabilities"]) == 4


def test_health_endpoint() -> None:
    client = TestClient(api_module.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
