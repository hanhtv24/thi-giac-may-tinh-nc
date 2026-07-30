from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging

import joblib
import numpy as np

from src.config import Config
from src.features.cnn_extractor import CNNFeatureExtractor
from src.models.random_forest_model import build_random_forest_pipeline
from src.models.svm_model import build_svm_pipeline
from src.pipeline.train import load_trained_models
from src.preprocessing.frame_extractor import FrameExtractor


logger = logging.getLogger(__name__)


@dataclass
class VideoPredictionResult:
    video_path: str
    predicted_label: str
    confidence: float
    video_probability: float
    frame_probabilities: list[float]
    model_name: str


def _positive_class_probability(model: object, features: np.ndarray) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        raise AttributeError("The selected model does not support predict_proba")
    probabilities = model.predict_proba(features)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("predict_proba must return a two-class probability matrix")
    return probabilities[:, 1]


def _display_label(prediction: int) -> str:
    return "Violence" if prediction == 1 else "Non-Violence"


class VideoPredictor:
    """Predict a single video by aggregating frame probabilities."""

    def __init__(
        self,
        frame_extractor: FrameExtractor,
        cnn_extractor: CNNFeatureExtractor,
        model: object,
        model_name: str,
    ) -> None:
        self.frame_extractor = frame_extractor
        self.cnn_extractor = cnn_extractor
        self.model = model
        self.model_name = model_name

    def predict(self, video_path: str | Path) -> VideoPredictionResult:
        """Predict Violence / Non-Violence for a single video.

        The classifier (SVM / Random Forest) is fit in ``src/pipeline/train.py``
        on *video-level* feature vectors obtained by mean-pooling all sampled
        frame embeddings (see ``CNNFeatureExtractor.extract_video_feature``).
        To stay statistically consistent with training, the final decision
        here is made on the exact same kind of vector: the mean of the
        per-frame embeddings, NOT on individual per-frame embeddings.

        Per-frame probabilities are still computed and returned, but only as
        a *qualitative* visualization aid (e.g. to plot a "violence score
        over time" chart in the demo UI). They must not be used to derive
        the final label, because the model was never fit on individual
        frame vectors and its probability estimates at that granularity are
        not calibrated.
        """

        frames = self.frame_extractor.sample_frames(video_path)
        if not frames:
            raise ValueError(f"No frames were sampled from video: {video_path}")

        frame_features = self.cnn_extractor.extract_frame_features(frames)
        if frame_features.size == 0:
            raise ValueError(f"No features extracted from video: {video_path}")

        video_feature = frame_features.mean(axis=0, keepdims=True)
        video_probability = float(_positive_class_probability(self.model, video_feature)[0])

        # Qualitative-only, see docstring above.
        frame_probabilities = _positive_class_probability(self.model, frame_features)

        predicted_label = _display_label(int(video_probability >= 0.5))
        confidence = video_probability if predicted_label == "Violence" else 1.0 - video_probability
        return VideoPredictionResult(
            video_path=str(video_path),
            predicted_label=predicted_label,
            confidence=confidence,
            video_probability=video_probability,
            frame_probabilities=[float(value) for value in frame_probabilities],
            model_name=self.model_name,
        )


def build_video_predictor(
    cfg: Config,
    model_name: str,
    model_dir: str | Path = "models",
    cnn_extractor: CNNFeatureExtractor | None = None,
) -> VideoPredictor:
    frame_extractor = FrameExtractor(
        num_frames=cfg.preprocessing.get("num_frames", 16),
        image_size=cfg.preprocessing.get("image_size", 224),
    )
    cnn_extractor = cnn_extractor or CNNFeatureExtractor(
        model_name=cfg.cnn.get("model_name", "MobileNetV2"),
        weights=cfg.cnn.get("weights", "imagenet"),
        input_size=cfg.cnn.get("input_size", 224),
    )
    svm_model, rf_model = load_trained_models(model_dir)
    if model_name == "svm":
        model = svm_model
    elif model_name == "random_forest":
        model = rf_model
    else:
        raise ValueError(f"Unsupported prediction model: {model_name}")
    return VideoPredictor(frame_extractor=frame_extractor, cnn_extractor=cnn_extractor, model=model, model_name=model_name)


def predict_video_from_config(
    cfg: Config,
    video_path: str | Path,
    model_name: str = "svm",
    model_dir: str | Path = "models",
    cnn_extractor: CNNFeatureExtractor | None = None,
) -> VideoPredictionResult:
    predictor = build_video_predictor(cfg, model_name=model_name, model_dir=model_dir, cnn_extractor=cnn_extractor)
    return predictor.predict(video_path)


__all__ = ["VideoPredictionResult", "VideoPredictor", "build_video_predictor", "predict_video_from_config"]