from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import logging
import numpy as np


logger = logging.getLogger(__name__)


class PredictModel(Protocol):
    """Protocol for the loaded CNN backbone used in tests and runtime."""

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:  # pragma: no cover - protocol
        ...


PreprocessFn = Callable[[np.ndarray], np.ndarray]
ModelFactory = Callable[[], PredictModel]


@dataclass
class CNNBackend:
    model: PredictModel
    preprocess_input: PreprocessFn


class CNNFeatureExtractor:
    """Extract CNN-based feature vectors from sampled video frames."""

    def __init__(
        self,
        model_name: str = "MobileNetV2",
        weights: str = "imagenet",
        input_size: int = 224,
        pooling: str = "avg",
        model_factory: Optional[ModelFactory] = None,
        preprocess_input: Optional[PreprocessFn] = None,
    ) -> None:
        self.model_name = model_name
        self.weights = weights
        self.input_size = int(input_size)
        self.pooling = pooling
        self._model_factory = model_factory
        self._preprocess_input = preprocess_input
        self._model: Optional[PredictModel] = None

    def _load_default_backend(self) -> CNNBackend:
        try:
            from tensorflow.keras.applications import MobileNetV2, ResNet50
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
            from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
        except ImportError as exc:  # pragma: no cover - exercised only when TensorFlow is missing
            raise RuntimeError(
                "TensorFlow is required for default CNN feature extraction. "
                "Install TensorFlow on Python 3.11/3.12 or inject a fake backend for tests."
            ) from exc

        model_map = {
            "MobileNetV2": (MobileNetV2, mobilenet_preprocess),
            "ResNet50": (ResNet50, resnet_preprocess),
        }
        if self.model_name not in model_map:
            raise ValueError(f"Unsupported CNN model: {self.model_name}")

        model_ctor, preprocess_fn = model_map[self.model_name]
        model = model_ctor(
            weights=self.weights,
            include_top=False,
            pooling=self.pooling,
            input_shape=(self.input_size, self.input_size, 3),
        )
        return CNNBackend(model=model, preprocess_input=preprocess_fn)

    def _get_backend(self) -> CNNBackend:
        if self._model is not None:
            preprocess = self._preprocess_input or (lambda batch: batch)
            return CNNBackend(model=self._model, preprocess_input=preprocess)

        if self._model_factory is not None:
            self._model = self._model_factory()
            preprocess = self._preprocess_input or (lambda batch: batch)
            self._preprocess_input = preprocess
            return CNNBackend(model=self._model, preprocess_input=preprocess)

        backend = self._load_default_backend()
        self._model = backend.model
        self._preprocess_input = backend.preprocess_input
        logger.info("Loaded CNN backbone: %s", self.model_name)
        return backend

    def prepare_frames(self, frames: np.ndarray | list[np.ndarray]) -> np.ndarray:
        """Convert a frame list into a model-ready batch."""

        array = np.asarray(frames)
        if array.size == 0:
            return np.empty((0, self.input_size, self.input_size, 3), dtype=np.float32)
        if array.ndim != 4:
            raise ValueError("frames must have shape (n, height, width, channels)")
        return array.astype(np.float32)

    def extract_frame_features(self, frames: np.ndarray | list[np.ndarray]) -> np.ndarray:
        """Extract one feature vector per frame."""

        backend = self._get_backend()
        batch = self.prepare_frames(frames)
        if batch.shape[0] == 0:
            return np.empty((0, 0), dtype=np.float32)
        batch = backend.preprocess_input(batch)
        features = backend.model.predict(batch, verbose=0)
        return np.asarray(features)

    def extract_video_feature(self, frames: np.ndarray | list[np.ndarray]) -> np.ndarray:
        """Aggregate frame embeddings into a single video-level feature vector."""

        frame_features = self.extract_frame_features(frames)
        if frame_features.size == 0:
            raise ValueError("No frame features were extracted")
        return frame_features.mean(axis=0)


__all__ = ["CNNFeatureExtractor"]