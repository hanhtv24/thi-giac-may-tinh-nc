from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _import_tf():
    try:
        import tensorflow as tf  # noqa: F401
        from tensorflow import keras
    except ImportError as exc:  # pragma: no cover - exercised only without TensorFlow
        raise RuntimeError(
            "TensorFlow is required for the temporal head (BiLSTM). "
            "Install it in Python 3.11/3.12: pip install tensorflow"
        ) from exc
    return keras


def build_bilstm_head(
    input_timesteps: int,
    feature_dim: int,
    hidden_units: int = 64,
    dropout: float = 0.3,
) -> Any:
    """Build a lightweight BiLSTM classification head.

    This is deliberately shallow (single BiLSTM layer + small dense head):
    the CNN backbone stays frozen and only produces a (T, feature_dim)
    embedding sequence per video, so this head has very few parameters to
    train and converges in a few minutes on CPU even for a few thousand
    training sequences.

    Used to empirically demonstrate that mean-pooling the frame embeddings
    (the project's original baseline) discards useful temporal information,
    by comparing this head's accuracy against mean/max/mean+std pooling
    baselines (see ``docs/EXPERIMENTS_RUNBOOK.md``, ablation E-09).
    """

    keras = _import_tf()
    layers = keras.layers

    inputs = layers.Input(shape=(input_timesteps, feature_dim), name="frame_embeddings")
    x = layers.Masking()(inputs)
    x = layers.Bidirectional(layers.LSTM(hidden_units))(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="violence_probability")(x)

    model = keras.Model(inputs, outputs, name="bilstm_temporal_head")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def train_temporal_head(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 16,
    patience: int = 5,
) -> Any:
    """Train the BiLSTM head with early stopping on validation AUC."""

    keras = _import_tf()
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=patience, restore_best_weights=True
        )
    ]
    return model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )


def predict_temporal_head(model: Any, X: np.ndarray) -> np.ndarray:
    """Return the positive-class (Violence) probability for each sequence."""

    return np.asarray(model.predict(X, verbose=0)).ravel()


def save_temporal_head(model: Any, path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)
    return output_path


def load_temporal_head(path: str | Path) -> Any:
    keras = _import_tf()
    return keras.models.load_model(Path(path))


__all__ = [
    "build_bilstm_head",
    "train_temporal_head",
    "predict_temporal_head",
    "save_temporal_head",
    "load_temporal_head",
]
