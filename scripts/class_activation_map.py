"""Qualitative error analysis via Class Activation Mapping (CAM).

Why CAM and not "Grad-CAM": the CNN backbone is used purely as a frozen
feature extractor with GlobalAveragePooling before a *separate* SVM /
Random Forest classifier (not a differentiable softmax head), so classic
Grad-CAM (which backprops through the network's own classification layer)
does not apply directly. The architecture - GAP over the last conv feature
maps, followed by a linear read-out - is exactly the setting the original
CAM paper (Zhou et al., CVPR 2016) was designed for:

    CAM(x, y) = sum_k w_k * A_k(x, y)

where ``A_k`` is the last conv layer's k-th channel and ``w_k`` is the
weight the downstream linear classifier assigns to that (GAP-pooled)
channel. This is exact when the SVM uses a *linear* kernel; for RBF-SVM or
Random Forest, ``feature_importances_`` / a linear probe are used as an
approximation, which is technically weaker and must be stated as such in
the report (see docs/report/04_thuc_nghiem.md, mục "Grad-CAM").

Usage:
    python scripts/class_activation_map.py --video path/to/clip.mp4 \
        --model-dir models --model svm --output results/figures/cam

Requires TensorFlow (same as the rest of the CNN feature extraction path).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.config import load_config
from src.pipeline.train import load_trained_models
from src.preprocessing.frame_extractor import FrameExtractor


def get_linear_weights(model) -> np.ndarray:
    """Extract per-feature weights from the trained classifier.

    Exact for a linear-kernel SVM pipeline (``coef_`` on the SVC step).
    Approximate for RBF-SVM / Random Forest (falls back to
    ``feature_importances_`` if available, otherwise raises).
    """

    inner = model
    if hasattr(model, "named_steps"):  # sklearn Pipeline (StandardScaler + SVC)
        inner = model.named_steps.get("svc", model)

    if hasattr(inner, "coef_"):
        return np.asarray(inner.coef_).ravel()
    if hasattr(inner, "feature_importances_"):
        return np.asarray(inner.feature_importances_).ravel()
    raise ValueError(
        "Model has neither coef_ (linear SVM) nor feature_importances_ (Random Forest); "
        "CAM requires a linear read-out over the pooled CNN features."
    )


def build_cam_submodel(model_name: str, weights: str, input_size: int):
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2, ResNet50

    ctor = {"MobileNetV2": MobileNetV2, "ResNet50": ResNet50}[model_name]
    full_model = ctor(weights=weights, include_top=False, pooling=None, input_shape=(input_size, input_size, 3))
    # Last conv feature map (before GAP) + a GAP output, both from the same backbone.
    last_conv = full_model.output
    gap = tf.keras.layers.GlobalAveragePooling2D()(last_conv)
    return tf.keras.Model(inputs=full_model.input, outputs=[last_conv, gap])


def compute_cam(conv_features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``conv_features``: (H, W, C). ``weights``: (C,). Returns (H, W) CAM."""

    cam = np.tensordot(conv_features, weights[: conv_features.shape[-1]], axes=([2], [0]))
    cam = np.maximum(cam, 0)  # ReLU, as in the original CAM formulation
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def overlay_cam_on_frame(frame_rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    cam_resized = cv2.resize(cam, (frame_rgb.shape[1], frame_rgb.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(frame_rgb, 0.6, heatmap_rgb, 0.4, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CAM overlays for a video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--model", default="svm", choices=["svm", "random_forest"])
    parser.add_argument("--output", default="results/figures/cam")
    parser.add_argument("--num-frames-to-plot", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    svm_model, rf_model = load_trained_models(args.model_dir)
    model = svm_model if args.model == "svm" else rf_model
    weights = get_linear_weights(model)

    frame_extractor = FrameExtractor(
        num_frames=cfg.preprocessing.get("num_frames", 16), image_size=cfg.preprocessing.get("image_size", 224)
    )
    frames = frame_extractor.sample_frames(args.video)
    if not frames:
        raise SystemExit(f"No frames sampled from {args.video}")

    submodel = build_cam_submodel(
        cfg.cnn.get("model_name", "MobileNetV2"), cfg.cnn.get("weights", "imagenet"), cfg.cnn.get("input_size", 224)
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    indices = np.linspace(0, len(frames) - 1, num=min(args.num_frames_to_plot, len(frames)), dtype=int)
    for i, idx in enumerate(indices):
        frame = frames[idx]
        batch = np.expand_dims(frame.astype(np.float32), axis=0)
        conv_features, _ = submodel.predict(batch, verbose=0)
        cam = compute_cam(conv_features[0], weights)
        overlay = overlay_cam_on_frame(frame, cam)

        out_path = output_dir / f"{Path(args.video).stem}_frame{idx:03d}_cam.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
