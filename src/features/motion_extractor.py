from __future__ import annotations

from typing import List
import logging

import cv2
import numpy as np

from src.features.cnn_extractor import CNNFeatureExtractor

logger = logging.getLogger(__name__)


def compute_frame_differences(frames: List[np.ndarray]) -> List[np.ndarray]:
    """Compute ``|f_t - f_{t-1}|`` for every consecutive pair of RGB frames.

    Returns ``len(frames) - 1`` difference frames with the same H x W x 3
    shape as the input, so they can be fed through the same CNN backbone
    used for the appearance stream.
    """

    if len(frames) < 2:
        return []

    diffs: List[np.ndarray] = []
    for prev, curr in zip(frames[:-1], frames[1:]):
        diff = cv2.absdiff(curr.astype(np.uint8), prev.astype(np.uint8))
        diffs.append(diff)
    return diffs


def compute_optical_flow_frames(frames: List[np.ndarray]) -> List[np.ndarray]:
    """Compute dense Farneback optical flow between consecutive frames.

    Each flow field (magnitude, angle) is encoded as a 3-channel HSV image
    (hue = flow direction, saturation = 255, value = normalized magnitude)
    and converted back to RGB, so it has the exact same shape/dtype as a
    normal video frame and can be pushed through the same CNN backbone.

    Uses ``cv2.calcOpticalFlowFarneback`` because it runs on CPU in a few
    milliseconds per frame pair, which keeps the whole pipeline usable
    without a GPU (unlike TV-L1, which is far more accurate but ~10x
    slower).
    """

    if len(frames) < 2:
        return []

    flow_frames: List[np.ndarray] = []
    prev_gray = cv2.cvtColor(frames[0].astype(np.uint8), cv2.COLOR_RGB2GRAY)

    hsv = np.zeros_like(frames[0], dtype=np.uint8)
    hsv[..., 1] = 255

    for frame in frames[1:]:
        curr_gray = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray,
            curr_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = angle * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        flow_frames.append(flow_rgb)
        prev_gray = curr_gray

    return flow_frames


class MotionFeatureExtractor:
    """Extract a video-level *motion* feature vector, complementing the
    appearance-only vector produced by :class:`CNNFeatureExtractor`.

    Mean-pooling appearance embeddings alone is invariant to frame order,
    so it cannot distinguish "two people standing close" from "two people
    fighting". This class encodes inter-frame motion (frame-difference or
    dense optical flow) as images and pushes them through the *same* CNN
    backbone, producing a motion embedding of the same dimensionality that
    can be concatenated with the appearance vector (late fusion).
    """

    def __init__(self, cnn_extractor: CNNFeatureExtractor, mode: str = "optical_flow") -> None:
        if mode not in {"frame_diff", "optical_flow"}:
            raise ValueError(f"Unsupported motion mode: {mode}")
        self.cnn_extractor = cnn_extractor
        self.mode = mode

    def compute_motion_frames(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        if self.mode == "frame_diff":
            return compute_frame_differences(frames)
        return compute_optical_flow_frames(frames)

    def extract_video_motion_feature(self, frames: List[np.ndarray]) -> np.ndarray:
        motion_frames = self.compute_motion_frames(frames)
        if not motion_frames:
            raise ValueError("Not enough frames to compute motion (need >= 2)")
        return self.cnn_extractor.extract_video_feature(motion_frames)


def concat_features(appearance: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """Late-fusion: concatenate appearance and motion vectors into one."""

    return np.concatenate([np.asarray(appearance).ravel(), np.asarray(motion).ravel()])


__all__ = [
    "compute_frame_differences",
    "compute_optical_flow_frames",
    "MotionFeatureExtractor",
    "concat_features",
]
