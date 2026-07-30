from __future__ import annotations

import random
from typing import List, Tuple

import cv2
import numpy as np


class ClipAugmentor:
    """Spatial (+ light photometric) augmentation applied consistently
    across every frame of one video clip.

    A horizontal flip or a crop box decided independently per frame would
    corrupt apparent motion (a moving object would appear to jitter left
    and right for no reason), which is fatal for the motion stream in
    :mod:`src.features.motion_extractor`. All random choices are therefore
    made **once per clip** and re-used for every frame.
    """

    def __init__(
        self,
        image_size: int = 224,
        hflip_prob: float = 0.5,
        crop_scale: Tuple[float, float] = (0.8, 1.0),
        brightness_delta: float = 0.3,
        contrast_delta: float = 0.3,
        grayscale_prob: float = 0.1,
        seed: int | None = None,
    ) -> None:
        self.image_size = image_size
        self.hflip_prob = hflip_prob
        self.crop_scale = crop_scale
        self.brightness_delta = brightness_delta
        self.contrast_delta = contrast_delta
        self.grayscale_prob = grayscale_prob
        self._rng = random.Random(seed)

    def _sample_clip_params(self, h: int, w: int) -> dict:
        scale = self._rng.uniform(*self.crop_scale)
        crop_h, crop_w = int(h * scale), int(w * scale)
        crop_h, crop_w = max(1, min(crop_h, h)), max(1, min(crop_w, w))
        top = self._rng.randint(0, h - crop_h) if h > crop_h else 0
        left = self._rng.randint(0, w - crop_w) if w > crop_w else 0
        return {
            "flip": self._rng.random() < self.hflip_prob,
            "crop_box": (top, left, crop_h, crop_w),
            "brightness": 1.0 + self._rng.uniform(-self.brightness_delta, self.brightness_delta),
            "contrast": 1.0 + self._rng.uniform(-self.contrast_delta, self.contrast_delta),
            "grayscale": self._rng.random() < self.grayscale_prob,
        }

    def _apply_to_frame(self, frame: np.ndarray, params: dict) -> np.ndarray:
        top, left, crop_h, crop_w = params["crop_box"]
        cropped = frame[top : top + crop_h, left : left + crop_w]
        resized = cv2.resize(cropped, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

        if params["flip"]:
            resized = cv2.flip(resized, 1)

        frame_f = resized.astype(np.float32)
        frame_f = frame_f * params["contrast"] + (params["brightness"] - 1.0) * 127.5
        frame_f = np.clip(frame_f, 0, 255)

        if params["grayscale"]:
            gray = cv2.cvtColor(frame_f.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            frame_f = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)

        return frame_f.astype(np.uint8)

    def __call__(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        if not frames:
            return frames
        h, w = frames[0].shape[:2]
        params = self._sample_clip_params(h, w)
        return [self._apply_to_frame(frame, params) for frame in frames]


def jitter_sample_indices(
    total_frames: int, num_frames: int, max_jitter_ratio: float = 0.1, seed: int | None = None
) -> List[int]:
    """Uniformly sample ``num_frames`` indices from ``[0, total_frames)``,
    then perturb each by a small random offset (temporal jitter).

    Used only for the training split so the model does not always see the
    exact same 16 frames of a given video across epochs/experiments.
    """

    rng = random.Random(seed)
    if total_frames <= 0:
        return []
    base = np.linspace(0, max(total_frames - 1, 0), num=num_frames)
    max_jitter = max(1, int(total_frames * max_jitter_ratio / max(num_frames, 1)))
    jittered = [
        int(np.clip(idx + rng.randint(-max_jitter, max_jitter), 0, total_frames - 1)) for idx in base
    ]
    return sorted(set(jittered)) if len(set(jittered)) == num_frames else sorted(jittered)


__all__ = ["ClipAugmentor", "jitter_sample_indices"]
