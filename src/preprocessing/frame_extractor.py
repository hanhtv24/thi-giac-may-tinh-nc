from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


def resize_and_center_crop(frame: np.ndarray, size: int) -> np.ndarray:
    """Resize the shorter side to ``size`` then center-crop to ``size x size``.

    Plain ``cv2.resize(frame, (size, size))`` distorts the aspect ratio,
    which introduces a spurious per-video bias when RWF-2000 clips come in
    many different resolutions. Resize-shortest-side + center-crop keeps
    the geometry of the scene intact.
    """

    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return cv2.resize(frame, (size, size))

    scale = size / min(h, w)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    top = (new_h - size) // 2
    left = (new_w - size) // 2
    return resized[top : top + size, left : left + size]


class FrameExtractor:
    def __init__(self, num_frames: int = 16, image_size: int = 224, save_dir: Optional[str] = None):
        self.num_frames = int(num_frames)
        self.image_size = int(image_size)
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def sample_frames(self, video_path: str | Path) -> List[np.ndarray]:
        p = Path(video_path)
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            logger.error("Failed to open video %s", p)
            raise IOError(f"Cannot open video: {p}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total == 0:
            cap.release()
            logger.warning("Video reports 0 frames, skipping: %s", p)
            return []

        # Deduplicate indices for very short videos (fewer frames than
        # requested) instead of silently returning < num_frames frames.
        indices = sorted(set(np.linspace(0, total - 1, num=self.num_frames, dtype=int).tolist()))

        frames = []
        saved = 0
        for saved_idx, idx in enumerate(tqdm(indices, desc=f"Reading {p.name}", unit="frame")):
            # Seek directly to the target frame instead of decoding every
            # frame sequentially - this avoids ~9x wasted decode work when
            # sampling 16 frames out of a ~150-frame clip.
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to read frame %d from %s", idx, p)
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = resize_and_center_crop(frame, self.image_size)
            frames.append(frame)

            if self.save_dir:
                out_path = self.save_dir / f"{p.stem}_f{saved:03d}.jpg"
                cv2.imwrite(str(out_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                saved += 1

        cap.release()

        if len(frames) < self.num_frames:
            logger.warning(
                "Only sampled %d/%d frames from %s (short video or decode errors)",
                len(frames),
                self.num_frames,
                p,
            )
        return frames


__all__ = ["FrameExtractor", "resize_and_center_crop"]
