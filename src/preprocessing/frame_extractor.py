from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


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
            return []
        indices = np.linspace(0, max(total - 1, 0), num=self.num_frames, dtype=int)
        frames = []
        idx_set = set(indices.tolist())
        current = 0
        pbar = tqdm(total=total, desc=f"Reading {p.name}", unit="frame")
        saved = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if current in idx_set:
                # resize and convert BGR->RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (self.image_size, self.image_size))
                frames.append(frame)
                if self.save_dir:
                    out_path = self.save_dir / f"{p.stem}_f{saved:03d}.jpg"
                    cv2.imwrite(str(out_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    saved += 1
            current += 1
            pbar.update(1)
        pbar.close()
        cap.release()
        return frames


__all__ = ["FrameExtractor"]
