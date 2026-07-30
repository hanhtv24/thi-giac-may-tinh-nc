from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2


@dataclass
class VideoMeta:
    """Basic metadata read from a video file."""

    path: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration: float


def read_video_meta(video_path: str | Path) -> VideoMeta:
    """Open a video with OpenCV and return its basic metadata.

    Raises:
        IOError: if the video cannot be opened.
    """

    p = Path(video_path)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Cannot open video: {p}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (frame_count / fps) if fps > 0 else 0.0
    cap.release()

    return VideoMeta(
        path=str(p),
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        duration=duration,
    )


__all__ = ["VideoMeta", "read_video_meta"]
