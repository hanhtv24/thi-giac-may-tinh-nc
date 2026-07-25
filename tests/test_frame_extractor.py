from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.frame_extractor import FrameExtractor


def make_sample_video(path: Path, frames: int = 10, w: int = 64, h: int = 48, fps: int = 5) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for index in range(frames):
        image = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(image, str(index), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(image)
    writer.release()


def test_frame_extractor_samples_and_resizes_frames(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    make_sample_video(video_path)

    extractor = FrameExtractor(num_frames=4, image_size=32)
    frames = extractor.sample_frames(video_path)

    assert len(frames) == 4
    assert all(frame.shape == (32, 32, 3) for frame in frames)
