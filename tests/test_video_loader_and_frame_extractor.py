import tempfile
from pathlib import Path
import cv2
import numpy as np
from src.data.video_loader import read_video_meta
from src.preprocessing.frame_extractor import FrameExtractor


def make_sample_video(path: Path, frames: int = 10, w: int = 64, h: int = 48, fps: int = 5):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(img, str(i), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        out.write(img)
    out.release()


def test_read_meta_and_extract(tmp_path: Path):
    vid = tmp_path / "sample.mp4"
    make_sample_video(vid)
    meta = read_video_meta(vid)
    assert meta.frame_count > 0
    fe = FrameExtractor(num_frames=4, image_size=32, save_dir=str(tmp_path / "frames"))
    frames = fe.sample_frames(vid)
    assert len(frames) == 4
    for f in frames:
        assert f.shape == (32, 32, 3)
