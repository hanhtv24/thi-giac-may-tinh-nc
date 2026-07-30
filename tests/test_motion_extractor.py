import numpy as np

from src.features.cnn_extractor import CNNFeatureExtractor
from src.features.motion_extractor import (
    MotionFeatureExtractor,
    compute_frame_differences,
    compute_optical_flow_frames,
    concat_features,
)


class FakeModel:
    def __init__(self, feature_size: int = 8) -> None:
        self.feature_size = feature_size

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        return np.full((batch.shape[0], self.feature_size), 2.0, dtype=np.float32)


def make_moving_frames(n: int = 6, size: int = 32) -> list[np.ndarray]:
    frames = []
    for i in range(n):
        frame = np.zeros((size, size, 3), dtype=np.uint8)
        # A small bright square moving across the frame, so consecutive
        # frames actually differ (real videos have real motion).
        x = min(i * 4, size - 6)
        frame[4:10, x : x + 6] = 255
        frames.append(frame)
    return frames


def test_compute_frame_differences_shape_and_count() -> None:
    frames = make_moving_frames(n=6)
    diffs = compute_frame_differences(frames)

    assert len(diffs) == 5
    assert all(d.shape == frames[0].shape for d in diffs)
    # The moving square guarantees a non-zero difference between frames.
    assert any(d.sum() > 0 for d in diffs)


def test_compute_frame_differences_too_short() -> None:
    assert compute_frame_differences([make_moving_frames(1)[0]]) == []
    assert compute_frame_differences([]) == []


def test_compute_optical_flow_frames_shape_and_count() -> None:
    frames = make_moving_frames(n=6)
    flow_frames = compute_optical_flow_frames(frames)

    assert len(flow_frames) == 5
    assert all(f.shape == frames[0].shape for f in flow_frames)
    assert all(f.dtype == np.uint8 for f in flow_frames)


def test_motion_feature_extractor_frame_diff() -> None:
    cnn = CNNFeatureExtractor(
        input_size=32,
        model_factory=lambda: FakeModel(feature_size=8),
        preprocess_input=lambda batch: batch,
    )
    motion = MotionFeatureExtractor(cnn, mode="frame_diff")
    frames = make_moving_frames(n=6)

    vector = motion.extract_video_motion_feature(frames)

    assert vector.shape == (8,)
    assert np.allclose(vector, 2.0)


def test_motion_feature_extractor_optical_flow() -> None:
    cnn = CNNFeatureExtractor(
        input_size=32,
        model_factory=lambda: FakeModel(feature_size=8),
        preprocess_input=lambda batch: batch,
    )
    motion = MotionFeatureExtractor(cnn, mode="optical_flow")
    frames = make_moving_frames(n=6)

    vector = motion.extract_video_motion_feature(frames)

    assert vector.shape == (8,)


def test_motion_feature_extractor_rejects_unknown_mode() -> None:
    cnn = CNNFeatureExtractor(
        input_size=32,
        model_factory=lambda: FakeModel(feature_size=8),
        preprocess_input=lambda batch: batch,
    )
    try:
        MotionFeatureExtractor(cnn, mode="not_a_real_mode")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_concat_features() -> None:
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([4.0, 5.0])
    result = concat_features(a, b)
    assert result.shape == (5,)
    assert np.allclose(result, [1.0, 2.0, 3.0, 4.0, 5.0])
