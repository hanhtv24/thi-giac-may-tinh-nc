import numpy as np

from src.preprocessing.augmentation import ClipAugmentor, jitter_sample_indices


def make_frames(n: int = 6, h: int = 40, w: int = 40) -> list[np.ndarray]:
    frames = []
    for i in range(n):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :5] = 255  # a distinctive stripe on the left edge
        frames.append(frame)
    return frames


def test_clip_augmentor_applies_same_flip_to_every_frame() -> None:
    augmentor = ClipAugmentor(image_size=32, hflip_prob=1.0, crop_scale=(1.0, 1.0), seed=0)
    frames = make_frames(n=5)

    augmented = augmentor(frames)

    assert len(augmented) == 5
    assert all(f.shape == (32, 32, 3) for f in augmented)
    # With hflip_prob=1.0 the left stripe must move to the right edge in
    # every single frame - consistently, not independently per frame.
    for frame in augmented:
        assert frame[:, -5:].mean() > frame[:, :5].mean()


def test_clip_augmentor_no_flip_is_deterministic_with_seed() -> None:
    augmentor_a = ClipAugmentor(image_size=32, hflip_prob=0.0, crop_scale=(1.0, 1.0), seed=42)
    augmentor_b = ClipAugmentor(image_size=32, hflip_prob=0.0, crop_scale=(1.0, 1.0), seed=42)
    frames = make_frames(n=3)

    out_a = augmentor_a(frames)
    out_b = augmentor_b(frames)

    for fa, fb in zip(out_a, out_b):
        assert np.array_equal(fa, fb)


def test_clip_augmentor_empty_input() -> None:
    augmentor = ClipAugmentor(image_size=32)
    assert augmentor([]) == []


def test_jitter_sample_indices_length_and_bounds() -> None:
    indices = jitter_sample_indices(total_frames=150, num_frames=16, max_jitter_ratio=0.1, seed=0)
    assert len(indices) <= 16
    assert all(0 <= idx < 150 for idx in indices)
    assert indices == sorted(indices)
