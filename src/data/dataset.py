from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

Item = Tuple[Path, str]

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


class DatasetScanner:
    """Scan a dataset directory laid out as ``<split>/<label>/<video>``.

    Expected structure::

        data/raw/train/Fight/*.mp4
        data/raw/train/NonFight/*.mp4
        data/raw/test/Fight/*.mp4
        data/raw/test/NonFight/*.mp4

    Missing directories are treated as empty splits rather than errors, so
    the CLI can still run (and report zero videos) before the dataset has
    been downloaded.
    """

    def __init__(self, train_dir: str | Path, test_dir: str | Path) -> None:
        self.train_dir = Path(train_dir)
        self.test_dir = Path(test_dir)

    @staticmethod
    def _scan_split(split_dir: Path) -> List[Tuple[Path, str]]:
        items: List[Tuple[Path, str]] = []
        if not split_dir.exists():
            logger.warning("Dataset split directory not found: %s", split_dir)
            return items

        for label_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label = label_dir.name
            videos = sorted(
                p for p in label_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS
            )
            for video_path in videos:
                items.append((video_path, label))
        return items

    def scan(self) -> Dict[str, List[Tuple[Path, str]]]:
        """Return ``{"train": [(path, label), ...], "test": [...]}``."""

        return {
            "train": self._scan_split(self.train_dir),
            "test": self._scan_split(self.test_dir),
        }


def split_train_val(
    items: List[Item], val_ratio: float = 0.2, seed: int = 42
) -> Tuple[List[Item], List[Item]]:
    """Stratified split of the *training* split into (train, val).

    RWF-2000 (and this project's original code) only ships ``train`` and
    ``test`` (called ``val`` upstream) folders. Selecting hyperparameters or
    model checkpoints directly against the test set leaks test information
    into model selection, which invalidates any comparison against
    published numbers (e.g. the 87.25% Flow Gated Network baseline). This
    carves out an internal validation set from the training videos only,
    stratified by label and split at the *video* level (never at the frame
    level, which would leak frames of the same video across splits).
    """

    from sklearn.model_selection import train_test_split

    if not items:
        return [], []

    labels = [label for _, label in items]
    train_items, val_items = train_test_split(
        items, test_size=val_ratio, random_state=seed, stratify=labels
    )
    return train_items, val_items


__all__ = ["DatasetScanner", "split_train_val"]
