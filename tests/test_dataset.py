from pathlib import Path

from src.data.dataset import DatasetScanner


def test_dataset_scanner_returns_empty_lists_for_missing_dirs(tmp_path: Path) -> None:
    scanner = DatasetScanner(tmp_path / "train", tmp_path / "test")
    scans = scanner.scan()

    assert scans["train"] == []
    assert scans["test"] == []
