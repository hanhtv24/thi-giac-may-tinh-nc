from pathlib import Path

from src.data.dataset import DatasetScanner


def test_dataset_scanner_returns_empty_lists_for_missing_dirs(tmp_path: Path) -> None:
    scanner = DatasetScanner(tmp_path / "train", tmp_path / "test")
    scans = scanner.scan()

    assert scans["train"] == []
    assert scans["test"] == []


def test_split_train_val_is_stratified_and_disjoint() -> None:
    from src.data.dataset import split_train_val
    from pathlib import Path

    items = [(Path(f"video_{i}.mp4"), "Fight" if i % 2 == 0 else "NonFight") for i in range(20)]

    train_items, val_items = split_train_val(items, val_ratio=0.2, seed=0)

    assert len(train_items) == 16
    assert len(val_items) == 4
    assert set(train_items).isdisjoint(set(val_items))

    val_labels = [label for _, label in val_items]
    assert val_labels.count("Fight") == val_labels.count("NonFight")
