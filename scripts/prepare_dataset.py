from src.data.dataset import DatasetScanner
from src.config import load_config


def main() -> None:
    cfg = load_config()
    scanner = DatasetScanner(cfg.dataset["train_dir"], cfg.dataset["test_dir"])
    scans = scanner.scan()
    print(f"train videos: {len(scans['train'])}")
    print(f"test videos: {len(scans['test'])}")


if __name__ == "__main__":
    main()
