"""Thin wrapper: ``python scripts/train_models.py [args]`` is equivalent
to ``python main.py train [args]``."""

import sys

from main import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "train", *sys.argv[1:]]
    main()
