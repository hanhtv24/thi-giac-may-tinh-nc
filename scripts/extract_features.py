"""Thin wrapper: ``python scripts/extract_features.py [args]`` is equivalent
to ``python main.py extract-features [args]``."""

import sys

from main import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "extract-features", *sys.argv[1:]]
    main()
