"""Thin wrapper: ``python scripts/extract_frames.py [args]`` is equivalent
to ``python main.py extract-frames [args]``."""

import sys

from main import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "extract-frames", *sys.argv[1:]]
    main()
