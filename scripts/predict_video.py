"""Thin wrapper: ``python scripts/predict_video.py --video path.mp4`` is
equivalent to ``python main.py predict --video path.mp4``."""

import sys

from main import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "predict", *sys.argv[1:]]
    main()
