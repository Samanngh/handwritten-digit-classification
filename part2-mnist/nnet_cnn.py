"""Run the single-cnn digit classifier."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_digits import main


if __name__ == "__main__":
    main(default_model='single-cnn')
