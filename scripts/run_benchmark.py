#!/usr/bin/env python3
"""Run the rewardalgebra combinator calibration benchmark and export sample RL datasets."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rewardalgebra.cli import main

if __name__ == "__main__":
    main()
