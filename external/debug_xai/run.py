"""Run from any working directory without installing lrp_editing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from debug_xai.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
