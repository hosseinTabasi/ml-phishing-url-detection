"""CLI wrapper around src.train.main (same pattern as download_data.py)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import main

if __name__ == "__main__":
    main()
