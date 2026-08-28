"""Download the UCI PhiUSIIL zip and write stratified train/val/test CSVs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import prepare

if __name__ == "__main__":
    force = "--force" in sys.argv
    meta = prepare(force=force)
    print("status:", meta.get("status"))
    print("original_n:", meta.get("original_n"))
    print("used_n:", meta.get("used_n"))
    print("split_sizes:", meta.get("split_sizes"))
