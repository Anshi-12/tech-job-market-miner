"""Runtime data paths for local and hosted environments."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LOCAL = ROOT / "data/local/part2"
RUNTIME = ROOT / "data/runtime/part2"

DEFAULT = LOCAL if LOCAL.exists() else RUNTIME

INPUT_DIR = Path(
    os.environ.get("PART2_INPUT_DIR", str(DEFAULT))
).resolve()
