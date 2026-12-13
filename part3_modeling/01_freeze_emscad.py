"""Create the permanent, stratified EMSCAD evaluation split."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scratch import stratified_split

SEED = 42
DATA = ROOT / "data" / "raw" / "fake_job_postings.csv"
OUT = ROOT / "data" / "eval" / "frozen_emscad_indices.json"


def main():
    if not DATA.exists():
        raise FileNotFoundError(DATA)
    df = pd.read_csv(DATA)
    train_idx, test_idx = stratified_split(df["fraudulent"].to_numpy(), 0.2, SEED)
    record = {
        "dataset": DATA.name,
        "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "n_rows": len(df),
        "target": "fraudulent",
        "seed": SEED,
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        existing = json.loads(OUT.read_text())
        if existing != record:
            raise RuntimeError("Frozen EMSCAD split already exists and does not match. Review manually; do not overwrite.")
        print("Frozen split already sealed:", OUT)
    else:
        OUT.write_text(json.dumps(record, indent=2) + "\n")
        print("Created frozen split:", OUT)
    print("Train rows:", len(train_idx), "Test rows:", len(test_idx))
    print("Train fraud rate:", round(df.iloc[train_idx].fraudulent.mean(), 4))
    print("Test fraud rate:", round(df.iloc[test_idx].fraudulent.mean(), 4))


if __name__ == "__main__":
    main()
