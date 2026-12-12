"""Shared paths and settings for Part 1 (Data Foundation and MLOps).

Every notebook imports this module after the setup cell has moved into the
repository root, so all paths below are relative to the repo.
"""
from pathlib import Path
import os

ROOT = Path(os.environ.get("TJM_ROOT", Path(__file__).resolve().parents[1]))

# Kaggle dataset used by Part 1
KAGGLE_DATASET = "arshkon/linkedin-job-postings"

# Where the raw CSVs live. Notebook 01 fills this in after downloading;
# set TJM_RAW_DIR to point at an existing copy instead.
RAW_DIR = Path(os.environ.get("TJM_RAW_DIR", ROOT / "data" / "raw" / "linkedin"))

INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "part1"
FIGURES = REPORTS / "figures"
CONTRACT = ROOT / "data_contract.yaml"

for _p in (INTERIM, PROCESSED, REPORTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# Intermediate files (not handed off)
JOINED = INTERIM / "postings_joined.parquet"
CLEANED = INTERIM / "postings_cleaned.parquet"
DEDUPED = INTERIM / "postings_deduped.parquet"

# Handoff files (read by Parts 2 and 3)
POSTINGS_CLEAN = PROCESSED / "postings_clean.parquet"
EMBEDDINGS = PROCESSED / "embeddings.npy"
EMBEDDINGS_IDS = PROCESSED / "embeddings_job_ids.csv"
EMBEDDINGS_META = PROCESSED / "embeddings_meta.json"
OUTLIER_FLAGS = PROCESSED / "outlier_flags.csv"
IMPUTATION_CHOICE = PROCESSED / "imputation_choice.json"

SEED = 42

# Embedding model for de-duplication and for Part 2 (UMAP, clusters, RAG)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Salary plausibility range after converting to yearly USD
SALARY_MIN, SALARY_MAX = 10_000, 1_000_000

# Multipliers that turn a pay-period amount into a yearly amount
PAY_PERIOD_FACTOR = {
    "HOURLY": 2080,     # 40 h x 52 weeks
    "DAILY": 260,       # 5 days x 52 weeks
    "WEEKLY": 52,
    "BIWEEKLY": 26,
    "MONTHLY": 12,
    "YEARLY": 1,
}

# Size of the samples used by profiling tools (they are slow on text-heavy data)
PROFILE_SAMPLE = 5000
