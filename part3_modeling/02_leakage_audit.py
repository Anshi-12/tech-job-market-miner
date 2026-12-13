"""Executable Part 3.2 leakage-audit demonstration.

Replace the demo frame with EMSCAD after downloading it. The same checks are used
in the notebook version that will be added next.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.leakage import chronological_order_ok, group_overlap, suspicious_target_columns

SEED = 42


def main():
    data_path = ROOT / "data" / "raw" / "fake_job_postings.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Download EMSCAD to {data_path}")
    demo = pd.read_csv(data_path)
    target = "fraudulent"
    features = demo.drop(columns=[target])
    print("Dataset shape:", demo.shape)
    print("Fraud counts:", demo[target].value_counts().to_dict())
    print("Potential target-leakage columns:", suspicious_target_columns(features.columns, target))

    # EMSCAD has no posting-date or company-ID columns. These checks are recorded
    # as not applicable rather than inventing metadata from free-text fields.
    print("Chronological split: NOT APPLICABLE (EMSCAD has no posting date)")
    print("Company group split: NOT APPLICABLE (EMSCAD has no company ID)")

    text = demo[["title", "company_profile", "description", "requirements", "benefits"]].fillna("").agg(" ".join, axis=1)
    X_train, X_test, y_train, y_test = train_test_split(
        text, demo[target], test_size=0.2, random_state=SEED, stratify=demo[target]
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])
    pipeline.fit(X_train, y_train)
    print("Preprocessing is inside the training Pipeline: PASS")

    shuffled = np.random.default_rng(SEED).permutation(y_train.to_numpy())
    shuffled_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])
    shuffled_pipeline.fit(X_train, shuffled)
    probability = shuffled_pipeline.predict_proba(X_test)[:, 1]
    print("Shuffled-label test ROC-AUC:", round(roc_auc_score(y_test, probability), 3))


if __name__ == "__main__":
    main()
