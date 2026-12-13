"""Compare no augmentation with SMOTE without touching the sealed test set."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "raw" / "fake_job_postings.csv"
SPLIT = ROOT / "data" / "eval" / "frozen_emscad_indices.json"
SEED = 42


def make_text(df):
    columns = ["title", "company_profile", "description", "requirements", "benefits"]
    return df[columns].fillna("").astype(str).agg(" ".join, axis=1)


def metrics(name, y_true, probability):
    prediction = probability >= 0.5
    return {
        "method": name,
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "test_rows": int(len(y_true)),
    }


def main():
    df = pd.read_csv(DATA)
    sealed = json.loads(SPLIT.read_text())
    train_idx = np.asarray(sealed["train_indices"], dtype=int)
    test_idx = np.asarray(sealed["test_indices"], dtype=int)
    X = make_text(df)
    y = df["fraudulent"].to_numpy()
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Learned vocabulary and dimensionality reduction are fit on training data only.
    vectorizer = TfidfVectorizer(min_df=2, max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    train_sparse = vectorizer.fit_transform(X_train)
    test_sparse = vectorizer.transform(X_test)
    n_components = min(100, train_sparse.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=SEED)
    train_features = svd.fit_transform(train_sparse)
    test_features = svd.transform(test_sparse)

    rows = []
    plain_model = LogisticRegression(max_iter=1000, random_state=SEED)
    plain_model.fit(train_features, y_train)
    rows.append(metrics("no augmentation", y_test, plain_model.predict_proba(test_features)[:, 1]))

    # SMOTE is applied only after the train-only transformations and never to test_features.
    smote = SMOTE(random_state=SEED)
    smote_features, smote_labels = smote.fit_resample(train_features, y_train)
    smote_model = LogisticRegression(max_iter=1000, random_state=SEED)
    smote_model.fit(smote_features, smote_labels)
    rows.append(metrics("SMOTE", y_test, smote_model.predict_proba(test_features)[:, 1]))

    result = pd.DataFrame(rows)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    result.to_csv(ROOT / "reports" / "synthetic_data_comparison.csv", index=False)

    print("Training class counts before SMOTE:", np.bincount(y_train))
    print("Training class counts after SMOTE:", np.bincount(smote_labels))
    print("Saved:", ROOT / "reports" / "synthetic_data_comparison.csv")


if __name__ == "__main__":
    main()
