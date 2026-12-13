"""Compare honest fraud-classification baselines and text models on EMSCAD."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scratch import knn_classify, majority_class_baseline

DATA = ROOT / "data" / "raw" / "fake_job_postings.csv"
SPLIT = ROOT / "data" / "eval" / "frozen_emscad_indices.json"
SEED = 42


def make_text(df):
    cols = ["title", "company_profile", "description", "requirements", "benefits"]
    return df[cols].fillna("").astype(str).agg(" ".join, axis=1)


def report(name, y_true, probability):
    prediction = (probability >= 0.5).astype(int)
    return {
        "model": name,
        "pr_auc": average_precision_score(y_true, probability),
        "roc_auc": roc_auc_score(y_true, probability),
        "precision": precision_score(y_true, prediction, zero_division=0),
        "recall": recall_score(y_true, prediction, zero_division=0),
    }


def main():
    df = pd.read_csv(DATA)
    sealed = json.loads(SPLIT.read_text())
    if sealed["n_rows"] != len(df):
        raise RuntimeError("Dataset does not match the sealed evaluation split")
    train_idx = np.asarray(sealed["train_indices"], dtype=int)
    test_idx = np.asarray(sealed["test_indices"], dtype=int)
    X = make_text(df)
    y = df["fraudulent"].to_numpy()
    X_train, X_test, y_train, y_test = X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]

    baseline_pred, _ = majority_class_baseline(y_train, y_test)
    baseline_probability = np.full(len(y_test), y_train.mean(), dtype=float)
    rows = [report("majority baseline", y_test, baseline_probability)]

    logistic = Pipeline([
        ("tfidf", TfidfVectorizer(min_df=2, max_features=50000, ngram_range=(1, 2), sublinear_tf=True)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])
    logistic.fit(X_train, y_train)
    rows.append(report("balanced logistic regression", y_test, logistic.predict_proba(X_test)[:, 1]))

    # SVD is fit only on training text. It makes the scratch k-NN comparison tractable.
    vectorizer = TfidfVectorizer(min_df=2, max_features=20000, ngram_range=(1, 2))
    train_sparse = vectorizer.fit_transform(X_train)
    test_sparse = vectorizer.transform(X_test)
    svd = TruncatedSVD(n_components=50, random_state=SEED)
    train_dense = svd.fit_transform(train_sparse)
    test_dense = svd.transform(test_sparse)
    scratch_pred = knn_classify(train_dense, y_train, test_dense, k=7)
    rows.append(report("scratch k-NN", y_test, scratch_pred.astype(float)))

    sklearn_knn = KNeighborsClassifier(n_neighbors=7)
    sklearn_knn.fit(train_dense, y_train)
    rows.append(report("scikit-learn k-NN", y_test, sklearn_knn.predict_proba(test_dense)[:, 1]))

    result = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    result.to_csv(ROOT / "reports" / "fraud_model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
