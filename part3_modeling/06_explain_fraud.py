"""Explain the calibrated fraud text model with global and local term effects."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "fake_job_postings.csv"
SPLIT = ROOT / "data" / "eval" / "frozen_emscad_indices.json"
SEED = 42


def make_text(df):
    columns = ["title", "company_profile", "description", "requirements", "benefits"]
    return df[columns].fillna("").astype(str).agg(" ".join, axis=1)


def main():
    df = pd.read_csv(DATA)
    split = json.loads(SPLIT.read_text())
    train_idx = np.asarray(split["train_indices"], dtype=int)
    test_idx = np.asarray(split["test_indices"], dtype=int)
    X = make_text(df)
    y = df["fraudulent"].to_numpy()

    vectorizer = TfidfVectorizer(min_df=2, max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
    X_train = vectorizer.fit_transform(X.iloc[train_idx])
    X_test = vectorizer.transform(X.iloc[test_idx])
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    model.fit(X_train, y[train_idx])

    terms = np.asarray(vectorizer.get_feature_names_out())
    coefficients = model.coef_[0]
    top_fake = np.argsort(coefficients)[-25:][::-1]
    top_legitimate = np.argsort(coefficients)[:25]
    global_importance = pd.concat(
        [
            pd.DataFrame({"term": terms[top_fake], "coefficient": coefficients[top_fake], "direction": "fraud"}),
            pd.DataFrame({"term": terms[top_legitimate], "coefficient": coefficients[top_legitimate], "direction": "legitimate"}),
        ],
        ignore_index=True,
    )
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    global_importance.to_csv(ROOT / "reports" / "fraud_global_term_importance.csv", index=False)

    # Local explanation: contribution = TF-IDF value * learned coefficient.
    local_row = 0
    row = X_test[local_row]
    contributions = row.multiply(coefficients).toarray().ravel()
    active = np.flatnonzero(contributions)
    local = pd.DataFrame({"term": terms[active], "contribution": contributions[active]})
    local = local.reindex(local.contribution.abs().sort_values(ascending=False).index).head(20)
    local.to_csv(ROOT / "reports" / "fraud_local_explanation.csv", index=False)

    plot_data = global_importance.sort_values("coefficient")
    plt.figure(figsize=(8, 8))
    colors = ["#b2182b" if x == "fraud" else "#2166ac" for x in plot_data.direction]
    plt.barh(plot_data.term, plot_data.coefficient, color=colors)
    plt.title("Global logistic-regression term effects")
    plt.xlabel("Coefficient (positive = more fraud-associated)")
    plt.tight_layout()
    plt.savefig(ROOT / "reports" / "fraud_global_term_importance.png", dpi=160)
    print("Saved global and local fraud explanations under reports/")


if __name__ == "__main__":
    main()
