"""SEMMA salary regression with company-disjoint evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "postings_clean.parquet"
SEED = 42


def build_frame(df):
    df = df.loc[df["salary_yearly_usd"].notna()].copy()
    missing_company_rows = int(df["company_id"].isna().sum())
    df = df.dropna(subset=["company_id"]).copy()
    df["company_id"] = df["company_id"].astype(str)
    df["model_text"] = (
        df["title_clean"].fillna("").astype(str)
        + " "
        + df["description_clean"].fillna("").astype(str)
    )
    # salary_imputed, salary_is_imputed, salary_yearly_usd, pay_period,
    # company_id and company_name are excluded to prevent target/group leakage.
    numeric = ["description_length", "remote_allowed"]
    categorical = ["seniority", "location", "state", "work_type", "experience_level"]
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in categorical:
        df[column] = df[column].fillna("Unknown").astype(str)
    return df, numeric, categorical, missing_company_rows


def score(name, y_true, prediction):
    return {
        "model": name,
        "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "mae": float(mean_absolute_error(y_true, prediction)),
        "r2": float(r2_score(y_true, prediction)),
    }


def main():
    df = pd.read_parquet(DATA)
    df, numeric, categorical, missing_company_rows = build_frame(df)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(df, groups=df["company_id"]))
    train = df.iloc[train_idx]
    test = df.iloc[test_idx]
    assert set(train.company_id).isdisjoint(set(test.company_id))

    y_train = train["salary_yearly_usd"].to_numpy(dtype=float)
    y_test = test["salary_yearly_usd"].to_numpy(dtype=float)
    rows = [score("mean salary baseline", y_test, np.full(len(y_test), y_train.mean()))]

    preprocess = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(min_df=2, max_features=30000, ngram_range=(1, 2), sublinear_tf=True),
                "model_text",
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical,
            ),
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                numeric,
            ),
        ]
    )
    model = Pipeline([
        ("preprocess", preprocess),
        ("regressor", Ridge(alpha=10.0)),
    ])
    model.fit(train, y_train)
    prediction = model.predict(test)
    rows.append(score("TF-IDF + structured Ridge", y_test, prediction))

    result = pd.DataFrame(rows)
    print("Rows with salary:", len(df))
    print("Salary rows dropped due to missing company_id:", missing_company_rows)
    print("Train rows:", len(train), "Test rows:", len(test))
    print("Company overlap:", len(set(train.company_id) & set(test.company_id)))
    print(result.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    result.to_csv(ROOT / "reports" / "salary_model_comparison.csv", index=False)
    (ROOT / "data" / "eval").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "eval" / "salary_company_split.json").write_text(
        json.dumps({
            "seed": SEED,
            "target": "salary_yearly_usd",
            "salary_rows": len(df),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_companies": int(train.company_id.nunique()),
            "test_companies": int(test.company_id.nunique()),
            "company_overlap": 0,
        }, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
