"""Track and register the company-disjoint salary model in MLflow."""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "postings_clean.parquet"
REPORTS = ROOT / "reports"
SEED = 42


def prepare(df):
    df = df.loc[df["salary_yearly_usd"].notna()].dropna(subset=["company_id"]).copy()
    df["company_id"] = df["company_id"].astype(str)
    df["model_text"] = df["title_clean"].fillna("").astype(str) + " " + df["description_clean"].fillna("").astype(str)
    numeric = ["description_length", "remote_allowed"]
    categorical = ["seniority", "location", "state", "work_type", "experience_level"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in categorical:
        df[col] = df[col].fillna("Unknown").astype(str)
    return df, numeric, categorical


def make_model(numeric, categorical):
    preprocess = ColumnTransformer([
        ("text", TfidfVectorizer(min_df=2, max_features=30000, ngram_range=(1, 2), sublinear_tf=True), "model_text"),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
    ])
    return Pipeline([("preprocess", preprocess), ("regressor", Ridge(alpha=10.0))])


def main():
    df, numeric, categorical = prepare(pd.read_parquet(DATA))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(df, groups=df["company_id"]))
    train = df.iloc[train_idx]
    y_train = train["salary_yearly_usd"].to_numpy(float)

    model = make_model(numeric, categorical)
    model.fit(train, y_train)

    metrics_path = REPORTS / "salary_uncertainty_results.csv"
    metrics = pd.read_csv(metrics_path).iloc[0].to_dict() if metrics_path.exists() else {}
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("tech-job-market-salary")

    with mlflow.start_run(run_name="company-disjoint-ridge-salary-model") as run:
        mlflow.log_params({
            "seed": SEED,
            "model": "Ridge",
            "ridge_alpha": 10.0,
            "target": "salary_yearly_usd",
            "excluded_features": "salary_imputed,salary_is_imputed,pay_period,company_id,company_name",
            "salary_rows": len(df),
            "train_rows": len(train_idx),
            "test_rows": len(test_idx),
            "company_overlap": 0,
        })
        for key, value in metrics.items():
            if key in {"rmse", "mae", "r2", "coverage", "mean_interval_width", "conformal_radius"}:
                mlflow.log_metric(key, float(value))
        for filename in [
            "salary_model_comparison.csv",
            "salary_uncertainty_results.csv",
            "salary_global_feature_importance.csv",
            "salary_prediction_intervals.csv",
            "salary_prediction_scatter.png",
        ]:
            path = REPORTS / filename
            if path.exists():
                mlflow.log_artifact(str(path))
        mlflow.sklearn.log_model(
            sk_model=model,
            name="salary_model",
            registered_model_name="salary_model",
            skops_trusted_types=["numpy.dtype"],
        )
        print("MLflow run:", run.info.run_id)
        print("Registered model: salary_model")
        print("Tracking database:", ROOT / "mlflow.db")


if __name__ == "__main__":
    main()
