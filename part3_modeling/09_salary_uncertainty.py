"""Salary explainability and 90% conformal prediction intervals."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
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


def prepare(df):
    df = df.loc[df["salary_yearly_usd"].notna()].copy()
    df = df.dropna(subset=["company_id"]).copy()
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
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(outer.split(df, groups=df.company_id))
    train, test = df.iloc[train_idx], df.iloc[test_idx]

    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    proper_rel, calibration_rel = next(inner.split(train, groups=train.company_id))
    proper = train.iloc[proper_rel]
    calibration = train.iloc[calibration_rel]

    y_proper = proper.salary_yearly_usd.to_numpy(float)
    y_calibration = calibration.salary_yearly_usd.to_numpy(float)
    y_test = test.salary_yearly_usd.to_numpy(float)
    model = make_model(numeric, categorical)
    model.fit(proper, y_proper)
    calibration_prediction = model.predict(calibration)
    absolute_errors = np.abs(y_calibration - calibration_prediction)
    # Conservative finite-sample conformal quantile for a 90% interval.
    quantile_level = min(1.0, 0.90 * (len(absolute_errors) + 1) / len(absolute_errors))
    radius = float(np.quantile(absolute_errors, quantile_level, method="higher"))
    test_prediction = model.predict(test)
    lower = test_prediction - radius
    upper = test_prediction + radius
    coverage = float(np.mean((y_test >= lower) & (y_test <= upper)))

    result = {
        "target": "salary_yearly_usd",
        "interval_level": 0.90,
        "calibration_rows": len(calibration),
        "test_rows": len(test),
        "conformal_radius": radius,
        "coverage": coverage,
        "mean_interval_width": float(np.mean(upper - lower)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, test_prediction))),
        "mae": float(mean_absolute_error(y_test, test_prediction)),
        "r2": float(r2_score(y_test, test_prediction)),
    }
    print(json.dumps(result, indent=2))

    preprocessor = model.named_steps["preprocess"]
    regressor = model.named_steps["regressor"]
    names = preprocessor.get_feature_names_out()
    coefficients = regressor.coef_
    top_positive = np.argsort(coefficients)[-30:][::-1]
    top_negative = np.argsort(coefficients)[:30]
    importance = pd.concat([
        pd.DataFrame({"feature": names[top_positive], "coefficient": coefficients[top_positive], "direction": "higher_salary"}),
        pd.DataFrame({"feature": names[top_negative], "coefficient": coefficients[top_negative], "direction": "lower_salary"}),
    ], ignore_index=True)

    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(ROOT / "reports" / "salary_uncertainty_results.csv", index=False)
    importance.to_csv(ROOT / "reports" / "salary_global_feature_importance.csv", index=False)
    pd.DataFrame({"actual": y_test, "prediction": test_prediction, "lower_90": lower, "upper_90": upper}).to_csv(ROOT / "reports" / "salary_prediction_intervals.csv", index=False)

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, test_prediction, alpha=0.35)
    minimum = min(y_test.min(), test_prediction.min())
    maximum = max(y_test.max(), test_prediction.max())
    plt.plot([minimum, maximum], [minimum, maximum], "--")
    plt.xlabel("Actual yearly salary")
    plt.ylabel("Predicted yearly salary")
    plt.title("Salary predictions on company-disjoint hold-out")
    plt.tight_layout()
    plt.savefig(ROOT / "reports" / "salary_prediction_scatter.png", dpi=160)


if __name__ == "__main__":
    main()
