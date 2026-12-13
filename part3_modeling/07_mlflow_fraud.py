"""Track the final EMSCAD fraud model and reports in a local MLflow store."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "raw" / "fake_job_postings.csv"
SPLIT = ROOT / "data" / "eval" / "frozen_emscad_indices.json"
REPORTS = ROOT / "reports"

SEED = 42


def make_text(df):
    columns = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
    ]

    return df[columns].fillna("").astype(str).agg(" ".join, axis=1)


def main():
    # Load dataset
    df = pd.read_csv(DATA)

    # Load frozen evaluation split
    split = json.loads(SPLIT.read_text())

    train_idx = np.asarray(
        split["train_indices"],
        dtype=int,
    )

    test_idx = np.asarray(
        split["test_indices"],
        dtype=int,
    )

    # Prepare text and labels
    X = make_text(df)
    y = df["fraudulent"].to_numpy()

    X_train = X.iloc[train_idx]
    y_train = y[train_idx]

    # Build final fraud model
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    min_df=2,
                    max_features=50000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    # Load previous reports
    comparison_path = REPORTS / "fraud_model_comparison.csv"

    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
    else:
        comparison = None

    calibration_path = REPORTS / "fraud_calibration_results.csv"

    if calibration_path.exists():
        calibration = pd.read_csv(
            calibration_path
        ).iloc[0].to_dict()
    else:
        calibration = {}

    # Use a local SQLite MLflow database
    tracking_uri = f"sqlite:///{ROOT / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(
        "tech-job-market-fraud"
    )

    # Start MLflow run
    with mlflow.start_run(
        run_name="calibrated-logistic-fraud-model"
    ) as run:

        # Log parameters
        mlflow.log_params(
            {
                "seed": SEED,
                "model": "LogisticRegression",
                "class_weight": "balanced",
                "tfidf_ngram_range": "(1,2)",
                "tfidf_max_features": 50000,
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
            }
        )

        # Log calibration metrics
        for key, value in calibration.items():
            if (
                key.startswith("test_")
                or key == "selected_threshold"
            ):
                mlflow.log_metric(
                    key,
                    float(value),
                )

        # Log model comparison table
        if comparison is not None:
            comparison_output = (
                REPORTS
                / "mlflow_fraud_model_comparison.csv"
            )

            comparison.to_csv(
                comparison_output,
                index=False,
            )

            mlflow.log_artifact(
                str(comparison_output)
            )

        # Log reports and explainability artifacts
        artifact_files = [
            "fraud_calibration_results.csv",
            "fraud_reliability_curve.png",
            "fraud_global_term_importance.csv",
            "fraud_global_term_importance.png",
            "fraud_local_explanation.csv",
        ]

        for filename in artifact_files:
            path = REPORTS / filename

            if path.exists():
                mlflow.log_artifact(str(path))

        # Register the final model
        mlflow.sklearn.log_model(
            sk_model=model,
            name="fraud_model",
            registered_model_name="fraud_model",
            skops_trusted_types=["numpy.dtype"],
        )

        print("MLflow run:", run.info.run_id)
        print("Tracking database:", ROOT / "mlflow.db")
        print("Registered model: fraud_model")


if __name__ == "__main__":
    main()