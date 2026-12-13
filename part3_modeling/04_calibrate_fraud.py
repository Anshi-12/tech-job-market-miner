"""Calibrate fraud probabilities and select a threshold without test leakage."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "raw" / "fake_job_postings.csv"
SPLIT = ROOT / "data" / "eval" / "frozen_emscad_indices.json"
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


def choose_threshold(
    y_true,
    probability,
    max_false_positive_rate=0.05,
):
    """Choose the highest-recall threshold under the FPR constraint."""

    best = None

    for threshold in np.linspace(0.01, 0.99, 99):
        prediction = probability >= threshold

        legitimate_jobs = y_true == 0
        false_positive_rate = float(
            prediction[legitimate_jobs].mean()
        )

        recall = float(
            recall_score(
                y_true,
                prediction,
                zero_division=0,
            )
        )

        if (
            false_positive_rate <= max_false_positive_rate
            and (
                best is None
                or recall > best["recall"]
            )
        ):
            best = {
                "threshold": float(threshold),
                "recall": recall,
                "false_positive_rate": false_positive_rate,
            }

    if best is None:
        raise RuntimeError(
            "No threshold met the false-positive-rate constraint."
        )

    return best


def main():
    # Load dataset
    df = pd.read_csv(DATA)

    # Load sealed train/test indices
    sealed = json.loads(SPLIT.read_text())

    train_idx = np.asarray(
        sealed["train_indices"],
        dtype=int,
    )

    test_idx = np.asarray(
        sealed["test_indices"],
        dtype=int,
    )

    # Prepare features and target
    X = make_text(df)
    y = df["fraudulent"].to_numpy()

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    # Text-processing and model pipeline
    base_pipeline = Pipeline(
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

    # Cross-validation is performed only on the training data
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    # Out-of-fold probabilities for threshold selection
    oof_probability = cross_val_predict(
        base_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    threshold_result = choose_threshold(
        y_train,
        oof_probability,
        max_false_positive_rate=0.05,
    )

    selected_threshold = threshold_result["threshold"]

    # Calibrate probabilities using only the training data
    calibrated_model = CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=cv,
    )

    calibrated_model.fit(X_train, y_train)

    # Evaluate once on the sealed test set
    test_probability = calibrated_model.predict_proba(X_test)[:, 1]

    test_prediction = (
        test_probability >= selected_threshold
    )

    # Calculate test false-positive rate
    legitimate_jobs = y_test == 0

    test_false_positive_rate = float(
        test_prediction[legitimate_jobs].mean()
    )

    # Metrics
    result = {
        "threshold_selected_on": (
            "training out-of-fold probabilities"
        ),
        "max_false_positive_rate": 0.05,
        "selected_threshold": selected_threshold,
        "test_pr_auc": float(
            average_precision_score(
                y_test,
                test_probability,
            )
        ),
        "test_brier_score": float(
            brier_score_loss(
                y_test,
                test_probability,
            )
        ),
        "test_precision": float(
            precision_score(
                y_test,
                test_prediction,
                zero_division=0,
            )
        ),
        "test_recall": float(
            recall_score(
                y_test,
                test_prediction,
                zero_division=0,
            )
        ),
        "test_false_positive_rate": (
            test_false_positive_rate
        ),
    }

    print(json.dumps(result, indent=2))

    # Reliability curve
    fraction_true, fraction_predicted = calibration_curve(
        y_test,
        test_probability,
        n_bins=10,
        strategy="quantile",
    )

    plt.figure(figsize=(6, 5))

    plt.plot(
        fraction_predicted,
        fraction_true,
        marker="o",
        label="Calibrated logistic regression",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        label="Perfect calibration",
    )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraud rate")
    plt.title("Fraud Probability Reliability Curve")
    plt.legend()

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()

    plt.savefig(
        reports_dir / "fraud_reliability_curve.png",
        dpi=160,
    )

    # Save metrics
    pd.DataFrame([result]).to_csv(
        reports_dir / "fraud_calibration_results.csv",
        index=False,
    )


if __name__ == "__main__":
    main() 