from pathlib import Path
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
import sklearn

from src.clean import (
    clean_title, seniority_from_title,
    scrub_pii, normalise_whitespace
)

ROOT = Path(__file__).resolve().parents[1]


def load_bundle(name):
    bundle = joblib.load(
        ROOT / "models" / f"{name}.joblib"
    )
    if bundle["sklearn_version"] != sklearn.__version__:
        raise RuntimeError("Model version mismatch. Retrain models.")
    return bundle


def predict_salary(bundle, title, description,
                   location, state, work_type,
                   experience, remote):

    description, _ = scrub_pii(description)
    description = normalise_whitespace(description)

    row = pd.DataFrame([{
        "model_text": clean_title(title) + " " + description,
        "description_length": len(description),
        "remote_allowed": int(remote),
        "seniority": seniority_from_title(title, experience),
        "location": location or "Unknown",
        "state": state or "Unknown",
        "work_type": work_type,
        "experience_level": experience
    }])

    value = float(bundle["model"].predict(row)[0])
    radius = bundle["radius"]

    return {
        "prediction": value,
        "lower": value - radius,
        "upper": value + radius
    }


def predict_fraud(bundle, text):

    model = bundle["model"]

    probability = float(
        model.predict_proba([text])[0, 1]
    )

    return {
        "probability": probability,
        "threshold": bundle["threshold"],
        "flagged": probability >= bundle["threshold"]
    }


def explain_fraud(bundle, text):

    # Exact linear SHAP values relative to an empty-text
    # reference, averaged across calibration folds.
    # Explains base-model logits, not calibrated probability.

    folds = bundle["model"].calibrated_classifiers_
    contributions = defaultdict(float)

    for fold in folds:

        pipe = fold.estimator
        vectorizer = pipe.named_steps["tfidf"]
        classifier = pipe.named_steps["model"]

        row = vectorizer.transform([text])
        names = vectorizer.get_feature_names_out()

        values = row.multiply(
            classifier.coef_[0]
        ).tocoo()

        expected = float(classifier.intercept_[0])
        actual = float(pipe.decision_function([text])[0])

        assert np.isclose(
            expected + values.data.sum(), actual
        )

        for index, value in zip(values.col, values.data):
            contributions[names[index]] += (
                float(value) / len(folds)
            )

    result = pd.DataFrame(
        contributions.items(),
        columns=["Term", "SHAP value"]
    )

    if result.empty:
        return result

    return result.reindex(
        result["SHAP value"].abs()
        .sort_values(ascending=False).index
    ).head(15)
