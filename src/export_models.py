import json
import runpy
import hashlib
import joblib
import sklearn
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, GroupShuffleSplit
from sklearn.metrics import (
    average_precision_score, brier_score_loss,
    precision_score, recall_score,
    mean_absolute_error, mean_squared_error, r2_score
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

# FRAUD CLASSIFICATION

print("Training calibrated fraud model...", flush=True)

fraud = runpy.run_path(str(
    ROOT / "part3_modeling/04_calibrate_fraud.py"
))

split = json.loads(fraud["SPLIT"].read_text())

assert hashlib.sha256(
    fraud["DATA"].read_bytes()
).hexdigest() == split["sha256"]

df = pd.read_csv(fraud["DATA"])

X = fraud["make_text"](df)
y = df["fraudulent"].to_numpy()

train = np.asarray(split["train_indices"])
test = np.asarray(split["test_indices"])

base = Pipeline([
    ("tfidf", TfidfVectorizer(
        min_df=2,
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

model = CalibratedClassifierCV(
    estimator=base,
    method="sigmoid",
    cv=cv,
    n_jobs=1
)

model.fit(X.iloc[train], y[train])

threshold = float(pd.read_csv(
    ROOT / "reports/fraud_calibration_results.csv"
).iloc[0]["selected_threshold"])

prob = model.predict_proba(X.iloc[test])[:, 1]
pred = prob >= threshold

fraud_metrics = {
    "threshold": threshold,
    "pr_auc": float(average_precision_score(y[test], prob)),
    "brier_score": float(brier_score_loss(y[test], prob)),
    "precision": float(precision_score(y[test], pred)),
    "recall": float(recall_score(y[test], pred)),
    "false_positive_rate": float(pred[y[test] == 0].mean())
}

joblib.dump({
    "model": model,
    "threshold": threshold,
    "metrics": fraud_metrics,
    "sklearn_version": sklearn.__version__
}, MODELS / "fraud.joblib", compress=3)

print("FRAUD MODEL SAVED")
print(json.dumps(fraud_metrics, indent=2))

# SALARY REGRESSION

print("Training salary model...", flush=True)

salary = runpy.run_path(str(
    ROOT / "part3_modeling/09_salary_uncertainty.py"
))

df, numeric, categorical = salary["prepare"](
    pd.read_parquet(salary["DATA"])
)

outer = GroupShuffleSplit(
    n_splits=1, test_size=0.2, random_state=42
)

train_idx, test_idx = next(
    outer.split(df, groups=df.company_id)
)

train = df.iloc[train_idx]
test = df.iloc[test_idx]

inner = GroupShuffleSplit(
    n_splits=1, test_size=0.2, random_state=42
)

proper_idx, cal_idx = next(
    inner.split(train, groups=train.company_id)
)

proper = train.iloc[proper_idx]
cal = train.iloc[cal_idx]

assert not set(proper.company_id) & set(cal.company_id)
assert not set(train.company_id) & set(test.company_id)

model = salary["make_model"](numeric, categorical)

model.fit(proper, proper.salary_yearly_usd)

errors = np.abs(
    cal.salary_yearly_usd.to_numpy() - model.predict(cal)
)

q = min(1.0, 0.9 * (len(errors) + 1) / len(errors))
radius = float(np.quantile(errors, q, method="higher"))

pred = model.predict(test)
actual = test.salary_yearly_usd.to_numpy()

salary_metrics = {
    "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
    "mae": float(mean_absolute_error(actual, pred)),
    "r2": float(r2_score(actual, pred)),
    "coverage": float(np.mean(
        (actual >= pred-radius) & (actual <= pred+radius)
    )),
    "conformal_radius": radius,
    "interval_level": 0.90
}

joblib.dump({
    "model": model,
    "radius": radius,
    "numeric": numeric,
    "categorical": categorical,
    "metrics": salary_metrics,
    "sklearn_version": sklearn.__version__
}, MODELS / "salary.joblib", compress=3)

print("SALARY MODEL SAVED")
print(json.dumps(salary_metrics, indent=2))

print("ALL PREDICTIVE MODELS EXPORTED")
