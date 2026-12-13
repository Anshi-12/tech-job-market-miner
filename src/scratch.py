"""Algorithms written from scratch (NumPy / pure Python only).

Each function is checked against a library version in the notebooks:
- missing_value_report  vs  pandas isna()          (notebook 03)
- pairwise_cosine_distance  vs  sklearn cosine_distances  (notebook 05)
- psi / psi_categorical  vs  hand-computed examples    (notebook 08)
- stratified_split / baselines / knn_classify vs scikit-learn (Part 3)
"""
from __future__ import annotations

import itertools
import math

import numpy as np


# ---------------------------------------------------------------- Part 3 evaluation utilities
def stratified_split(y, test_size=0.2, random_state=42):
    """Return train/test indices while preserving class proportions.

    This is intentionally implemented from scratch for the course requirement.
    The split is deterministic for a fixed seed and never looks at features.
    """
    y = np.asarray(y)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y must be a non-empty one-dimensional array")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    rng = np.random.default_rng(random_state)
    train, test = [], []
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        n_test = max(1, int(round(len(indices) * test_size)))
        if n_test >= len(indices) and len(indices) > 1:
            n_test = len(indices) - 1
        test.extend(indices[:n_test].tolist())
        train.extend(indices[n_test:].tolist())

    rng.shuffle(train)
    rng.shuffle(test)
    return np.asarray(train, dtype=int), np.asarray(test, dtype=int)


def majority_class_baseline(y_train, y_test):
    """Predictions and a simple accuracy score for the majority class."""
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)
    if len(y_train) == 0:
        raise ValueError("y_train cannot be empty")
    values, counts = np.unique(y_train, return_counts=True)
    majority = values[np.argmax(counts)]
    predictions = np.full(len(y_test), majority, dtype=y_train.dtype)
    return predictions, float(np.mean(predictions == y_test)) if len(y_test) else float("nan")


def mean_baseline(y_train, y_test):
    """Predictions and MSE/MAE for a mean regression baseline."""
    y_train, y_test = np.asarray(y_train, dtype=float), np.asarray(y_test, dtype=float)
    if len(y_train) == 0:
        raise ValueError("y_train cannot be empty")
    prediction = float(np.mean(y_train))
    predictions = np.full(len(y_test), prediction, dtype=float)
    errors = predictions - y_test
    return {
        "prediction": prediction,
        "predictions": predictions,
        "rmse": float(np.sqrt(np.mean(errors ** 2))) if len(y_test) else float("nan"),
        "mae": float(np.mean(np.abs(errors))) if len(y_test) else float("nan"),
    }


def knn_classify(X_train, y_train, X_test, k=5):
    """Predict labels with Euclidean k-nearest neighbours from scratch."""
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)
    if X_train.ndim != 2 or X_test.ndim != 2 or X_train.shape[1] != X_test.shape[1]:
        raise ValueError("X_train and X_test must be 2-D with matching feature counts")
    if len(X_train) != len(y_train) or len(X_train) == 0:
        raise ValueError("X_train and y_train must have matching non-zero lengths")
    if not 1 <= k <= len(X_train):
        raise ValueError("k must be between 1 and the number of training rows")

    predictions = []
    for row in X_test:
        distances = np.sqrt(np.sum((X_train - row) ** 2, axis=1))
        nearest = np.argsort(distances, kind="stable")[:k]
        labels, counts = np.unique(y_train[nearest], return_counts=True)
        predictions.append(labels[np.argmax(counts)])
    return np.asarray(predictions, dtype=y_train.dtype)


# ---------------------------------------------------------------- missing values
def missing_value_report(records, columns=None, top_pairs=10):
    """Missing-value report without pandas.

    records: list of dicts (one per row) or a pandas DataFrame (converted to
    records so no pandas method is used for the counting itself).
    A value counts as missing if it is None, NaN, or an empty / whitespace string.

    Returns (per_column, co_missing):
      per_column: list of dicts {column, n_missing, pct_missing}, sorted high to low
      co_missing: top column pairs that are missing together, with the share of
                  rows where both are missing
    """
    if hasattr(records, "to_dict"):
        columns = list(records.columns) if columns is None else columns
        records = records.to_dict("records")
    n = len(records)
    if columns is None:
        columns = sorted({k for r in records for k in r})

    def is_missing(v):
        if v is None:
            return True
        if isinstance(v, float) and math.isnan(v):
            return True
        if isinstance(v, str) and v.strip() == "":
            return True
        try:  # pandas NA / NaT without importing pandas
            return v != v
        except Exception:
            return False

    miss_sets = {c: set() for c in columns}
    for i, r in enumerate(records):
        for c in columns:
            if is_missing(r.get(c)):
                miss_sets[c].add(i)

    per_column = [
        {"column": c, "n_missing": len(s), "pct_missing": round(100 * len(s) / n, 2) if n else 0.0}
        for c, s in miss_sets.items()
    ]
    per_column.sort(key=lambda d: d["n_missing"], reverse=True)

    pairs = []
    for a, b in itertools.combinations([c for c in columns if miss_sets[c]], 2):
        both = len(miss_sets[a] & miss_sets[b])
        if both:
            pairs.append({"col_a": a, "col_b": b, "n_both_missing": both,
                          "pct_rows": round(100 * both / n, 2)})
    pairs.sort(key=lambda d: d["n_both_missing"], reverse=True)
    return per_column, pairs[:top_pairs]


# ---------------------------------------------------------------- distances
def pairwise_cosine_distance(X):
    """Pairwise cosine distance matrix (1 - cosine similarity) with NumPy only.

    X: array of shape (n, d). Rows of all zeros get distance 1 to everything.
    """
    X = np.asarray(X, dtype=np.float64)
    norms = np.sqrt((X * X).sum(axis=1))
    safe = np.where(norms == 0, 1.0, norms)
    Xn = X / safe[:, None]
    sim = Xn @ Xn.T
    sim = np.clip(sim, -1.0, 1.0)
    zero = norms == 0
    sim[zero, :] = 0.0
    sim[:, zero] = 0.0
    D = 1.0 - sim
    np.fill_diagonal(D, 0.0)
    return D


def pairwise_euclidean_distance(X):
    """Pairwise Euclidean distance using ||a-b||^2 = ||a||^2 + ||b||^2 - 2ab."""
    X = np.asarray(X, dtype=np.float64)
    sq = (X * X).sum(axis=1)
    D2 = sq[:, None] + sq[None, :] - 2 * (X @ X.T)
    D2 = np.maximum(D2, 0.0)
    np.fill_diagonal(D2, 0.0)
    return np.sqrt(D2)


# ---------------------------------------------------------------- union-find
class UnionFind:
    """Disjoint-set structure used to merge near-duplicate pairs into groups."""

    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def groups(self):
        return [self.find(i) for i in range(len(self.parent))]


# ---------------------------------------------------------------- drift (PSI)
_EPS = 1e-4


def psi_from_shares(expected, actual, eps=_EPS):
    """PSI = sum((a - e) * ln(a / e)) over bins, with a small floor for empty bins."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    e = e / e.sum()
    a = a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def quantile_edges(reference, n_bins=10):
    """Bin edges from reference quantiles (unique, open-ended at both ends)."""
    ref = np.asarray(reference, dtype=float)
    ref = ref[~np.isnan(ref)]
    qs = np.quantile(ref, np.linspace(0, 1, n_bins + 1)[1:-1])
    edges = np.unique(qs)
    return np.concatenate(([-np.inf], edges, [np.inf]))


def psi(reference, current, n_bins=10, edges=None):
    """Population Stability Index for a numeric feature (NaNs ignored)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    if edges is None:
        edges = quantile_edges(ref, n_bins)
    e_counts = np.histogram(ref, bins=edges)[0]
    a_counts = np.histogram(cur, bins=edges)[0]
    return psi_from_shares(e_counts / e_counts.sum(), a_counts / a_counts.sum())


def psi_categorical(reference, current):
    """PSI for a categorical feature; categories unseen in the reference are kept."""
    ref = [str(v) for v in reference]
    cur = [str(v) for v in current]
    if not ref or not cur:
        return float("nan")
    cats = sorted(set(ref) | set(cur))
    e = np.array([ref.count(c) for c in cats], dtype=float) / len(ref)
    a = np.array([cur.count(c) for c in cats], dtype=float) / len(cur)
    return psi_from_shares(e, a)


def psi_label(value):
    """Usual rule of thumb: <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift."""
    if value != value:
        return "n/a"
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "moderate"
    return "major"


# Part 2: PCA from scratch using SVD
def pca_svd(X, n_components=2):
    X = np.asarray(X, dtype=float)

    # Center the data
    X_centered = X - X.mean(axis=0)

    # Singular Value Decomposition
    U, S, Vt = np.linalg.svd(
        X_centered,
        full_matrices=False
    )

    # Select principal components
    components = Vt[:n_components]

    # Transform the original data
    transformed = X_centered @ components.T

    # Explained variance ratio
    variance = S**2 / (len(X) - 1)
    ratio = variance / variance.sum()

    return transformed, ratio[:n_components]

