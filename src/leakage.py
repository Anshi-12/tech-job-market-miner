"""Leakage checks used by Part 3 model notebooks."""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd


def suspicious_target_columns(columns: Iterable[str], target: str) -> list[str]:
    """Return feature names that may directly reveal the target."""
    target_tokens = set(re.findall(r"[a-z0-9]+", target.lower()))
    answer_tokens = {"fraud", "fake", "scam", "label", "target", "outcome"}
    found = []
    for column in columns:
        tokens = set(re.findall(r"[a-z0-9]+", str(column).lower()))
        if tokens & (target_tokens | answer_tokens):
            found.append(str(column))
    return sorted(found)


def group_overlap(train_groups, test_groups) -> set[str]:
    """Return groups appearing in both partitions."""
    train = set(pd.Series(train_groups).dropna().astype(str))
    test = set(pd.Series(test_groups).dropna().astype(str))
    return train & test


def chronological_order_ok(train_dates, test_dates) -> bool:
    """Return True only when all training dates precede all test dates."""
    train = pd.to_datetime(pd.Series(train_dates), errors="coerce").dropna()
    test = pd.to_datetime(pd.Series(test_dates), errors="coerce").dropna()
    if train.empty or test.empty:
        raise ValueError("Both partitions need at least one valid date")
    return bool(train.max() < test.min())


def shuffled_label_auc(y_shuffled, predicted_probability) -> float:
    """Calculate ROC-AUC for a shuffled-label sanity test."""
    from sklearn.metrics import roc_auc_score

    y_shuffled = np.asarray(y_shuffled)
    probability = np.asarray(predicted_probability)
    if len(y_shuffled) != len(probability):
        raise ValueError("Labels and probabilities must have the same length")
    return float(roc_auc_score(y_shuffled, probability))
