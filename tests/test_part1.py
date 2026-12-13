"""Unit tests for Part 1 helpers. Run from the repo root:  python -m pytest tests -q"""
import numpy as np
import pandas as pd
import pytest

from src import scratch
from src.clean import (clean_title, normalise_work_type, scrub_pii, seniority_from_title,
                       state_from_location, tech_title_match, to_yearly_salary)


# ---------------------------------------------------------------- scratch algorithms
def test_missing_value_report_counts_none_nan_and_blank():
    rows = [{"a": 1, "b": None}, {"a": float("nan"), "b": " "}, {"a": 3, "b": "x"}]
    per_col, pairs = scratch.missing_value_report(rows, columns=["a", "b"])
    counts = {d["column"]: d["n_missing"] for d in per_col}
    assert counts == {"a": 1, "b": 2}
    assert pairs[0]["n_both_missing"] == 1


def test_pairwise_cosine_matches_sklearn():
    from sklearn.metrics.pairwise import cosine_distances
    X = np.random.default_rng(0).normal(size=(40, 7))
    assert np.allclose(scratch.pairwise_cosine_distance(X), cosine_distances(X), atol=1e-10)


def test_pairwise_euclidean_matches_sklearn():
    from sklearn.metrics.pairwise import euclidean_distances
    X = np.random.default_rng(1).normal(size=(30, 5))
    assert np.allclose(scratch.pairwise_euclidean_distance(X), euclidean_distances(X), atol=1e-8)


def test_union_find_groups_transitively():
    uf = scratch.UnionFind(5)
    uf.union(0, 1)
    uf.union(1, 2)
    g = uf.groups()
    assert g[0] == g[1] == g[2] and g[3] != g[0] and g[4] != g[3]


def test_psi_hand_example_and_ordering():
    hand = 0.1 * np.log(0.6 / 0.5) - 0.1 * np.log(0.4 / 0.5)
    assert scratch.psi_categorical(["a"] * 50 + ["b"] * 50, ["a"] * 60 + ["b"] * 40) == pytest.approx(hand)
    rng = np.random.default_rng(0)
    ref = rng.normal(size=10_000)
    assert scratch.psi(ref, rng.normal(size=10_000)) < 0.02
    assert scratch.psi(ref, rng.normal(1, 1, 10_000)) > 0.25


# ---------------------------------------------------------------- cleaning rules
def test_salary_conversion_units_currency_and_range():
    df = pd.DataFrame({
        "med_salary": [50.0, None, None, 9_000.0],
        "min_salary": [None, 100_000.0, 100.0, None],
        "max_salary": [None, 120_000.0, 120.0, None],
        "pay_period": ["HOURLY", "YEARLY", "YEARLY", "MONTHLY"],
        "currency": ["USD", "USD", "USD", "EUR"],
    })
    out = to_yearly_salary(df)
    assert out.loc[0, "salary_yearly_usd"] == pytest.approx(104_000)      # 50 x 2080
    assert out.loc[1, "salary_yearly_usd"] == pytest.approx(110_000)      # midpoint
    assert np.isnan(out.loc[2, "salary_yearly_usd"]) and out.loc[2, "salary_out_of_range"]
    assert np.isnan(out.loc[3, "salary_yearly_usd"]) and out.loc[3, "salary_non_usd"]


def test_pii_scrubbing():
    text = "Email jane.doe@corp.com or call (408) 555-1234, apply at https://x.io/job?id=9"
    clean, counts = scrub_pii(text)
    assert "@" not in clean and "555" not in clean and "https" not in clean
    assert counts == {"email": 1, "phone": 1, "url": 1}


def test_tech_filter_keeps_tech_and_drops_lookalikes():
    titles = pd.Series(["Senior Software Engineer", "IT Support Specialist", "Security Officer",
                        "Mobile Mechanic", "Machine Learning Engineer", "Registered Nurse",
                        "Cybersecurity Analyst", "Make it happen coordinator", "Front End Developer",
                        "Front End Entry Level", "Business Developer", "Medical Coder", "CNC Programmer"])
    assert tech_title_match(titles).tolist() == [True, True, False, False, True, False, True, False, True,
                                                 False, False, False, False]


def test_titles_seniority_state_worktype():
    assert clean_title("Sr. Data Engineer (Remote)") == "data engineer"
    assert seniority_from_title("Senior Data Engineer") == "senior"
    assert seniority_from_title("Software Engineering Intern") == "intern"
    assert seniority_from_title("Data Engineer", "Entry level") == "entry"
    assert state_from_location("San Jose, CA") == "CA"
    assert state_from_location("United States") is None
    assert normalise_work_type("Full-time") == "FULL_TIME"
    assert normalise_work_type("weird") == "OTHER"
