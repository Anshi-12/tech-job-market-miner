"""Cleaning helpers for Part 1: tech-role filter, salary normalisation,
title / seniority parsing, location parsing and personal-information removal."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import PAY_PERIOD_FACTOR, SALARY_MAX, SALARY_MIN

# ---------------------------------------------------------------- tech filter
TECH_TITLE_PATTERN = re.compile(
    r"\b("
    r"software|developer|programmer|"
    r"data (scientist|engineer|analyst|architect)|analytics engineer|"
    r"machine learning|ml|mlops|ai|artificial intelligence|deep learning|nlp|computer vision|llm|"
    r"cyber ?security|information security|security (engineer|analyst|architect|operations)|"
    r"soc analyst|penetration test(er|ing)?|appsec|infosec|"
    r"devops|devsecops|sre|site reliability|cloud|platform engineer|infrastructure engineer|"
    r"back[- ]?end|frontend|front[- ]end (developer|engineer|software|web|ui)|full[- ]?stack|web developer|"
    r"mobile (developer|engineer|app)|ios|android|"
    r"database|dba|data warehouse|etl|big data|"
    r"network engineer|systems? engineer|systems? administrator|help ?desk|"
    r"qa engineer|quality assurance engineer|test automation|sdet|"
    r"blockchain|firmware|embedded software|technical product manager|solutions architect|"
    r"technical (support|lead|project manager|program manager)|desktop support|"
    r"network (administrator|analyst|technician)|scrum master|product owner|data modeler|"
    r"ux|ui/ux|user experience|java|salesforce|servicenow|"
    r"information technology"
    r")\b",
    flags=re.IGNORECASE,
)
# "IT" only in capitals, so words like "it" in a title do not match
IT_TITLE_PATTERN = re.compile(r"\bIT\b")

# Titles that contain a tech word but are not tech jobs (found by reviewing the real data)
NON_TECH_TITLE_PATTERN = re.compile(
    r"\b(business developer|medical coder|cnc|computer numerical control|plc programmer|"
    r"front[- ]end (entry|supervisor|manager|clerk|associate|lead|cashier)|retail|courtesy clerk)\b",
    flags=re.IGNORECASE,
)

# LinkedIn job function recorded alongside the title rule. On the real data this function alone is far too
# broad (it tags project architects, auto-glass technicians, worship leaders...), so it labels postings but
# never selects them on its own.
TECH_FUNCTIONS = {"Information Technology"}


def tech_title_match(title: pd.Series) -> pd.Series:
    t = title.fillna("").astype(str)
    return t.map(lambda s: bool((TECH_TITLE_PATTERN.search(s) or IT_TITLE_PATTERN.search(s))
                                and not NON_TECH_TITLE_PATTERN.search(s)))


# ---------------------------------------------------------------- salary
def to_yearly_salary(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the posted pay into yearly USD.

    Uses the median salary if given, otherwise the midpoint of min and max,
    otherwise whichever of min / max exists. Non-USD pay and unknown pay
    periods give NaN. Values outside the plausibility range become NaN and
    are flagged so the change is auditable.
    """
    out = df.copy()
    med = pd.to_numeric(out.get("med_salary"), errors="coerce")
    lo = pd.to_numeric(out.get("min_salary"), errors="coerce")
    hi = pd.to_numeric(out.get("max_salary"), errors="coerce")
    mid = (lo + hi) / 2
    amount = med.fillna(mid).fillna(hi).fillna(lo)

    period = out.get("pay_period", pd.Series(index=out.index, dtype=object)).astype("string").str.upper()
    factor = period.map(PAY_PERIOD_FACTOR).astype(float)
    currency = out.get("currency", pd.Series("USD", index=out.index)).astype("string").fillna("USD").str.upper()

    yearly = amount * factor
    yearly = yearly.where(currency == "USD")
    out["salary_source_amount"] = amount
    out["salary_non_usd"] = (currency != "USD") & amount.notna()
    out["salary_out_of_range"] = yearly.notna() & ~yearly.between(SALARY_MIN, SALARY_MAX)
    out["salary_yearly_usd"] = yearly.where(~out["salary_out_of_range"]).round(2)
    out["pay_period"] = period.where(period.isin(list(PAY_PERIOD_FACTOR)))
    return out


# ---------------------------------------------------------------- titles
SENIORITY_RULES = [
    ("intern", r"\b(intern|internship|co-?op)\b"),
    ("executive", r"\b(chief|cto|cio|ciso|cdo|vp|vice president|head of)\b"),
    ("director", r"\bdirector\b"),
    ("manager", r"\b(manager|mgr)\b"),
    ("lead", r"\b(lead|principal|staff|architect)\b"),
    ("senior", r"\b(senior|sr\.?|iii|iv)\b"),
    ("entry", r"\b(junior|jr\.?|entry|associate|graduate|new grad|i)\b"),
    ("mid", r"\b(ii|mid)\b"),
]
_SENIORITY_WORDS = re.compile(
    r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|intern|internship|entry[- ]level|"
    r"associate|mid[- ]level|ii|iii|iv|i)\b",
    flags=re.IGNORECASE,
)


def seniority_from_title(title: str, experience_level: str | None = None) -> str:
    t = (title or "").lower()
    for label, pattern in SENIORITY_RULES:
        if re.search(pattern, t):
            return label
    exp = (experience_level or "").lower()
    mapping = {"internship": "intern", "entry level": "entry", "associate": "entry",
               "mid-senior level": "mid", "director": "director", "executive": "executive"}
    return mapping.get(exp, "unknown")


def clean_title(title: str) -> str:
    t = (title or "").lower()
    t = re.sub(r"\(.*?\)|\[.*?\]", " ", t)            # remove bracketed notes
    t = re.sub(r"[-|/,:;]+", " ", t)
    t = _SENIORITY_WORDS.sub(" ", t)
    t = re.sub(r"[^a-z0-9+#. ]", " ", t)
    # drop leftover tokens with no letters or digits (e.g. the "." left from "Sr.")
    return " ".join(tok for tok in t.split() if re.search(r"[a-z0-9]", tok))


# ---------------------------------------------------------------- location
US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
    "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT",
    "VA", "WA", "WV", "WI", "WY", "DC",
}


def state_from_location(location: str) -> str | None:
    if not isinstance(location, str):
        return None
    m = re.search(r",\s*([A-Z]{2})\b", location)
    if m and m.group(1) in US_STATES:
        return m.group(1)
    return None


WORK_TYPES = {"FULL_TIME", "PART_TIME", "CONTRACT", "TEMPORARY", "INTERNSHIP", "VOLUNTEER", "OTHER"}


def normalise_work_type(value) -> str:
    if not isinstance(value, str):
        return "OTHER"
    v = value.strip().upper().replace("-", "_").replace(" ", "_")
    return v if v in WORK_TYPES else "OTHER"


# ---------------------------------------------------------------- privacy
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)


def scrub_pii(text: str):
    """Replace emails, phone numbers and URLs with placeholder tokens.

    Returns (clean_text, counts_dict). URLs are removed too because many link to
    a recruiter's personal page or an application form with tracking IDs.
    """
    if not isinstance(text, str):
        return text, {"email": 0, "phone": 0, "url": 0}
    counts = {}
    text, counts["email"] = EMAIL_RE.subn("[EMAIL]", text)
    text, counts["url"] = URL_RE.subn("[URL]", text)
    text, counts["phone"] = PHONE_RE.subn("[PHONE]", text)
    return text, counts


def normalise_whitespace(text: str) -> str:
    if not isinstance(text, str):
        return text
    return re.sub(r"\s+", " ", text).strip()


def to_datetime_ms(series: pd.Series) -> pd.Series:
    """LinkedIn times are epoch milliseconds; fall back to normal parsing."""
    num = pd.to_numeric(series, errors="coerce")
    out = pd.to_datetime(num, unit="ms", errors="coerce")
    fallback = pd.to_datetime(series.where(num.isna()), errors="coerce")
    return out.fillna(fallback)


def to_bool(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    txt = series.astype("string").str.lower()
    return (num.fillna(0) > 0) | txt.isin(["true", "yes", "y"]).fillna(False)
