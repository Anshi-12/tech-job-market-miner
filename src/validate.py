"""Turn data_contract.yaml into a pandera schema and validate DataFrames."""
from __future__ import annotations

import pandas as pd
import yaml

try:  # pandera >= 0.24
    import pandera.pandas as pa
except ImportError:  # older pandera
    import pandera as pa

from .config import CONTRACT


def load_contract(path=CONTRACT) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def contract_table(contract: dict) -> pd.DataFrame:
    rows = []
    for name, spec in contract["columns"].items():
        rule = []
        if "allowed" in spec:
            vals = spec["allowed"]
            rule.append(f"one of {len(vals)} values" if len(vals) > 8 else f"in {vals}")
        if "min" in spec or "max" in spec:
            rule.append(f"range [{spec.get('min', '-inf')}, {spec.get('max', 'inf')}]")
        if "min_length" in spec:
            rule.append(f"length >= {spec['min_length']}")
        if spec.get("unique"):
            rule.append("unique")
        rows.append({"column": name, "dtype": spec["dtype"],
                     "nullable": spec.get("nullable", True),
                     "rules": "; ".join(rule), "description": spec.get("description", "")})
    return pd.DataFrame(rows)


def _checks(spec: dict) -> list:
    checks = []
    if "allowed" in spec:
        checks.append(pa.Check.isin(spec["allowed"]))
    lo, hi = spec.get("min"), spec.get("max")
    if spec["dtype"].startswith("datetime"):
        lo = pd.Timestamp(lo) if lo is not None else None
        hi = pd.Timestamp(hi) if hi is not None else None
    if lo is not None:
        checks.append(pa.Check.ge(lo))
    if hi is not None:
        checks.append(pa.Check.le(hi))
    if "min_length" in spec:
        checks.append(pa.Check.str_length(min_value=spec["min_length"]))
    return checks


def build_schema(contract: dict) -> "pa.DataFrameSchema":
    columns = {}
    for name, spec in contract["columns"].items():
        dtype = spec["dtype"]
        columns[name] = pa.Column(
            dtype,
            checks=_checks(spec),
            nullable=spec.get("nullable", True),
            unique=spec.get("unique", False),
            coerce=True,
            required=True,
        )
    min_rows = contract.get("dataset", {}).get("min_rows", 0)
    return pa.DataFrameSchema(
        columns,
        checks=[pa.Check(lambda df: len(df) >= min_rows, name=f"at_least_{min_rows}_rows")],
        strict=False,
    )


def validate(df: pd.DataFrame, contract: dict | None = None):
    """Validate df against the contract.

    Returns (passed, summary, validated_df). summary has one row per failing
    (column, check) with the number of failing values; it is empty on success.
    """
    contract = contract or load_contract()
    schema = build_schema(contract)
    try:
        out = schema.validate(df, lazy=True)
        return True, pd.DataFrame(columns=["column", "check", "n_failures"]), out
    except pa.errors.SchemaErrors as err:
        fc = err.failure_cases.copy()
        fc["column"] = fc["column"].fillna("<dataframe>").astype(str)
        fc["check"] = fc["check"].astype(str)
        summary = (fc.groupby(["column", "check"]).size()
                   .rename("n_failures").reset_index()
                   .sort_values("n_failures", ascending=False))
        return False, summary, None


def assert_valid(df: pd.DataFrame, contract: dict | None = None) -> pd.DataFrame:
    ok, summary, out = validate(df, contract)
    if not ok:
        raise ValueError("Data contract violated:\n" + summary.to_string(index=False))
    return out
