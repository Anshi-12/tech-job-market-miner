"""Deterministic Planner/Worker/Critic pipeline for Part 3."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "raw" / "fake_job_postings.csv"
REPORTS = ROOT / "reports"


def profile_worker():
    if not DATA.exists():
        return {
            "status": "STOP",
            "evidence": f"Missing dataset: {DATA}",
        }

    df = pd.read_csv(DATA)

    return {
        "status": "GO",
        "rows": len(df),
        "columns": list(df.columns),
        "fraud_counts": df["fraudulent"].value_counts().to_dict(),
        "top_missing": (
            df.isna()
            .sum()
            .sort_values(ascending=False)
            .head(5)
            .to_dict()
        ),
    }


def leakage_worker():
    required_files = [
        ROOT / "data/eval/frozen_emscad_indices.json",
        ROOT / "part3_modeling/02_leakage_audit.py",
        ROOT / "data/eval/salary_company_split.json",
        ROOT / "part3_modeling/08_salary_semma.py",
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    return {
        "status": "FIX-FIRST" if missing else "GO",
        "missing": missing,
        "evidence": (
            "Fraud and salary leakage-audit evidence is available."
            if not missing
            else "Required leakage-audit files are missing."
        ),
    }


def modeling_worker():
    required_files = [
        REPORTS / "fraud_model_comparison.csv",
        REPORTS / "fraud_calibration_results.csv",
        REPORTS / "salary_model_comparison.csv",
        REPORTS / "salary_uncertainty_results.csv",
        ROOT / "mlflow.db",
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    return {
        "status": "FIX-FIRST" if missing else "GO",
        "missing": missing,
        "evidence": (
            "Fraud, salary, calibration, and MLflow artifacts exist."
            if not missing
            else "Some modeling artifacts are missing."
        ),
    }


def evaluation_worker():
    required_files = [
        REPORTS / "fraud_reliability_curve.png",
        REPORTS / "fraud_global_term_importance.png",
        REPORTS / "fraud_local_explanation.csv",
        REPORTS / "synthetic_data_comparison.csv",
        REPORTS / "salary_global_feature_importance.csv",
        REPORTS / "salary_prediction_intervals.csv",
        REPORTS / "salary_prediction_scatter.png",
        ROOT / "mlflow.db",
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    return {
        "status": "FIX-FIRST" if missing else "GO",
        "missing": missing,
        "salary_status": (
            "GO: salary model and uncertainty artifacts are available."
            if not missing
            else "FIX-FIRST: salary evaluation artifacts are missing."
        ),
        "evidence": (
            "Fraud and salary evaluation artifacts are present."
            if not missing
            else "Some evaluation artifacts are missing."
        ),
    }


def main():
    plan = [
        "profile",
        "leakage_audit",
        "modeling",
        "evaluation",
    ]

    workers = {
        "profile": profile_worker(),
        "leakage_audit": leakage_worker(),
        "modeling": modeling_worker(),
        "evaluation": evaluation_worker(),
    }

    fraud_worker_names = [
        "profile",
        "leakage_audit",
        "modeling",
    ]

    fraud_pipeline_status = (
        "GO"
        if all(
            workers[name]["status"] == "GO"
            for name in fraud_worker_names
        )
        else "FIX-FIRST"
    )

    overall_status = (
        "GO"
        if all(
            result["status"] == "GO"
            for result in workers.values()
        )
        else "FIX-FIRST"
    )

    if overall_status == "GO":
        reason = (
            "Fraud and salary pipelines have complete evidence."
        )
    else:
        reason = (
            "One or more required artifacts or validation checks "
            "are incomplete."
        )

    critic = {
        "fraud_pipeline": fraud_pipeline_status,
        "overall_project": overall_status,
        "reason": reason,
    }

    results = {
        "planner": {
            "plan": plan,
            "seed": 42,
        },
        "workers": workers,
        "critic": critic,
    }

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = REPORTS / "critic_log.md"

    with log_path.open("w") as file:
        file.write("# Part 3 Multi-Agent Critic Log\n\n")

        file.write(
            "Generated: "
            + datetime.now(timezone.utc).isoformat()
            + "\n\n"
        )

        file.write("## Planner\n\n")

        file.write(
            "Stages: "
            + " → ".join(plan)
            + "\n\n"
        )

        file.write("## Worker Results\n\n")

        for name, result in workers.items():
            file.write(
                f"### {name}: **{result['status']}**\n\n"
            )

            file.write("```json\n")

            file.write(
                json.dumps(
                    result,
                    indent=2,
                    default=str,
                )
            )

            file.write("\n```\n\n")

        file.write("## Critic Decision\n\n")

        file.write(
            "- Fraud pipeline: **"
            + critic["fraud_pipeline"]
            + "**\n"
        )

        file.write(
            "- Overall project: **"
            + critic["overall_project"]
            + "**\n"
        )

        file.write(
            "- Reason: "
            + critic["reason"]
            + "\n"
        )

    print(json.dumps(critic, indent=2))
    print("Saved:", log_path)


if __name__ == "__main__":
    main()python agents/pipeline.py