import streamlit as st
import pandas as pd
import plotly.express as px

from src.predictors import (
    load_bundle, predict_salary,
    predict_fraud, explain_fraud
)


@st.cache_resource
def get_model(name):
    return load_bundle(name)


def salary_page():

    st.header("Salary Estimator")
    st.caption(
        "Predict annual USD salary using Ridge regression "
        "and a 90% conformal prediction interval."
    )

    with st.form("salary_form"):

        title = st.text_input(
            "Job title", "Machine Learning Engineer"
        )

        description = st.text_area(
            "Job description",
            "Develop machine learning models using Python, "
            "PyTorch and SQL. Deploy models to cloud platforms."
        )

        location = st.text_input(
            "Location", "San Jose, CA"
        )

        state = st.text_input("State code", "CA")

        work_type = st.selectbox(
            "Employment type",
            ["FULL_TIME", "PART_TIME", "CONTRACT",
             "INTERNSHIP", "TEMPORARY", "OTHER"]
        )

        experience = st.selectbox(
            "Experience level",
            ["Entry level", "Associate",
             "Mid-Senior level", "Director",
             "Executive", "Internship", "Unknown"]
        )

        remote = st.checkbox("Remote work allowed")

        submit = st.form_submit_button("Estimate salary")

    if submit:

        if not title.strip() or len(description.strip()) < 50:
            st.error("Enter a title and at least 50 description characters.")
            return

        bundle = get_model("salary")

        result = predict_salary(
            bundle, title, description,
            location, state.upper(), work_type,
            experience, remote
        )

        a, b, c = st.columns(3)

        a.metric(
            "Estimated annual salary",
            f"${result['prediction']:,.0f}"
        )

        b.metric(
            "Lower estimate",
            f"${result['lower']:,.0f}"
        )

        c.metric(
            "Upper estimate",
            f"${result['upper']:,.0f}"
        )

        st.info(
            "The interval reflects model uncertainty. "
            "It is not a guaranteed salary offer."
        )

        st.subheader("Hold-out evaluation")
        st.json(bundle["metrics"])


def fraud_page():

    st.header("Fake-Posting Checker")

    st.caption(
        "Calibrated logistic regression trained "
        "on the EMSCAD job-posting dataset."
    )

    title = st.text_input(
        "Job title", key="fraud_title"
    )

    profile = st.text_area("Company profile")
    description = st.text_area("Job posting description")
    requirements = st.text_area("Requirements")
    benefits = st.text_area("Benefits")

    if st.button("Analyze posting"):

        if not description.strip():
            st.error("Enter a job posting description.")
            return

        text = " ".join([
            title, profile, description,
            requirements, benefits
        ])

        bundle = get_model("fraud")
        result = predict_fraud(bundle, text)

        a, b = st.columns(2)

        a.metric(
            "Estimated fraud probability",
            f"{result['probability']:.2%}"
        )

        b.metric(
            "Decision threshold",
            f"{result['threshold']:.0%}"
        )

        st.progress(result["probability"])

        if result["flagged"]:
            st.warning("Flagged for further investigation.")
        else:
            st.success("Below the model's fraud threshold.")

        st.caption(
            "This is a screening tool, not proof that "
            "a posting is fraudulent or legitimate."
        )

        st.subheader("Local SHAP explanations")

        explanation = explain_fraud(bundle, text)

        if not explanation.empty:

            explanation["Direction"] = explanation[
                "SHAP value"
            ].apply(
                lambda v: "Fraud-associated"
                if v > 0 else "Legitimate-associated"
            )

            fig = px.bar(
                explanation,
                x="SHAP value",
                y="Term",
                color="Direction",
                orientation="h"
            )

            st.plotly_chart(fig, width="stretch")

        st.caption(
            "Exact linear SHAP contributions against an "
            "empty-text reference, averaged across base "
            "classifier folds. Values explain logits, "
            "not the calibrated probability."
        )

        st.subheader("Hold-out evaluation")
        st.json(bundle["metrics"])


def predictive_dashboard():

    salary, fraud = st.tabs([
        "Salary Estimator",
        "Fake-Posting Checker"
    ])

    with salary:
        salary_page()

    with fraud:
        fraud_page()
