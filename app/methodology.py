import streamlit as st
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def methodology_page():

    st.header("Methodology & Model Design")

    st.markdown("""
    ### Project Objective

    Tech Job Market Miner analyzes historical job postings,
    discovers technical skill patterns, recommends career
    development strategies, estimates salaries and identifies
    potentially fraudulent postings.

    ### Standard Methodologies

    **KDD — Parts 1 and 2**
    - Selection: LinkedIn job postings.
    - Preprocessing: cleaning, privacy and deduplication.
    - Transformation: TF-IDF and sentence embeddings.
    - Data mining: association rules, clustering and forecasting.
    - Interpretation: visual analytics and career recommendations.

    **CRISP-DM — Fraud Classification**
    - Business understanding: identify suspicious postings.
    - Data understanding: inspect class imbalance.
    - Preparation: TF-IDF and frozen stratified split.
    - Modeling: k-NN and logistic regression.
    - Evaluation: PR-AUC, recall and calibration.
    - Deployment: interactive fraud screening.

    **SEMMA — Salary Prediction**
    - Sample: company-disjoint dataset splitting.
    - Explore: salary and job characteristics.
    - Modify: text and structured feature transformations.
    - Model: Ridge regression.
    - Assess: RMSE, MAE, R² and interval coverage.
    """)

    st.subheader("Data Sources")

    st.dataframe(pd.DataFrame([
        ["Part 2 analytics", 23927, "LinkedIn"],
        ["Part 3 salary dataset", 10189, "LinkedIn"],
        ["Fraud classification", 17880, "EMSCAD"]
    ], columns=["Component", "Postings", "Dataset"]),
        hide_index=True)

    st.caption(
        "Separate validated analytical snapshots are used. "
        "Part 2 uses 384-dimensional MiniLM embeddings; "
        "Part 3 preserves its original evaluation dataset."
    )

    st.subheader("Model Inputs and Outputs")

    st.dataframe(pd.DataFrame([
        ["Skill extraction", "Job description",
         "Technical skills"],
        ["Distilled student", "TF-IDF text features",
         "Multi-label skill predictions"],
        ["Association mining", "Skill transactions",
         "Frequent itemsets and rules"],
        ["Clustering", "Sentence embeddings",
         "Job role clusters"],
        ["Forecasting", "Historical weekly skill counts",
         "Estimated future counts"],
        ["RAG agent", "Career question and existing skills",
         "Evidence-based recommendations"],
        ["Salary regression", "Title, description, location and job attributes",
         "Annual salary and uncertainty interval"],
        ["Fraud classification", "Job posting text",
         "Calibrated fraud probability"]
    ], columns=["Model", "Input", "Output"]),
        hide_index=True)

    st.subheader("Parameter Selection and Justification")

    parameters = [
        ["TF-IDF", "10,000 text features",
         "Limit vocabulary size and reduce noise"],
        ["TruncatedSVD", "100 components",
         "Reduce sparse text dimensionality"],
        ["MiniLM", "384 dimensions, L2 normalization",
         "Efficient semantic similarity search"],
        ["Student classifier", "One-vs-rest, threshold 0.45",
         "Support multiple skills per posting"],
        ["Association rules", "Support 0.005, confidence 0.30, lift > 1",
         "Filter rare and weak associations"],
        ["K-Means", "8 clusters",
         "Interpretability; weak separation acknowledged"],
        ["HDBSCAN", "Minimum cluster 15, minimum samples 2",
         "Explore density-based clusters and noise"],
        ["Exponential smoothing", "Alpha 0.5",
         "Compare recent weighted counts with naive baseline"],
        ["FAISS", "IndexFlatIP",
         "Exact search over normalized embeddings"],
        ["Fraud classifier", "Balanced logistic regression",
         "Address rare fraudulent class"],
        ["Fraud calibration", "Sigmoid, 5-fold CV",
         "Improve probability calibration"],
        ["Fraud threshold", "0.31",
         "Selected using training out-of-fold predictions"],
        ["Salary regression", "Ridge alpha 10",
         "Regularization reduces coefficient instability"],
        ["Salary normalization", "StandardScaler",
         "Normalize numeric features"],
        ["Salary uncertainty", "90% conformal interval",
         "Quantify prediction uncertainty"]
    ]

    st.dataframe(pd.DataFrame(parameters, columns=[
        "Technique", "Parameter", "Reason"
    ]), hide_index=True)

    st.markdown("""
    ### Loss Functions and Activation Functions

    - Logistic regression: logistic loss and sigmoid probabilities.
    - Ridge regression: squared error with L2 regularization.
    - K-Means: minimize within-cluster squared distances.
    - Neural-network activation tuning was not part of the
      selected predictive models.
    - MiniLM and Gemini are pretrained models; their internal
      neural weights were not retrained in this project.

    ### Evaluation and Leakage Prevention

    - Teacher labels: 1,500 training postings.
    - Skill extraction evaluation: 100 separate reviewed postings.
    - Fraud classification: frozen stratified train/test split.
    - Salary regression: company-disjoint training,
      calibration and testing.
    - SMOTE: training data only.
    - Salary imputation values excluded from prediction targets.
    - Random seed: 42 for reproducible experiments.

    ### Alternatives Explored

    - Keyword extraction vs Gemini vs distilled student.
    - Apriori vs FP-Growth.
    - K-Means vs DBSCAN vs HDBSCAN vs hierarchical clustering.
    - Naive forecasting vs exponential smoothing.
    - Majority baseline vs k-NN vs logistic regression.
    - No augmentation vs SMOTE.
    - Mean salary baseline vs Ridge regression.

    ### Limitations

    - The LinkedIn data represents historical postings.
    - Forecasting covers a short observation period.
    - Job role clusters have weak separation.
    - Salary prediction intervals are relatively wide.
    - Fraud probabilities are screening estimates, not proof.
    - RAG citation validity does not guarantee factual accuracy.
    - LLM-generated fraud augmentation was not executed.
    """)


def part3_evaluation():

    st.header("Predictive Model Evaluation")

    reports = [
        ("Fraud Model Comparison",
         "fraud_model_comparison.csv"),
        ("Fraud Calibration Results",
         "fraud_calibration_results.csv"),
        ("SMOTE Augmentation Comparison",
         "synthetic_data_comparison.csv"),
        ("Salary Model Comparison",
         "salary_model_comparison.csv"),
        ("Salary Prediction Uncertainty",
         "salary_uncertainty_results.csv")
    ]

    for title, filename in reports:
        st.subheader(title)
        path = ROOT / "reports" / filename
        if path.exists():
            st.dataframe(pd.read_csv(path), hide_index=True)

    figures = [
        ("Fraud Reliability Curve",
         "fraud_reliability_curve.png"),
        ("Fraud Global Term Importance",
         "fraud_global_term_importance.png"),
        ("Salary Prediction Performance",
         "salary_prediction_scatter.png")
    ]

    for title, filename in figures:
        path = ROOT / "reports" / filename
        if path.exists():
            st.subheader(title)
            st.image(str(path), width="stretch")
