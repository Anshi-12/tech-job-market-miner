# Tech Job-Market Miner

## Integrated Application

The integrated Streamlit application provides:

- Market overview and technical skill analysis
- Association rules and skill networks
- Job role clustering and demand forecasting
- FAISS and Gemini career analysis
- Conversational career chat
- Salary prediction with 90% conformal intervals
- Calibrated fraudulent-posting detection
- Local linear SHAP explanations
- Model evaluation and methodology dashboards

### Installation and Launch

Use Python 3.12.

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Set GEMINI_API_KEY as an environment variable
to enable generative career recommendations.

    python -m streamlit run app/main.py

Open http://localhost:8501.

### Dataset Compatibility

Part 2 uses 23,927 postings and 384-dimensional
MiniLM embeddings. Part 3 salary modeling uses
10,189 postings from a separate validated snapshot.

These snapshots are intentionally separated to
preserve the original experimental results.

The hosted runtime package excludes full job
descriptions and replaces company names.

### Retraining Predictive Models

Download the EMSCAD dataset into:

    data/raw/fake_job_postings.csv

Preserve the frozen evaluation indices and the
original Part 3 salary dataset, then run:

    python src/export_models.py

The calibrated fraud model and conformal salary
model are exported into models/.

Full reproduction of Part 2 requires its original
analytical snapshot and requirements-part2.txt.

### Validation

- Existing automated tests: 15 passed.
- Salary and fraud inference: locally tested.
- Local linear SHAP contributions: tested.
- Dataset and embedding alignment: verified.
- Streamlit application: locally tested.
- Minimized deployment snapshot: locally tested.

Cloud deployment and cloud training verification
are tracked separately from local validation.

### Dataset Attribution

See DATA_ATTRIBUTION.md for source datasets,
licenses and transformations.



An end-to-end data-mining and machine-learning project for analyzing technology job postings.

The project combines:

- Data ingestion and cleaning
- Skill extraction and text mining
- Association-rule mining
- Role clustering
- Skill-demand trends
- Fraudulent job-posting detection
- Salary prediction
- Explainability and uncertainty estimation
- MLflow experiment tracking
- Multi-agent evaluation with a Critic
- Streamlit career-analysis application

This project was developed for the SJSU CMPE 255 Data Mining course.

---

## Project Questions

The project addresses five major questions:

1. Which technical skills commonly appear together?
2. What types of technology roles exist?
3. Which skills are increasing in demand?
4. What factors influence yearly salary?
5. Which job postings may be fraudulent?

---

## Project Architecture

```text
Raw job data
     |
     v
Part 1: Data Foundation
     |
     v
Cleaned postings, validated schema, embeddings
     |
     v
Part 2: Pattern Discovery
     |
     v
Skills, rules, clusters, trends, RAG career agent
     |
     v
Part 3: Predictive Modeling
     |
     v
Fraud detection, salary prediction, explainability
     |
     v
MLflow + Multi-Agent Critic + Streamlit App
```

---

## Repository Structure

```text
tech-job-market-miner/
│
├── part1_data/
│   ├── 01_ingest_spark.ipynb
│   ├── 02_data_contract.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_clean_privacy.ipynb
│   ├── 05_dedup.ipynb
│   ├── 06_imputation.ipynb
│   ├── 07_outliers.ipynb
│   ├── 08_monitoring.ipynb
│   └── 09_handoff_checks.ipynb
│
├── part3_modeling/
│   ├── 01_frozen_eval.ipynb
│   ├── 01_freeze_emscad.py
│   ├── 02_leakage_audit.py
│   ├── 03_fraud_classifier.py
│   ├── 04_calibrate_fraud.py
│   ├── 05_synthetic_data.py
│   ├── 06_explain_fraud.py
│   ├── 07_mlflow_fraud.py
│   ├── 08_salary_semma.py
│   ├── 09_salary_uncertainty.py
│   └── 10_mlflow_salary.py
│
├── src/
│   ├── clean.py
│   ├── config.py
│   ├── embed.py
│   ├── leakage.py
│   ├── scratch.py
│   └── validate.py
│
├── agents/
│   └── pipeline.py
│
├── skills/
│   ├── profiling.md
│   ├── leakage_audit.md
│   ├── modeling.md
│   ├── evaluation.md
│   └── critic.md
│
├── reports/
│   ├── part3_report.md
│   ├── critic_log.md
│   ├── fraud_model_comparison.csv
│   ├── fraud_calibration_results.csv
│   ├── salary_model_comparison.csv
│   ├── salary_uncertainty_results.csv
│   └── synthetic_data_comparison.csv
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── eval/
│
├── tests/
├── models/
├── requirements-part1.txt
├── requirements-part3.txt
├── data_contract.yaml
└── README.md
```

---

## Datasets

### EMSCAD Fraud Dataset

The EMSCAD dataset contains approximately 17,880 job postings:

| Class | Count |
|---|---:|
| Legitimate | 17,014 |
| Fraudulent | 866 |

The fraud target is:

```text
fraudulent
```

The raw dataset is stored locally at:

```text
data/raw/fake_job_postings.csv
```

Raw datasets are not committed to GitHub.

### Cleaned Salary Dataset

The cleaned Part 1 dataset contains 10,189 technology postings.

The salary target is:

```text
salary_yearly_usd
```

Only 3,091 rows have observed yearly salary values. Rows with missing salary values or missing `company_id` are excluded from salary modeling.

The following fields are excluded to prevent leakage:

```text
salary_imputed
salary_is_imputed
pay_period
company_id
company_name
```

---

## Part 1: Data Foundation and MLOps

Part 1 prepares clean and trustworthy data for the rest of the project.

Major activities include:

- Spark-based ingestion
- Data-contract creation
- Schema validation
- Exploratory data analysis
- Privacy checks
- Deduplication
- Missing-value analysis
- Imputation
- Outlier detection
- Monitoring and governance
- Handoff validation

Important handoff files include:

```text
data/processed/postings_clean.parquet
data/processed/skills_long.parquet
data/processed/text_features.npz
data/processed/clusters.csv
```

---

## Part 2: Pattern Discovery and Application

Part 2 discovers patterns from job descriptions and structured job features.

Major activities include:

- TF-IDF text mining
- Skill extraction
- Skill normalization
- Association-rule mining
- Skill graph construction
- Role clustering
- Cluster evaluation
- Skill-demand trend analysis
- Geographic and temporal analysis
- RAG-based career analyst
- Streamlit application

Example Part 2 outputs include:

```text
data/processed/skills_long.parquet
data/processed/rules.csv
data/processed/clusters.csv
data/processed/skill_graph.gexf
data/processed/weekly_skill_trends.csv
data/processed/job_clusters.parquet
```

---

## Part 3: Predictive Modeling and Agents

Part 3 focuses on honest predictive modeling, uncertainty, experiment tracking, and agentic evaluation.

### Fraud Model Results

| Model | PR-AUC | ROC-AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Majority baseline | 0.0484 | 0.5000 | 0.0000 | 0.0000 |
| Scratch k-NN | 0.4842 | 0.7638 | 0.8679 | 0.5318 |
| Scikit-learn k-NN | 0.7193 | 0.9116 | 0.8679 | 0.5318 |
| Balanced logistic regression | 0.8924 | 0.9823 | 0.7978 | 0.8439 |

The final calibrated fraud model achieved:

| Metric | Result |
|---|---:|
| Selected threshold | 0.31 |
| Test PR-AUC | 0.8896 |
| Brier score | 0.0125 |
| Precision | 87.34% |
| Recall | 79.77% |
| False-positive rate | 0.59% |

The final false-positive rate was below the 5% business requirement.

### Leakage Audit

The following checks were completed:

| Check | Result |
|---|---|
| Target leakage | No suspicious target columns |
| Preprocessing leakage | Pipeline-based preprocessing passed |
| Shuffled-label test | ROC-AUC = 0.46 |
| Time leakage | Not applicable to EMSCAD |
| Company leakage | Not applicable to EMSCAD |

### SMOTE Results

| Method | PR-AUC | Precision | Recall |
|---|---:|---:|---:|
| No augmentation | 0.5763 | 100.00% | 17.92% |
| SMOTE | 0.5970 | 24.33% | 83.82% |

SMOTE improved recall but substantially reduced precision. The calibrated logistic-regression model remained the primary fraud model.

### Salary Model Results

The salary model used a company-disjoint split.

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Mean salary baseline | $68,066 | $41,730 | -0.00 |
| TF-IDF + structured Ridge | $56,332 | $30,600 | 0.31 |

| Split | Rows |
|---|---:|
| Training | 2,425 |
| Test | 642 |
| Company overlap | 0 |

### Salary Prediction Intervals

A conformal prediction method produced 90% salary prediction intervals.

| Metric | Result |
|---|---:|
| Target interval level | 90% |
| Observed coverage | 89.56% |
| Conformal radius | $56,753 |
| Average interval width | $113,506 |
| RMSE | $56,833 |
| MAE | $31,300 |
| R² | 0.302 |

### MLflow

MLflow uses a local SQLite database:

```text
mlflow.db
```

Registered models:

```text
fraud_model — version 2
salary_model — version 1
```

Start the MLflow dashboard:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open:

```text
http://127.0.0.1:5000
```

### Multi-Agent Pipeline

The agent pipeline contains:

- Planner
- Profiling Worker
- Leakage Audit Worker
- Modeling Worker
- Evaluation Worker
- Critic

Run the pipeline:

```bash
python agents/pipeline.py
```

Expected result:

```text
Fraud pipeline: GO
Overall project: GO
```

The Critic log is saved at:

```text
reports/critic_log.md
```

---

## Installation

Use Python 3.12.

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
```

Install Part 3 dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-part3.txt
```

Run the tests:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Running Part 3

### Fraud Evaluation

Create the frozen EMSCAD split:

```bash
python part3_modeling/01_freeze_emscad.py
```

Run the leakage audit:

```bash
python part3_modeling/02_leakage_audit.py
```

Compare fraud models:

```bash
python part3_modeling/03_fraud_classifier.py
```

Calibrate probabilities:

```bash
python part3_modeling/04_calibrate_fraud.py
```

Compare augmentation methods:

```bash
python part3_modeling/05_synthetic_data.py
```

Generate fraud explanations:

```bash
python part3_modeling/06_explain_fraud.py
```

Track the fraud model in MLflow:

```bash
python part3_modeling/07_mlflow_fraud.py
```

### Salary Evaluation

Run salary regression:

```bash
python part3_modeling/08_salary_semma.py
```

Generate salary intervals and explanations:

```bash
python part3_modeling/09_salary_uncertainty.py
```

Track the salary model in MLflow:

```bash
python part3_modeling/10_mlflow_salary.py
```

---

## Reproducibility and Governance

The project applies the following safeguards:

- Fixed random seed of 42
- Frozen evaluation splits
- Company-disjoint salary evaluation
- Training-only preprocessing
- Pipeline-based feature transformations
- No use of `salary_imputed` as a target or feature
- No test-set augmentation
- Threshold selection using training out-of-fold predictions
- Raw data excluded from GitHub
- MLflow experiment tracking
- Critic-based validation log

---

## Limitations

The EMSCAD fraud dataset does not include posting dates or company identifiers. Therefore, time- and company-based leakage checks are not applicable to that dataset.

The salary dataset contains observed salary values for only 3,091 postings. Twenty-four additional salary rows were excluded because their company identifiers were missing.

The salary model achieved moderate predictive performance with an R² of approximately 0.31.

Salary intervals were relatively wide, with an average width of approximately $113,506. This reflects uncertainty in public job-posting salary data and the limited number of observed salaries.

The SMOTE experiment improved recall but reduced precision.

An LLM-generated synthetic-posting experiment was not executed and is not included in the reported results.

---

## Future Improvements

Future improvements include:

- Collecting more salary-labeled job postings
- Adding stronger seniority and location features
- Adding company-level compensation features
- Testing gradient-boosting regression models
- Performing broader hyperparameter tuning
- Testing transformer-based text representations
- Performing external validation on newer job postings
- Running an LLM-generated synthetic-posting experiment
- Adding SHAP explanations for additional model families

---

## Team Contributions

### Part 1

Data ingestion, cleaning, validation, privacy checks, deduplication, imputation, outlier detection, and monitoring.

### Part 2

Text mining, skill extraction, association rules, skill graphs, clustering, trends, RAG career analysis, and Streamlit application.

### Part 3

Fraud classification, salary regression, leakage audits, calibration, uncertainty estimation, explainability, MLflow tracking, agent skills, Planner/Worker/Critic pipeline, and documentation.

---

## License and Academic Use

This repository was created for academic coursework in SJSU CMPE 255 Data Mining.

Raw datasets are not included in the repository. Users must download the datasets separately and follow their respective licenses and usage requirements.
