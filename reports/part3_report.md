# Part 3 — Predictive Modeling and Agentic Pipeline

## 1. Overview

Part 3 focused on predictive modeling, leakage prevention, uncertainty estimation, experiment tracking, and multi-agent evaluation.

The main objectives were:

- Detect fraudulent job postings.
- Predict yearly salaries for technology jobs.
- Prevent target, time, group, and preprocessing leakage.
- Compare class-imbalance strategies.
- Generate calibrated probabilities and salary prediction intervals.
- Track experiments using MLflow.
- Build a Planner/Worker/Critic pipeline.

All experiments used random seed `42`.

---

## 2. Fraud Classification

### 2.1 Dataset

The EMSCAD dataset contained 17,880 job postings.

| Class | Count |
|---|---:|
| Legitimate postings | 17,014 |
| Fraudulent postings | 866 |

Fraudulent postings represented approximately 4.8% of the data. Because the fraudulent class was rare, PR-AUC, precision, recall, calibration, and false-positive rate were prioritized over accuracy.

### 2.2 Model Comparison

The following models were compared:

- Majority-class baseline
- Scratch k-NN
- Scikit-learn k-NN
- Balanced logistic regression with TF-IDF features

| Model | PR-AUC | ROC-AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Majority baseline | 0.0484 | 0.5000 | 0.0000 | 0.0000 |
| Scratch k-NN | 0.4842 | 0.7638 | 0.8679 | 0.5318 |
| Scikit-learn k-NN | 0.7193 | 0.9116 | 0.8679 | 0.5318 |
| Balanced logistic regression | 0.8924 | 0.9823 | 0.7978 | 0.8439 |

Balanced logistic regression was selected as the primary fraud model because it achieved the highest PR-AUC and strong recall.

---

## 3. Fraud Model Calibration

The logistic-regression model was calibrated using five-fold cross-validation on the training data.

The test set was not used for threshold selection.

A decision threshold of `0.31` was selected using out-of-fold training predictions while enforcing a maximum 5% false-positive rate on legitimate postings.

| Metric | Result |
|---|---:|
| Selected threshold | 0.31 |
| Test PR-AUC | 0.8896 |
| Test Brier score | 0.0125 |
| Test precision | 87.34% |
| Test recall | 79.77% |
| Test false-positive rate | 0.59% |

The final false-positive rate was substantially below the required 5% business constraint.

Generated artifacts:

```text
reports/fraud_calibration_results.csv
reports/fraud_reliability_curve.png
```

---

## 4. Leakage Audit

The following leakage checks were performed.

| Leakage Type | Result |
|---|---|
| Target leakage | No suspicious target columns remained |
| Preprocessing leakage | TF-IDF was fitted inside the training pipeline |
| Shuffled-label leakage | ROC-AUC = 0.46, close to random chance |
| Time leakage | Not applicable because EMSCAD has no posting-date field |
| Company leakage | Not applicable because EMSCAD has no company-ID field |

The shuffled-label test produced a ROC-AUC close to 0.5, indicating that the model did not retain a strong predictive signal after labels were shuffled.

The salary dataset used a separate company-disjoint split because it contained `company_id`.

---

## 5. Synthetic Data and SMOTE

SMOTE was applied only to the training data. The frozen test set was never augmented.

| Method | PR-AUC | Precision | Recall |
|---|---:|---:|---:|
| No augmentation | 0.5763 | 100.00% | 17.92% |
| SMOTE | 0.5970 | 24.33% | 83.82% |

SMOTE slightly improved PR-AUC and substantially improved recall. However, it reduced precision because it generated more false-positive predictions.

The calibrated TF-IDF logistic-regression model remained the primary fraud model. SMOTE was retained as a comparison experiment.

Generated artifact:

```text
reports/synthetic_data_comparison.csv
```

An LLM-generated fake-posting experiment was not included because it was not executed. This prevents the report from claiming an experiment that was not actually performed.

---

## 6. Fraud Explainability

Global and local explanations were generated for the logistic-regression fraud model.

Global explanations identify terms associated with fraudulent or legitimate postings based on model coefficients.

Local explanations identify the strongest term contributions for an individual test posting.

Generated artifacts:

```text
reports/fraud_global_term_importance.csv
reports/fraud_global_term_importance.png
reports/fraud_local_explanation.csv
```

Positive coefficients indicate stronger association with the fraudulent class. Negative coefficients indicate stronger association with legitimate postings.

---

## 7. Salary Regression

### 7.1 Data Preparation

The cleaned Part 1 dataset contained 10,189 technology postings.

There were 3,091 postings with observed values for `salary_yearly_usd`.

Rows with missing salary values were removed. An additional 24 salary rows were removed because their `company_id` values were missing. This was necessary because company-disjoint evaluation cannot be guaranteed without a company identifier.

The following fields were excluded from the model:

```text
salary_imputed
salary_is_imputed
pay_period
company_id
company_name
```

The target was:

```text
salary_yearly_usd
```

The imputed salary estimate was not used as either a target or feature.

### 7.2 Company-Disjoint Split

The salary data was split by `company_id`.

| Split | Rows |
|---|---:|
| Training | 2,425 |
| Test | 642 |
| Company overlap | 0 |

No company appeared in both the training and test sets.

### 7.3 Salary Model Comparison

The baseline predicted the mean salary from the training set.

The primary model used:

- TF-IDF text features
- Seniority
- Location
- State
- Work type
- Experience level
- Description length
- Remote-work indicator
- Ridge regression

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Mean salary baseline | $68,066 | $41,730 | -0.00 |
| TF-IDF + structured Ridge | $56,332 | $30,600 | 0.31 |

The Ridge model improved over the mean baseline on RMSE and MAE and explained approximately 31% of salary variation in the company-disjoint test set.

Generated artifact:

```text
reports/salary_model_comparison.csv
```

---

## 8. Salary Uncertainty

A conformal prediction method was used to produce 90% salary prediction intervals.

The calibration split was separated by company, and the final test set was kept untouched until evaluation.

| Metric | Result |
|---|---:|
| Target interval level | 90% |
| Observed test coverage | 89.56% |
| Conformal radius | $56,753 |
| Average interval width | $113,506 |
| RMSE | $56,833 |
| MAE | $31,300 |
| R² | 0.302 |

The observed coverage of 89.56% was close to the target 90%. This indicates that the conformal intervals provided a reasonably calibrated estimate of salary uncertainty.

Generated artifacts:

```text
reports/salary_uncertainty_results.csv
reports/salary_prediction_intervals.csv
reports/salary_prediction_scatter.png
reports/salary_global_feature_importance.csv
```

---

## 9. MLflow Experiment Tracking

MLflow was used with a local SQLite tracking database.

Database:

```text
mlflow.db
```

Registered models:

```text
fraud_model — version 2
salary_model — version 1
```

Tracked information included:

- Model parameters
- Training and test row counts
- PR-AUC
- Precision
- Recall
- False-positive rate
- Brier score
- RMSE
- MAE
- R²
- Conformal coverage
- Reliability curve
- Explainability artifacts
- Salary interval artifacts

The MLflow dashboard can be launched with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

## 10. Multi-Agent Pipeline

The Part 3 agent pipeline included:

- Planner
- Profiling Worker
- Leakage Audit Worker
- Modeling Worker
- Evaluation Worker
- Critic

The Planner defined the execution stages. The workers checked the data, leakage safeguards, model artifacts, evaluation reports, and MLflow outputs.

The Critic returned the following final decision:

```text
Fraud pipeline: GO
Overall project: GO
```

The Critic log was saved as:

```text
reports/critic_log.md
```

The agent skills were stored in:

```text
skills/profiling.md
skills/leakage_audit.md
skills/modeling.md
skills/evaluation.md
skills/critic.md
```

---

## 11. Reproducibility and Governance

The following safeguards were applied:

- Random seed fixed at 42.
- Fraud evaluation indices were frozen.
- Salary train/test split was company-disjoint.
- TF-IDF and other preprocessing were fitted only on training data.
- The fraud threshold was selected using training out-of-fold predictions.
- The test set was not augmented.
- `salary_imputed` was excluded from salary modeling.
- Imputed salary values were not used as the target.
- Raw Kaggle datasets were not committed to GitHub.
- MLflow tracked model parameters, metrics, and artifacts.
- The Critic recorded the final pipeline decision.

---

## 12. Limitations

The fraud dataset did not include posting dates or company identifiers. Therefore, time- and company-based leakage checks were not applicable to EMSCAD.

The salary dataset contained observed salary values for only 3,091 postings. Twenty-four additional rows were removed because their company identifiers were missing.

The salary model achieved moderate predictive performance with an R² of approximately 0.31.

Salary intervals were relatively wide, with an average width of approximately $113,506. This reflects uncertainty in public job-posting salary data and the limited number of observed salaries.

The SMOTE experiment improved recall but reduced precision. Therefore, SMOTE was not selected as the primary fraud model.

An LLM-generated synthetic-posting experiment was not executed and is not included in the reported results.

---

## 13. Future Improvements

Future work could include:

- Collecting more salary-labeled job postings.
- Adding stronger seniority and location features.
- Adding company-level compensation features.
- Testing gradient-boosting regression models.
- Performing broader hyperparameter tuning.
- Testing transformer-based text representations.
- Adding external validation using a newer job-posting dataset.
- Running and evaluating LLM-generated synthetic fraud postings.
- Adding SHAP-based explanations for additional model families.