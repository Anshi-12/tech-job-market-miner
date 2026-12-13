# Handoff files from Part 1 (Data Foundation and MLOps)

Produced by `part1_data/01`–`09`. All files passed `part1_data/09_handoff_checks.ipynb`.

| File | What it is | Rows |
|---|---|---|
| `postings_clean.parquet` | One row per de-duplicated tech posting; follows `data_contract.yaml` | 10,189 |
| `postings_clean_v0.parquet` | Early version written by notebook 05 (no salary imputation). Use the final file instead. | – |
| `embeddings.npy` | TfidfVectorizer+TruncatedSVD sentence embeddings, 256 dims, L2-normalised, float32 | 10,189 |
| `embeddings_job_ids.csv` | `job_id` for each embedding row, same order as `embeddings.npy` and `postings_clean.parquet` | 10,189 |
| `embeddings_meta.json` | How the embeddings were made | – |
| `outlier_flags.csv` | Salary and content outlier flags and scores per posting | 10,189 |
| `imputation_choice.json` | Salary imputation benchmark result and chosen method | – |

## How to load

```python
import numpy as np, pandas as pd
postings = pd.read_parquet("data/processed/postings_clean.parquet")
emb = np.load("data/processed/embeddings.npy")            # row i belongs to postings.iloc[i]
flags = pd.read_csv("data/processed/outlier_flags.csv")    # merge on job_id
```

## Rules to avoid leakage (Part 3)

1. The salary **target** is `salary_yearly_usd` (posted salaries only). Drop rows where it is missing.
2. Never use `salary_imputed` or `salary_is_imputed` as a target or a feature.
3. `is_salary_outlier`, `iqr_salary` and `robust_z_salary` come from the salary itself: use them only to filter
   training rows (decided before the split), never as features.
4. Near-duplicates are already merged (`dup_group_size` > 1 means a posting stands for several reposts), so the same
   job cannot appear in both train and test. Still split by `company_id` (group split) as planned.

## Notes for Part 2

- `job_functions` holds LinkedIn's broad job functions, not fine-grained skills; extract skills from
  `description_clean`.
- Emails, phone numbers and URLs in descriptions are replaced by `[EMAIL]`, `[PHONE]` and `[URL]`; drop these tokens
  before TF-IDF.

## Column dictionary (from `data_contract.yaml`)

| Column | Type | Nullable | Rules | Description |
|---|---|---|---|---|
| `job_id` | int64 | no | unique | LinkedIn job posting ID |
| `title` | str | no |  | Original job title |
| `title_clean` | str | no |  | Lower-cased title without seniority words or bracketed notes |
| `seniority` | str | no | one of 9 values | Seniority parsed from the title, falling back to LinkedIn experience level |
| `company_id` | float64 | yes |  | LinkedIn company ID (float because it can be missing) |
| `company_name` | str | yes |  | Company name |
| `location` | str | yes |  | Location text as posted |
| `state` | str | yes | one of 51 values | Two-letter US state parsed from location (missing for remote or national postings) |
| `work_type` | str | no | in ['FULL_TIME', 'PART_TIME', 'CONTRACT', 'TEMPORARY', 'INTERNSHIP', 'VOLUNTEER', 'OTHER'] | Employment type |
| `experience_level` | str | yes |  | LinkedIn experience level as posted |
| `remote_allowed` | bool | no |  | True if the posting allows remote work |
| `listed_date` | datetime64[ns] | no | range [2015-01-01, 2030-12-31] | Date and time the posting was listed |
| `pay_period` | str | yes | in ['HOURLY', 'DAILY', 'WEEKLY', 'BIWEEKLY', 'MONTHLY', 'YEARLY'] | Pay period of the posted salary |
| `salary_yearly_usd` | float64 | yes | range [10000, 1000000] | Posted salary converted to yearly USD. Missing when not posted. Use only this column as a salary target. |
| `salary_imputed` | float64 | no | range [10000, 1000000] | salary_yearly_usd with missing values filled by the method chosen in notebook 06. Never use as a target. |
| `salary_is_imputed` | bool | no |  | True where salary_imputed was filled in rather than posted |
| `description_clean` | str | no | length >= 50 | Job description with emails, phone numbers and URLs replaced by [EMAIL], [PHONE], [URL] |
| `description_length` | int64 | no | range [50, inf] | Number of characters in description_clean |
| `industries` | str | yes |  | Industry names joined with "; " |
| `job_functions` | str | yes |  | LinkedIn job functions (the dataset's "skills" table) joined with "; ". These are broad functions, not fine-grained skills. |
| `pii_email_count` | int64 | no | range [0, inf] | Emails removed from the description |
| `pii_phone_count` | int64 | no | range [0, inf] | Phone numbers removed from the description |
| `pii_url_count` | int64 | no | range [0, inf] | URLs removed from the description |
| `dup_group_size` | int64 | no | range [1, inf] | Number of near-duplicate postings merged into this row (1 = unique) |
| `tech_match_rule` | str | no | in ['title', 'job_function', 'title+job_function'] | Which rule selected this posting as a tech posting |
