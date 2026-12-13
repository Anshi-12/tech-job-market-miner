# Data card: Tech job postings (CMPE 255 Tech Job-Market Miner)

## Source
- Kaggle dataset `arshkon/linkedin-job-postings` (LinkedIn job postings), retrieved 2026-12-13T02:18:24+00:00.
- Check the dataset's Kaggle page for its licence and terms before any reuse outside coursework.

## Contents
- **10,189 de-duplicated tech postings**, listed 2024-04-05 to 2024-04-20.
- One row per posting; 26 columns, defined and enforced by `data_contract.yaml`.
- Posted salary available for 30.3% of postings.
- Work types: FULL_TIME 67.4%, CONTRACT 30.1%, INTERNSHIP 0.8%, PART_TIME 0.8%.

## How it was built
1. **Selection:** 123,849 raw postings → 11,681 tech postings
   (title rule; LinkedIn's IT job function is recorded but too broad to use alone).
2. **Cleaning:** 11 logged rules (`reports/part1/cleaning_log.csv`), including salary conversion to yearly USD
   and removal of invalid rows.
3. **Privacy:** emails, phone numbers and URLs replaced with tokens (2424 emails, 1235 phones, 2207 URLs).
4. **De-duplication:** 814 exact and 672 near duplicates removed
   (embedding similarity ≥ 0.97, same company and title similarity ≥ 0.6).
5. **Imputation:** missing salaries filled with **MICE** (benchmark in `reports/part1/imputation_benchmark.csv`),
   stored separately in `salary_imputed` with a `salary_is_imputed` flag.
6. **Outliers:** 20 salary outliers and 44 content outliers flagged, not removed.

## Intended uses
- Coursework analysis of skill patterns, role clusters, skill demand and salary drivers for tech jobs.
- Training and evaluating the course's salary and fake-posting models (Parts 2 and 3).

## Not intended for
- Judging or ranking individual companies or recruiters.
- Salary advice for a specific person: posted ranges are not actual pay.
- Using `salary_imputed` as ground truth or as a model target.

## Known limits and biases
- **Platform bias:** LinkedIn postings only; roles posted elsewhere are missing.
- **Geography:** mostly US postings; 27.4% have no parseable US state (remote or nationwide).
- **Time window:** 14 days of postings; trends may not generalise beyond it.
- **Salary missingness:** not missing at random; it depends on work_type, seniority, tech_match_rule
  (`reports/part1/salary_missingness_tests.csv`); salary analysis over-represents postings that disclose pay.
- **Tech filter:** rule-based; some tech roles with unusual titles may be missed and a few borderline roles included.

## Monitoring
- Drift is measured with PSI on a simulated stream of batches (`reports/part1/drift_psi_by_batch.csv`).
  Largest PSI seen: 0.197; alerts: 9.
- Rule: PSI > 0.25 on a model input, or any data-contract failure, means retrain or investigate.

## Owner
Part 1 (Data Foundation and MLOps), Tech Job-Market Miner team, SJSU CMPE 255, Fall 2026.
