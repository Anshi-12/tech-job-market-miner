# Part 1 results: Data Foundation and MLOps

## Pipeline in numbers
- Raw postings: **123,849** → tech postings: **11,681**
  → after cleaning: **11,675** → after de-duplication: **10,189**.
- Exact duplicates removed: 814; near duplicates removed: 672
  (similarity ≥ 0.97, same company, similar title).
- Embeddings: tfidf-svd-fallback (TfidfVectorizer+TruncatedSVD, 256 dims).
- Salary imputation winner: **MICE**.
- Outliers flagged: 20 salary, 44 content.
- Drift monitoring: 8 batches (8 equal time-ordered chunks), 9 alerts, largest PSI
  0.197; batches failing the contract: 0.
- Handoff checks: 11 of 11 passed.

## Cleaning log
| rule | rows_removed | rows_changed | note |
|---|---|---|---|
| R1 drop duplicate job_id | 0 | 0 | nan |
| R2 drop missing title | 0 | 0 | nan |
| R3 drop description under 50 characters | 6 | 0 | includes missing descriptions |
| R4 remove emails, phones and URLs | 0 | 3329 | 2424 emails, 1235 phones, 2207 URLs |
| R5 convert salary to yearly USD | 0 | 3413 | rows with a usable yearly salary |
| R6 null non-USD salary | 0 | 1 | nan |
| R7 null salary outside $10k-$1M | 0 | 58 | nan |
| R8 clean title and parse seniority | 0 | 9608 | rows with a known seniority |
| R9 standardise work type | 0 | 32 | rows mapped to OTHER |
| R10 parse US state from location | 0 | 8472 | rows with a state |
| R11 drop missing or impossible listing date | 0 | 0 | nan |

## Imputation benchmark (mean over 3 seeds, USD)
| method | MAE | RMSE | median_abs_pct_error |
|---|---|---|---|
| KNN | 32761.0 | 53662.0 | 19.0 |
| MICE | 30004.0 | 51652.0 | 17.0 |
| mean | 41946.0 | 64105.0 | 23.0 |
| median | 41827.0 | 63522.0 | 23.0 |

## EDA insights
1. 11,681 tech postings over 16 days; the busiest day had 3,598 postings.
2. Only 30% of postings show any salary, so salary analysis covers a minority of postings and imputation (notebook 06) needs care.
3. Salary is shown most often for TEMPORARY (51%) and least often for VOLUNTEER (8%): missingness depends on work type, so it is not missing completely at random.
4. The most common pay period is YEARLY (69% of postings with a salary); hourly pay is 30%, so converting units matters.
5. 58 salaries fall outside $10k-$1M after conversion and 1 are not in USD; both are removed in cleaning.
6. 0 duplicate job IDs and 6 descriptions under 50 characters need removing.
7. 28% of postings explicitly allow remote work.
8. Median description length is 3,009 characters, long enough for text mining and embeddings.
9. max_salary and min_salary are missing together in 72.4% of rows, so they come from the same unfilled part of the posting form.

## Figures
See `reports/part1/figures/` (missing values, postings per day, salary conversion, distance distribution,
nearest-neighbour similarity, imputation benchmark, outliers, drift heatmap).
