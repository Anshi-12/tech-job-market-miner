# Part 1: Data Foundation and MLOps

Owner: Part 1 of the [Tech Job-Market Miner](https://github.com/Anshi-12/tech-job-market-miner) team project
(SJSU CMPE 255, Fall 2026).

Part 1 turns the raw Kaggle **LinkedIn Job Postings** dataset into clean, private, de-duplicated data with
embeddings, outlier flags and drift monitoring, and hands it to Parts 2 and 3. It depends on no other part.

## Notebooks (run in order)

| # | Notebook | What it does | Main outputs |
|---|---|---|---|
| 01 | `01_ingest_spark.ipynb` | Downloads the data, loads 6 tables with **PySpark**, joins them, keeps tech postings | `data/interim/postings_joined.parquet` |
| 02 | `02_data_contract.ipynb` | Defines the **data contract**, proves the validator catches violations, audits the raw data | `reports/part1/raw_contract_audit.csv` |
| 03 | `03_eda.ipynb` | ydata-profiling, Sweetviz, pandas-dq, **scratch missing-value report**, plots, insights | `reports/part1/profile.html`, `sweetviz.html`, `eda_insights.md` |
| 04 | `04_clean_privacy.ipynb` | 11 logged cleaning rules; salary to yearly USD; **removes emails, phones, URLs** | `data/interim/postings_cleaned.parquet`, `cleaning_log.csv` |
| 05 | `05_dedup.ipynb` | Exact + **embedding-based near-duplicate removal**; **scratch distance matrix** vs scikit-learn | `embeddings.npy`, `postings_clean_v0.parquet` |
| 06 | `06_imputation.ipynb` | Missingness tests (MCAR/MAR); **mean vs median vs KNN vs MICE** benchmark; final handoff file | `postings_clean.parquet`, `imputation_choice.json` |
| 07 | `07_outliers.ipynb` | Salary outliers (IQR + robust z) and content outliers (**Isolation Forest, LOF, autoencoder**) | `outlier_flags.csv` |
| 08 | `08_monitoring.ipynb` | Simulated stream, **PSI from scratch**, contract check per batch, **data card** | `drift_psi_by_batch.csv`, `reports/data_card.md` |
| 09 | `09_handoff_checks.ipynb` | Final gate: 11 checks on every handoff file; writes the handoff README and results summary | `data/processed/README.md`, `reports/part1/part1_results.md` |

Shared code is in `src/` (`config.py`, `clean.py`, `scratch.py`, `validate.py`, `embed.py`), the contract is
`data_contract.yaml`, and unit tests are in `tests/`.

## How to run on your own computer (VS Code, Windows)

One-time setup:
1. Install **Java 17** (Eclipse Temurin 17 from adoptium.net). In the installer, turn on **Set JAVA_HOME**.
   Check in a new terminal: `java -version` should say 17 or higher.
2. In VS Code install the **Python** and **Jupyter** extensions.
3. Open the repo folder in VS Code, open a terminal (**Terminal → New Terminal**, PowerShell) and run:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements-part1.txt
   python -m pytest tests -q
   ```
   If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.
   All 9 tests should pass.

Run the pipeline:
4. Open `part1_data/01_ingest_spark.ipynb`, click **Select Kernel** (top right) → **Python Environments** →
   `.venv`, then **Run All**. Do the same for 02 → 09, in order.
5. Notebook 01 downloads the Kaggle dataset. If it asks for credentials, create a token on Kaggle
   (**Settings → API → Create New Token**) and save the downloaded `kaggle.json` to
   `C:\Users\<your user>\.kaggle\kaggle.json`, then run 01 again.
6. Notebook 05 computes sentence embeddings on the CPU; expect roughly 10–20 minutes on the full data.

## How to run in Google Colab (alternative)

Push the code to GitHub first, then in Colab use **File → Open notebook → GitHub** and open the notebooks from
`Anshi-12/tech-job-market-miner`. The first cell mounts Google Drive and clones the repo to
`MyDrive/tech-job-market-miner`, so results persist between notebooks. Use a T4 GPU for notebook 05.

## How to save the results to GitHub

Commit the notebooks **with their outputs**, plus `data/processed/` and `reports/`:
```powershell
git checkout -b part1
git add .
git commit -m "Part 1: data foundation and MLOps pipeline with results"
git push -u origin part1
```
Then open a pull request from `part1` into `main` on GitHub and merge it. `data/raw`, `data/interim` and `.venv`
are git-ignored on purpose.

## What Parts 2 and 3 get

See `data/processed/README.md` (written by notebook 09) for every file, the column dictionary and the
**leakage rules**. In short: one row per de-duplicated tech posting in `postings_clean.parquet`, aligned
384-dimensional embeddings in `embeddings.npy`, outlier flags, and the imputation decision.
An early file, `postings_clean_v0.parquet`, appears after notebook 05 so teammates can start before 06–09 finish.

## Methodology and syllabus coverage

KDD stages covered: **Selection** (01), **Preprocessing** (02–04, 06), **Transformation** (05) and data-quality
evaluation (07–09).

| Syllabus topic | Where |
|---|---|
| Big-data tools (Spark) | 01 |
| Modern loop: data contract → frozen eval → monitor | 02, 08, 09 |
| Data preparation, auto cleaning, missing-value report from scratch | 03, 04 |
| Data proximity, pairwise distance from scratch, de-duplication with clustering | 05 |
| Missing-data mechanisms (MCAR/MAR/MNAR), imputation | 06 |
| Outlier detection, autoencoders | 07 |
| Data streams, monitoring, PSI | 08 |
| Data governance, privacy-preserving data mining | 04, 08 |

## Troubleshooting

* **Java error in 01:** install Java 17, make sure `JAVA_HOME` is set, then close and reopen VS Code so it sees it.
* **"Did not find winutils.exe" warning on Windows:** harmless; Part 1 never uses Spark's Parquet writer.
* **Notebook 03 import error for ydata-profiling / sweetviz:** run `pip install -r requirements-part1.txt` again
  inside the activated `.venv`, then restart the notebook kernel.
* **Colab: Drive copy is out of date** after you push new code: delete `MyDrive/tech-job-market-miner` and re-run.
* **sentence-transformers cannot download the model:** notebook 05 falls back to TF-IDF + SVD embeddings and
  records this in `embeddings_meta.json`. Re-run 05 when the internet is back to get the real embeddings.
