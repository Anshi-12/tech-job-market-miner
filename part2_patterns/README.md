# Part 2 — Pattern Discovery and Market Intelligence

## Project Overview

Tech Job Market Miner — CMPE 255

This component analyzes 23,927 technology job postings
using data mining, machine learning, natural language
processing, graph analytics and generative AI.

## Implementation

| Notebook | Functionality |
|---|---|
| 01_text_dimred.ipynb | Skill extraction, TF-IDF, PCA, UMAP and t-SNE |
| 02_distillation.ipynb | Gemini teacher and lightweight student model |
| 03_association.ipynb | Apriori, FP-Growth and association rules |
| 04_skill_graph.ipynb | Skill networks, PageRank and Louvain communities |
| 05_clustering.ipynb | K-Means, DBSCAN, HDBSCAN and hierarchical clustering |
| 06_trends_geo.ipynb | Trends, forecasting, salary geography and work arrangements |
| 07_rag_agent.ipynb | RAG career recommendation and citation evaluation |

## Key Results

- Job postings analyzed: 23,927
- Technical skills identified: 101
- Skill occurrences extracted: 51,915
- Keyword extraction F1: 91.43%
- Gemini teacher F1: 89.12%
- Student model F1: 56.04%
- Observed student inference speedup: approximately 526x
- Frequent itemsets: 843
- Association rules: 1,215
- Skill network: 101 nodes and 220 edges
- Interpretable job clusters: 8
- Geographic analysis: 50 states and Washington DC
- Forecasting: seven-day experimental skill demand
- Linear regression beat the naive baseline for 4 of 5 skills
- RAG evaluation: 10 of 10 questions passed
- Valid citation IDs: 129 of 129
- Average RAG response time: 4.73 seconds

## Installation

From the repository root:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-part2.txt

## Required Data

Run the Part 1 data preparation pipeline or obtain its
generated artifacts from the project team.

The following runtime files must exist in data/processed:

- postings_clean.parquet
- embeddings.npy
- embeddings_job_ids.csv
- skills_long.parquet
- job_clusters.parquet

Large Part 1 artifacts are not bundled in this contribution.
Embedding rows must align with embeddings_job_ids.csv.

Run the Part 2 notebooks in numerical order to regenerate
the analytical outputs as needed.

## Streamlit Dashboard

From the repository root:

    python -m streamlit run streamlit_app.py

Open http://localhost:8501

Dashboard features:

- Market overview
- Technical skill analysis
- Association rule mining
- Interactive skill network
- Job role clustering
- Weekly trends and forecasting
- Interactive geographical salary map
- Work arrangement analysis
- Model evaluation
- AI career recommendation agent

## Gemini API Configuration

Set the GEMINI_API_KEY environment variable locally.

In zsh, enter the key without displaying it:

    read -rs "GEMINI_API_KEY?Enter Gemini API key: "
    export GEMINI_API_KEY

The dashboard supports retrieval and skill-gap analysis
without an API key. Generative career advice requires Gemini.

Never commit API credentials.

## Limitations

- The dataset represents a short historical period in April 2024.
- Forecasts are experimental rather than current market predictions.
- Clustering exhibits substantial overlap between job categories.
- Work arrangements are inferred using text-based heuristics.
- Salary availability varies across postings and locations.
- Citation validation confirms retrieved job ID matching,
  not complete factual accuracy.
- Part 3 predictive models require separate team integration.

## Contribution

Shanila Nehlin — Part 2 implementation, data mining,
pattern discovery, RAG career agent and Streamlit dashboard.

