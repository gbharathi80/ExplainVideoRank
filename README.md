# Explainable Educational Video Ranking Using Hybrid Semantic Intelligence and LLM-Assisted Engagement Analysis

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code, configurations, processed data and experimental outputs for the manuscript *Explainable Educational Video Ranking Using Hybrid Semantic Intelligence and LLM-Assisted Engagement Analysis* (submitted to *Multimedia Tools and Applications*).

The framework combines query-aware audience engagement evidence (Final Engagement Score, FES) with intrinsic content proxies (Intrinsic Quality Score, IQS) through an evidence-dependent adaptive weight, and produces score-grounded explanations. It is evaluated on a five-domain YouTube cohort (99 videos) and on the external LAK 2026 expert-annotated relevance benchmark (888 accessible topic–video pairs, 54 topics).

## 1. Framework

```text
                       ┌────────────────────────────────────┐
                       │   YouTube Search / LAK 2026 Query  │
                       └──────────────────┬─────────────────┘
                                          │
                 ┌────────────────────────┴────────────────────────┐
                 ▼                                                 ▼
 ┌───────────────────────────────┐                 ┌───────────────────────────────┐
 │   Audience Engagement (FES)   │                 │    Intrinsic Quality (IQS)    │
 │  - E5 Query-Comment Filtering │                 │  - Title/Desc Semantic Align  │
 │  - CardiffNLP RoBERTa Sent.   │                 │  - Duration Depth Proxy       │
 │  - Emotional Var. Consistency │                 │  - Type-Token Ratio (TTR)     │
 │  - Normalized Like/Comm Count │                 │  - Gemini 3.5 Teaching Score  │
 └───────────────┬───────────────┘                 └───────────────┬───────────────┘
                 │                                                 │
                 │       ┌──────────────────────────────────┐      │
                 └──────►│      Adaptive Hybrid Fusion      │◄─────┘
                         │  ES_i = ln(1 + C_rel_i)          │
                         │  alpha_i = ES_i / (ES_i + k)     │  (k = 5.0)
                         │  Hybrid_i = alpha*FES + (1-a)*IQS│
                         └────────────────┬─────────────────┘
                                          ▼
                         ┌──────────────────────────────────┐
                         │  Ranked Educational Videos +     │
                         │  Evidence Grounding & Audit      │
                         └──────────────────────────────────┘
```

Adaptive fusion (Eqs. 12–14 of the manuscript): `E_i = ln(1 + n_i)`, `alpha_i = E_i / (E_i + k)` with `k = 5`, and `H_i = alpha_i * FES_i + (1 - alpha_i) * IQS_i`, where `n_i` is the number of query-relevant comments of video `i`.

## 2. Repository structure

```text
├── configs/        config.yaml (all FES, IQS and fusion parameters) and .env.example
├── data/
│   ├── cohorts/
│   │   ├── dec04_99/                       final 99-video, five-domain cohort used in the manuscript
│   │   └── oct07_98_manuscript_baseline/   earlier 98-video collection (Revision 1), kept separately
│   └── benchmark/  LAK 2026 accessible evaluation set (888 pairs, 54 topics, 841 videos)
├── docs/           ENVIRONMENT_REQUIREMENTS.txt
├── experiments/    verification scripts and the Table 17 recomputation script
├── models/         RankNet checkpoint, tokenizer files, instructions for downloading large model weights
├── notebooks/      full pipeline notebooks (data collection, scoring, evaluation, statistics)
├── results/dec04_authoritative/   outputs of the final run, by phase (phase_09 … phase_20, runtime_v18)
├── src/            core modules: preprocessing, FES, IQS, hybrid ranking, evaluation, significance tests
└── tests/          pytest suite
```

The two cohorts are never mixed. All results reported in the manuscript come from the final run (`results/dec04_authoritative/`).

## 3. Where each result in the manuscript comes from

| Manuscript item | File(s) under `results/dec04_authoritative/` |
|---|---|
| FES, IQS and Hybrid scores of the 99-video cohort (Section 4.2) | `phase_09/revision_phase9d/`, `phase_09/revision_phase9e/`, `phase_09/revision_phase9f/` |
| Component ablation on the benchmark (Table 7) | `phase_13/phase13_lak_hybrid_component_ablation*.csv` |
| Adaptive vs fixed fusion (Table 8) | `phase_13/phase13_adaptive_vs_fixed_significance.csv`, `phase_13/phase13_adaptive_vs_fixed_bootstrap.csv` |
| Coefficient sensitivity (Tables 9–11) | `phase_14/` |
| Benchmark comparison with BM25, DPR, E5, RankNet, LambdaMART (Table 12) | `phase_13/phase13_lak_*_commoncohort_topic_metrics.csv`, `phase_11/phase11_lambdamart_predictions.csv`, `phase_15/` |
| Statistical comparisons with each baseline (Tables 13–17) | `phase_16/phase16_holm_32_baseline_comparisons.csv`, `phase_18/phase18_hybrid_vs_lambdamart_statistics.csv` |
| Hybrid vs individual components (Table 18) | `phase_19/` |
| Relevance discrimination and error analysis (Table 19, Section 4.10) | `phase_20/` |
| Explanation audit (Table 20) | `phase_17/` |
| Runtime and scalability (Tables 21–23) | `runtime_v18/`, `phase_12/phase12_*scalability*.csv`, `phase_12/phase12_runtime_measurements.csv` |

`phase_18/phase18_hybrid_vs_lambdamart_statistics.csv` is produced by `experiments/recompute_table17_hybrid_vs_lambdamart.py` from the saved Hybrid and LambdaMART out-of-fold predictions.

## 4. Reproducing the checks

```bash
pip install -r requirements.txt
pytest tests/ -v
python experiments/verify_adaptive_alpha.py
python experiments/verify_sensitivity_and_iqs.py
python experiments/verify_holm_corrections.py
python experiments/verify_master_outputs.py
python experiments/recompute_table17_hybrid_vs_lambdamart.py
```

To re-run the full pipeline, use the notebooks in `notebooks/` with your own keys (copy `.env.example` to `.env`): a YouTube Data API key for data collection and a Google Gemini API key for teaching scores and explanations. The prompts used for the teaching score and for the explanations are in the notebooks.

## 5. Data notes

- **YouTube comments.** In accordance with the YouTube API Services Terms of Service, comment text is not redistributed. Comment files keep identifiers and derived numerical fields only; the text can be re-collected from the YouTube Data API.
- **LAK 2026 benchmark.** The benchmark was created by Molavi Hajiagha et al. (LAK 2026, https://doi.org/10.1145/3785022.3785073). Its ground-truth database is available from the benchmark authors (https://2ly.link/27QHn) and their code at https://gitlab.com/edoer-research/lak2026-embedding-based-ranking. The large SQLite database is not included here (see `data/benchmark/README.md`).
- **Model weights.** Large pretrained weights are not included; `models/README.md` gives the sources and checksums.
- **Run-to-run variation.** YouTube data change over time and LLM outputs (teaching scores and explanations) can vary between runs and model versions, so a fresh run will give slightly different values from those reported.

## 6. License

MIT (see `LICENSE`).
