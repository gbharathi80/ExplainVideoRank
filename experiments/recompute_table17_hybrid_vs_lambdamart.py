"""Recompute Table 17 (Hybrid vs LambdaMART) from saved predictions.

Inputs (repository-relative):
  results/dec04_authoritative/phase_13/phase13_lak_hybrid_predictions.csv  (Hybrid scores, 888 accessible pairs)
  results/dec04_authoritative/phase_11/phase11_lambdamart_predictions.csv  (LambdaMART out-of-fold scores, 914 pairs)
  data/benchmark/lak2026_accessible_eval/lak2026_benchmark_eval_accessible.csv (888 accessible pairs)
LambdaMART predictions are restricted to the 888 accessible pairs without retraining (Section 4.7.1).
Per-topic metrics are compared with two-sided Wilcoxon signed-rank tests and 95% percentile
bootstrap CIs (5,000 resamples, seed 42). Holm correction is applied here within the 8 metrics;
the manuscript applies it across the 40 baseline comparisons (Tables 13-17), where all
Hybrid vs LambdaMART comparisons have Holm-adjusted p = 1.0000.
Output: results/dec04_authoritative/phase_18/phase18_hybrid_vs_lambdamart_statistics.csv
Usage:  python experiments/recompute_table17_hybrid_vs_lambdamart.py   (run from the repository root)
"""
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

H = "results/dec04_authoritative/phase_13/phase13_lak_hybrid_predictions.csv"
L = "results/dec04_authoritative/phase_11/phase11_lambdamart_predictions.csv"
A = "data/benchmark/lak2026_accessible_eval/lak2026_benchmark_eval_accessible.csv"
OUT_DIR = "results/dec04_authoritative/phase_18"
METRICS = ["NDCG@5", "NDCG@10", "MAP@10", "MRR", "Precision@5", "Precision@10", "Recall@5", "Recall@10"]

def topic_metrics(g, score):
    rel = g.sort_values(score, ascending=False)["relevance"].to_numpy(float)
    n_rel = rel.sum()
    def dcg(r, k):
        r = r[:k]
        return float(np.sum(r / np.log2(np.arange(2, len(r) + 2))))
    def ndcg(k):
        ideal = dcg(np.sort(rel)[::-1], k)
        return dcg(rel, k) / ideal if ideal > 0 else 0.0
    def ap(k):
        hits, s = 0, 0.0
        for i, r in enumerate(rel[:k], 1):
            if r > 0:
                hits += 1
                s += hits / i
        return s / min(n_rel, k) if n_rel > 0 else 0.0
    mrr = next((1.0 / i for i, r in enumerate(rel, 1) if r > 0), 0.0)
    return {"NDCG@5": ndcg(5), "NDCG@10": ndcg(10), "MAP@10": ap(10), "MRR": mrr,
            "Precision@5": rel[:5].sum() / 5, "Precision@10": rel[:10].sum() / 10,
            "Recall@5": rel[:5].sum() / n_rel if n_rel else 0.0,
            "Recall@10": rel[:10].sum() / n_rel if n_rel else 0.0}

def per_topic(df, score):
    return pd.DataFrame({t: topic_metrics(g, score) for t, g in df.groupby("topic_id")}).T[METRICS]

def holm(p):
    p = np.asarray(p); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def main():
    acc = pd.read_csv(A)[["topic_id", "video_id"]].drop_duplicates()
    hyb = per_topic(pd.read_csv(H), "hybrid_score")
    lm = per_topic(pd.read_csv(L).merge(acc, on=["topic_id", "video_id"]), "lambdamart_score").loc[hyb.index]
    rng = np.random.default_rng(42)
    rows = []
    for m in METRICS:
        d = (hyb[m] - lm[m]).to_numpy()
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        p = wilcoxon(hyb[m], lm[m]).pvalue
        rows.append({"metric": m, "topics": len(d), "hybrid_mean": hyb[m].mean(), "lambdamart_mean": lm[m].mean(),
                     "mean_difference": d.mean(), "ci_low": np.percentile(boots, 2.5),
                     "ci_high": np.percentile(boots, 97.5), "p_value": p})
    out = pd.DataFrame(rows)
    out["holm_p_value"] = holm(out["p_value"])
    out["significant_holm_0.05"] = out["holm_p_value"] < 0.05
    os.makedirs(OUT_DIR, exist_ok=True)
    out.to_csv(os.path.join(OUT_DIR, "phase18_hybrid_vs_lambdamart_statistics.csv"), index=False)
    print(out.round(4).to_string(index=False))

if __name__ == "__main__":
    main()
