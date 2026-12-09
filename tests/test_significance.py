"""
Unit tests for statistical significance: paired Wilcoxon signed-rank test,
bootstrap CI, and Holm-Bonferroni multiple-testing correction against authoritative outputs.
"""

from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from src.significance import (
    paired_wilcoxon_test,
    bootstrap_confidence_interval,
    holm_bonferroni_correction,
)

BASE_DIR = Path(__file__).resolve().parent.parent


def test_paired_wilcoxon_identical():
    a = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    res = paired_wilcoxon_test(a, a)
    assert res["mean_difference"] == 0.0
    assert res["p_value"] == 1.0


def test_paired_wilcoxon_distinct():
    a = np.array([0.6, 0.7, 0.8, 0.85, 0.9, 0.75, 0.82, 0.88, 0.91, 0.79])
    b = np.array([0.4, 0.5, 0.6, 0.65, 0.7, 0.55, 0.62, 0.68, 0.71, 0.59])
    res = paired_wilcoxon_test(a, b)
    assert res["mean_difference"] > 0.0
    assert res["p_value"] < 0.01


def test_bootstrap_confidence_interval():
    data = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    mean, lower, upper = bootstrap_confidence_interval(data, n_rounds=2000, random_seed=42)
    assert np.isclose(mean, 0.7)
    assert lower < mean < upper
    assert 0.5 <= lower
    assert upper <= 0.9


def test_holm_bonferroni_matches_authoritative_phases():
    res_dir = BASE_DIR / "results" / "dec04_authoritative"

    # Phase 16: 32 baseline comparisons -> 0 significant
    p16 = pd.read_csv(res_dir / "phase_16" / "phase16_holm_32_baseline_comparisons.csv")
    rej16, adj16 = holm_bonferroni_correction(p16["p_value"].to_numpy(dtype=float))
    assert np.allclose(adj16, p16["holm_adjusted_p_32"].to_numpy(dtype=float), atol=1e-12)
    assert int(rej16.sum()) == 0

    # Phase 19: 24 component comparisons -> 0 significant
    p19 = pd.read_csv(res_dir / "phase_19" / "phase19_hybrid_vs_components_statistics.csv")
    rej19, adj19 = holm_bonferroni_correction(p19["Raw_p"].to_numpy(dtype=float))
    assert np.allclose(adj19, p19["Holm_p"].to_numpy(dtype=float), atol=1e-12)
    assert int(rej19.sum()) == 0

    # Phase 20: paired AUC comparisons
    p20 = pd.read_csv(res_dir / "phase_20" / "phase20_paired_auc_statistics.csv")
    rej20, adj20 = holm_bonferroni_correction(p20["wilcoxon_p"].to_numpy(dtype=float))
    assert np.allclose(adj20, p20["holm_adjusted_p"].to_numpy(dtype=float), atol=1e-12)
    sig_comps = set(p20.loc[rej20, "comparison"])
    assert "Hybrid vs fes_full" in sig_comps
    assert "Hybrid vs semantic_alignment" not in sig_comps
    assert "Hybrid vs intrinsic_quality_score" not in sig_comps
