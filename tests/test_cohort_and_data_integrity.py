"""
Regression and data integrity tests for strictly separated Dec 4 (99-video) cohort,
Oct 7 (98-video) baseline manifest, LAK benchmark evaluation cohort (888 pairs,
54 topics, 841 unique videos), adaptive alpha numerical match, and Phase 18 labelling.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

from src.hybrid_ranking import compute_adaptive_alpha, compute_hybrid_score

BASE_DIR = Path(__file__).resolve().parent.parent


def test_dec04_authoritative_cohort_count_and_domains():
    hybrid_path = (
        BASE_DIR / "results" / "dec04_authoritative" / "phase_09" / "revision_phase9f" / "phase9f_hybrid_full.csv"
    )
    assert hybrid_path.exists(), f"Missing {hybrid_path}"

    df = pd.read_csv(hybrid_path)
    assert len(df) == 99, f"Expected 99 Dec 4 internal cohort videos, found {len(df)}"
    assert df["video_id"].nunique() == 99, "Duplicate video IDs in Dec 4 cohort"

    counts = df["domain"].value_counts().to_dict()
    assert counts.get("Biology") == 20
    assert counts.get("Mathematics") == 20
    assert counts.get("Programming") == 20
    assert counts.get("Data Science") == 20
    assert counts.get("Physics") == 19


def test_separated_cohort_manifests():
    dec04_manifest_path = BASE_DIR / "data" / "cohorts" / "dec04_99" / "phase9_cohort_manifest_dec04.json"
    oct07_manifest_path = (
        BASE_DIR / "data" / "cohorts" / "oct07_98_manuscript_baseline" / "phase9_cohort_manifest_oct07.json"
    )
    assert dec04_manifest_path.exists()
    assert oct07_manifest_path.exists()

    dec04 = json.loads(dec04_manifest_path.read_text(encoding="utf-8"))
    oct07 = json.loads(oct07_manifest_path.read_text(encoding="utf-8"))
    assert dec04["cohort_size"] == 99
    assert oct07["cohort_size"] == 98
    assert dec04["domain_counts"]["Data Science"] == 20
    assert oct07["domain_counts"]["Data Science"] == 19


def test_adaptive_alpha_matches_dec04_outputs():
    for path, rc_col, fes_col in [
        (
            BASE_DIR / "results" / "dec04_authoritative" / "phase_09" / "revision_phase9f" / "phase9f_hybrid_full.csv",
            "relevant_comment_count",
            "final_engagement_score",
        ),
        (
            BASE_DIR / "results" / "dec04_authoritative" / "phase_13" / "phase13_lak_hybrid_components.csv",
            "rc_full",
            "fes_full",
        ),
    ]:
        df = pd.read_csv(path)
        alpha_pred = compute_adaptive_alpha(df[rc_col].astype(float), k=5.0)
        hybrid_pred = compute_hybrid_score(df[fes_col], df["intrinsic_quality_score"], alpha_pred)
        assert float(np.max(np.abs(df["alpha"] - alpha_pred))) < 1e-12
        assert float(np.max(np.abs(df["hybrid_score"] - hybrid_pred))) < 1e-12


def test_lak_benchmark_accessible_cohort():
    lak_acc_path = (
        BASE_DIR / "data" / "benchmark" / "lak2026_accessible_eval" / "lak2026_benchmark_eval_accessible.csv"
    )
    assert lak_acc_path.exists(), f"Missing {lak_acc_path}"

    df = pd.read_csv(lak_acc_path)
    assert len(df) == 888, f"Expected 888 accessible pairs, found {len(df)}"
    assert df["topic_id"].nunique() == 54, f"Expected 54 topics, found {df['topic_id'].nunique()}"
    assert df["video_id"].nunique() == 841, f"Expected 841 unique videos, found {df['video_id'].nunique()}"


def test_lak_unavailable_videos_count():
    unavail_path = (
        BASE_DIR / "data" / "benchmark" / "lak2026_accessible_eval" / "lak_unavailable_video_ids.csv"
    )
    assert unavail_path.exists(), f"Missing {unavail_path}"

    df = pd.read_csv(unavail_path)
    assert len(df) == 25, f"Expected 25 unavailable video IDs, found {len(df)}"


def test_phase18_hybrid_vs_lambdamart_statistics():
    csv_path = BASE_DIR / "results" / "dec04_authoritative" / "phase_18" / "phase18_hybrid_vs_lambdamart_statistics.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 8
    assert int(df["significant_holm_0.05"].sum()) == 0
