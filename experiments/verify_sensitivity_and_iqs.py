"""
Verify Phase 9D (FES), Phase 9E (IQS), and Phase 14 (Sensitivity) mathematical consistency.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PipelineConfig
from src.fes import compute_fes
from src.iqs import compute_iqs


def main() -> None:
    cfg = PipelineConfig()
    res_dir = cfg.RESULTS_DIR

    # Phase 9D FES
    fes_df = pd.read_csv(res_dir / "phase_09" / "revision_phase9d" / "phase9d_fes_full.csv")
    fes_calc = compute_fes(
        fes_df["emotional_engagement"],
        fes_df["emotional_variance"],
        fes_df["likes_norm"],
        fes_df["comment_count_norm"],
    )
    fes_err = float(np.max(np.abs(fes_df["final_engagement_score"] - fes_calc)))
    assert fes_err < 1e-12
    print(f"[PASS] Phase 9D FES (n={len(fes_df)}): max_err={fes_err:.3e}")

    # Phase 9E IQS
    iqs_df = pd.read_csv(res_dir / "phase_09" / "revision_phase9e" / "phase9e_iqs_full.csv")
    iqs_calc = compute_iqs(
        iqs_df["semantic_alignment"],
        iqs_df["depth_score"],
        iqs_df["lexical_diversity"],
        iqs_df["teaching_score"] / 10.0,
    )
    iqs_err = float(np.max(np.abs(iqs_df["intrinsic_quality_score"] - iqs_calc)))
    assert iqs_err < 1e-12
    print(f"[PASS] Phase 9E IQS (n={len(iqs_df)}): max_err={iqs_err:.3e}")

    # Phase 14A/B/C sensitivity summaries present and non-empty
    for rel, min_rows in [
        ("phase_14/phase14a_iqs_sensitivity_summary.csv", 16),
        ("phase_14/phase14b_fes_sensitivity_summary.csv", 16),
        ("phase_14/phase14c_fusion_sensitivity_summary.csv", 6),
    ]:
        df = pd.read_csv(res_dir / rel)
        assert len(df) >= min_rows, f"{rel}: expected >= {min_rows} rows, got {len(df)}"
        print(f"[PASS] {rel}: {len(df)} rows")


if __name__ == "__main__":
    main()
