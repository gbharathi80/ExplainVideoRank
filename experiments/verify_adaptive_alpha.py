"""
Verify adaptive fusion coefficient alpha_i = ES_i / (ES_i + k) and Hybrid scores
against Dec 4 authoritative Phase 9F (n=99) and Phase 13 LAK (n=888) outputs.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PipelineConfig
from src.hybrid_ranking import compute_adaptive_alpha, compute_hybrid_score


def verify_dataset(name: str, csv_path: Path, rc_col: str, fes_col: str, expected_rows: int) -> None:
    df = pd.read_csv(csv_path)
    assert len(df) == expected_rows, f"{name}: expected {expected_rows} rows, got {len(df)}"
    alpha_pred = compute_adaptive_alpha(df[rc_col].astype(float), k=5.0)
    hybrid_pred = compute_hybrid_score(df[fes_col], df["intrinsic_quality_score"], alpha_pred)

    alpha_err = float(np.max(np.abs(df["alpha"] - alpha_pred)))
    hybrid_err = float(np.max(np.abs(df["hybrid_score"] - hybrid_pred)))
    assert alpha_err < 1e-12, f"{name}: alpha mismatch max={alpha_err}"
    assert hybrid_err < 1e-12, f"{name}: hybrid mismatch max={hybrid_err}"
    print(f"[PASS] {name} (n={len(df)}): max_alpha_err={alpha_err:.3e}, max_hybrid_err={hybrid_err:.3e}")


def main() -> None:
    cfg = PipelineConfig()
    verify_dataset(
        "Dec04_Phase9F_Internal",
        cfg.RESULTS_DIR / "phase_09" / "revision_phase9f" / "phase9f_hybrid_full.csv",
        rc_col="relevant_comment_count",
        fes_col="final_engagement_score",
        expected_rows=cfg.INTERNAL_FROZEN_COHORT_SIZE,
    )
    verify_dataset(
        "Dec04_Phase13_LAK",
        cfg.RESULTS_DIR / "phase_13" / "phase13_lak_hybrid_components.csv",
        rc_col="rc_full",
        fes_col="fes_full",
        expected_rows=cfg.LAK_BENCHMARK_ACCESSIBLE_PAIRS,
    )


if __name__ == "__main__":
    main()
