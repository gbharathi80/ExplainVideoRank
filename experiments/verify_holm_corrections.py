"""
Verify multiple-testing Holm-Bonferroni results for Phases 16, 18,
19, and 20 against stored authoritative statistics tables.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PipelineConfig
from src.significance import holm_bonferroni_correction


def main() -> None:
    res_dir = PipelineConfig().RESULTS_DIR

    # Phase 16: 32 baseline comparisons -> 0 significant after Holm
    p16 = pd.read_csv(res_dir / "phase_16" / "phase16_holm_32_baseline_comparisons.csv")
    assert len(p16) == 32
    reject16, adj16 = holm_bonferroni_correction(p16["p_value"].to_numpy(dtype=float))
    assert float(np.max(np.abs(adj16 - p16["holm_adjusted_p_32"].to_numpy(dtype=float)))) < 1e-12
    assert int(reject16.sum()) == 0
    print(f"[PASS] Phase 16: {int(reject16.sum())}/32 significant after Holm (max_adj_diff verified)")

    # Phase 18: 8 Hybrid vs LambdaMART comparisons -> 0 significant after Holm
    p18 = pd.read_csv(res_dir / "phase_18" / "phase18_hybrid_vs_lambdamart_statistics.csv")
    assert len(p18) == 8
    reject18, adj18 = holm_bonferroni_correction(p18["p_value"].to_numpy(dtype=float))
    assert float(np.max(np.abs(adj18 - p18["holm_p_value"].to_numpy(dtype=float)))) < 1e-12
    assert int(reject18.sum()) == 0
    print(f"[PASS] Phase 18: {int(reject18.sum())}/8 significant after Holm")

    # Phase 19: 24 Hybrid vs component comparisons -> 0 significant after Holm
    p19 = pd.read_csv(res_dir / "phase_19" / "phase19_hybrid_vs_components_statistics.csv")
    assert len(p19) == 24
    reject19, adj19 = holm_bonferroni_correction(p19["Raw_p"].to_numpy(dtype=float))
    assert float(np.max(np.abs(adj19 - p19["Holm_p"].to_numpy(dtype=float)))) < 1e-12
    assert int(reject19.sum()) == 0
    print(f"[PASS] Phase 19: {int(reject19.sum())}/24 significant after Holm")

    # Phase 20: Paired AUC comparisons
    p20 = pd.read_csv(res_dir / "phase_20" / "phase20_paired_auc_statistics.csv")
    reject20, adj20 = holm_bonferroni_correction(p20["wilcoxon_p"].to_numpy(dtype=float))
    assert float(np.max(np.abs(adj20 - p20["holm_adjusted_p"].to_numpy(dtype=float)))) < 1e-12
    sig_comps = set(p20.loc[reject20, "comparison"])
    assert "Hybrid vs fes_full" in sig_comps
    assert "Hybrid vs semantic_alignment" not in sig_comps
    assert "Hybrid vs intrinsic_quality_score" not in sig_comps
    print(f"[PASS] Phase 20 paired AUC: {int(reject20.sum())}/{len(p20)} significant after Holm ({sorted(sig_comps)})")


if __name__ == "__main__":
    main()
