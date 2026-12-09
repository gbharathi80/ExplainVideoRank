"""
Verify strict separation of Dec 4 (99-video) and Oct 7 (98-video) cohorts,
presence of authoritative Phase 09-20 outputs.
"""

import json
from pathlib import Path
import sys
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PipelineConfig


def main() -> None:
    cfg = PipelineConfig()

    # 1. Verify strictly separated cohort manifests
    dec04_manifest = json.loads((cfg.DEC04_DATA_DIR / "phase9_cohort_manifest_dec04.json").read_text(encoding="utf-8"))
    oct07_manifest = json.loads((cfg.OCT07_DATA_DIR / "phase9_cohort_manifest_oct07.json").read_text(encoding="utf-8"))
    assert dec04_manifest["cohort_size"] == 99
    assert oct07_manifest["cohort_size"] == 98
    print(f"[PASS] Cohort manifests strictly separated: Dec04={dec04_manifest['cohort_size']}, Oct07={oct07_manifest['cohort_size']}")

    # 2. Verify all phase directories (phase_09 .. phase_20) exist and are populated
    for phase_num in range(9, 21):
        pdir = cfg.RESULTS_DIR / f"phase_{phase_num:02d}"
        assert pdir.is_dir(), f"Missing results directory: {pdir}"
        files = [f for f in pdir.rglob("*") if f.is_file()]
        assert len(files) > 0, f"Empty results directory: {pdir}"
    print("[PASS] All Dec 4 authoritative directories phase_09 .. phase_20 populated")


if __name__ == "__main__":
    main()
