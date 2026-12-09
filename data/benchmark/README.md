# External LAK 2026 Benchmark Data & Excluded Database Notice

This directory contains the accessible evaluation tables, metadata, YouTube comment-level metadata (identifiers, like counts and timestamps; comment text removed), teaching score extracts, and unavailable video ID list derived from the LAK 2026 benchmark.

## Excluded Large Binary Database
- **File:** `lak2026_benchmark/db.sqlite3`
- **Size:** `373,796,864` bytes (~356.5 MB — exceeds GitHub's 100 MB per-file hard limit)
- **SHA-256:** `bea9260e2a6df4c038bba6aa255c88ffcb0e44cbd50e51eea57adce589f4529c`
- **Status:** Intentionally excluded via `.gitignore` along with the third-party `lak2026_repo` clone.

All downstream accessible benchmark CSVs required to reproduce evaluation metrics, statistical significance tests, sensitivity analyses, and paired AUC comparisons (`lak2026_benchmark_eval_all914.csv`, `lak2026_benchmark_eval_accessible.csv`, `lak_teaching_scores.csv`, `lak_unavailable_video_ids.csv`, `lak_youtube_comments.csv` (without comment text), `lak_youtube_metadata.csv`) are tracked directly under `data/benchmark/lak2026_accessible_eval/`.

## YouTube comment text
In accordance with the YouTube API Services Terms of Service, the text of YouTube comments is not redistributed. All comment files in this repository keep the video and comment identifiers and the derived numerical fields only; the text can be re-collected from the YouTube Data API using these identifiers.
