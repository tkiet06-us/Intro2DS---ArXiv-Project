"""Đường dẫn mặc định (tính từ thư mục gốc repo) dùng chung trong M3."""
from pathlib import Path

#: Thư mục chứa các thư mục bài ``<yymm-id>/`` (refs.bib, references.json, metadata.json, hierarchy.json).
DEFAULT_PAPERS_DIR = Path("data/processed/m3_matching")
#: File predictions mặc định của ``train.py``.
DEFAULT_PREDICTIONS_PATH = Path("data/predictions/predictions.parquet")
#: Nơi ghi file nhãn ``<yymm-id>.json`` của auto_label và manual_label.
DEFAULT_LABEL_OUT_DIR = Path("data/labels/m3_label_result")
