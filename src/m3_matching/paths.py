"""Đường dẫn mặc định (tính từ thư mục gốc repo) dùng chung trong M3, theo quy ước dữ liệu của nhóm."""
from pathlib import Path

#: Đầu ra M1, mỗi bài một thư mục ``<yymm-id>/``: M3 đọc ``metadata.json`` và ``references.json``.
DEFAULT_RAW_DIR = Path("data/raw/papers_all")
#: Đầu ra M2, mỗi bài một thư mục ``<yymm-id>/``: M3 đọc ``refs.bib`` và ``hierarchy.json``.
DEFAULT_PROCESSED_DIR = Path("data/processed/papers_all")
#: File nhãn ``<yymm-id>.json`` (auto_label, manual_label ghi vào; pipeline đọc ra).
DEFAULT_LABELS_DIR = Path("data/labels/m3_label_result")
#: Bảng predictions đầu ra của M3.
DEFAULT_PREDICTIONS_PATH = Path("data/labels/predictions.parquet")
