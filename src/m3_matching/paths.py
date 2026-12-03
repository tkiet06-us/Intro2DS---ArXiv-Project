"""Đường dẫn mặc định (tính từ thư mục gốc repo) dùng chung trong M3."""
from pathlib import Path

#: Thư mục gốc dữ liệu thô M1 (mỗi bài ``<yymm-id>/`` có ``metadata.json``, ``references.json``).
DEFAULT_RAW_DIR = Path("data/raw/papers_all")
#: Thư mục gốc đầu ra M2 (mỗi bài ``<yymm-id>/`` có ``hierarchy.json``, ``refs.bib``).
DEFAULT_PROCESSED_DIR = Path("data/processed/papers_all")
#: File predictions mặc định của P4-01 (9 cột).
DEFAULT_PREDICTIONS_PATH = Path("data/labels/predictions.parquet")
#: Tên cũ trỏ tới thư mục bài thô (giữ tương thích cho corpus/auto_label/manual_label).
DEFAULT_PAPERS_DIR = DEFAULT_RAW_DIR
#: Nơi ghi file nhãn ``<yymm-id>.json`` của auto_label và manual_label.
DEFAULT_LABEL_OUT_DIR = Path("data/labels/m3_label_result")
