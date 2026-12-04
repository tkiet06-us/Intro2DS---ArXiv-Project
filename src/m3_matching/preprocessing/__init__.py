"""Tiền xử lý văn bản cho M3: làm sạch entry và ứng viên của từng bài trước bước tính đặc trưng.

``text`` chứa các hàm chuẩn hóa chuỗi, ``citation`` dựng câu trích dẫn từ cây M2, ``prepare`` gom chúng
thành :class:`PreparedRecord` cho từng đối tượng, ``summary`` thống kê kết quả.
"""

from pathlib import Path

from src.m3_matching.preprocessing.citation import (
    CITE_RE,
    CiteSource,
    EntryContext,
    build_cite_sources,
    build_entry_contexts,
    capitalized_names,
)
from src.m3_matching.preprocessing.prepare import (
    PreparedPaper,
    PreparedRecord,
    prepare_candidate,
    prepare_entry,
    prepare_paper,
    prepare_papers,
    prepare_records,
)
from src.m3_matching.preprocessing.summary import preprocess_stats
from src.m3_matching.preprocessing.text import (
    ARXIV_ID_PATTERN,
    STOPWORDS,
    VERSION_SUFFIX_PATTERN,
    _is_plausible_new_id,
    _normalize_arxiv_id,
    ascii_fold,
    author_key,
    author_keys,
    char_ngrams,
    extract_arxiv_ids,
    parse_date_bounds,
    parse_year,
    preprocess,
)

#: Mã nguồn của package, góp vào dấu vân tay cache tensor.
SOURCE_FILES: tuple[Path, ...] = tuple(sorted(Path(__file__).parent.glob("*.py")))

__all__ = [
    "ARXIV_ID_PATTERN",
    "CITE_RE",
    "SOURCE_FILES",
    "STOPWORDS",
    "VERSION_SUFFIX_PATTERN",
    "CiteSource",
    "EntryContext",
    "PreparedPaper",
    "PreparedRecord",
    "_is_plausible_new_id",
    "_normalize_arxiv_id",
    "ascii_fold",
    "author_key",
    "author_keys",
    "build_cite_sources",
    "build_entry_contexts",
    "capitalized_names",
    "char_ngrams",
    "extract_arxiv_ids",
    "parse_date_bounds",
    "parse_year",
    "prepare_candidate",
    "prepare_entry",
    "prepare_paper",
    "prepare_papers",
    "prepare_records",
    "preprocess",
    "preprocess_stats",
]
