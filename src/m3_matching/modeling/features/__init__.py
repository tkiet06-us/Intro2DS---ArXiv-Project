"""11 đặc trưng cho mỗi cặp (mục BibTeX, reference ứng viên) của một bài.

``build_feature_matrix`` trả tensor (m, n, 11), thiếu dữ liệu để NaN;
``fill_missing_features`` điền theo ý nghĩa từng đặc trưng.
"""

from pathlib import Path

from src.m3_matching.modeling.features.citation import (
    CITE_RE,
    CiteSource,
    EntryContext,
    build_entry_contexts,
    capitalized_names,
)
from src.m3_matching.modeling.features.context import columns_to_mask
from src.m3_matching.modeling.features.matrix import build_feature_matrix, fill_missing_features
from src.m3_matching.modeling.features.pairs import (
    _arxiv_id_in_fields,
    _ctx_author_in_text,
    _pair_vector,
    _Prepared,
    _prepare_candidate,
    _prepare_entry,
    _temporal_feasible,
    _year_diff,
    build_features,
)
from src.m3_matching.modeling.features.schema import (
    FEATURE_NAMES,
    MISSING_FILL_VALUES,
    NAN,
    PRIMARY_TITLE_FEATURE,
    TEMPORAL_GRACE_DAYS,
    YEAR_DIFF_CAP,
)
from src.m3_matching.modeling.features.similarity import (
    char_ngrams,
    jaccard,
    tfidf_cosine_matrix,
    title_levenshtein,
)
from src.m3_matching.modeling.features.text import (
    ARXIV_ID_PATTERN,
    STOPWORDS,
    VERSION_SUFFIX_PATTERN,
    _is_plausible_new_id,
    _normalize_arxiv_id,
    ascii_fold,
    author_key,
    author_keys,
    extract_arxiv_ids,
    parse_date_bounds,
    parse_year,
    preprocess,
)

#: Mọi file mã nguồn của package (dùng làm dấu vân tay để vô hiệu cache tensor khi code đổi).
SOURCE_FILES: tuple[Path, ...] = tuple(sorted(Path(__file__).parent.glob("*.py")))

__all__ = [
    "ARXIV_ID_PATTERN", "CITE_RE", "CiteSource", "EntryContext", "FEATURE_NAMES", "MISSING_FILL_VALUES",
    "NAN", "PRIMARY_TITLE_FEATURE", "SOURCE_FILES", "STOPWORDS", "TEMPORAL_GRACE_DAYS",
    "VERSION_SUFFIX_PATTERN", "YEAR_DIFF_CAP", "_Prepared", "_arxiv_id_in_fields", "_ctx_author_in_text",
    "_is_plausible_new_id", "_normalize_arxiv_id", "_pair_vector", "_prepare_candidate", "_prepare_entry",
    "_temporal_feasible", "_year_diff", "ascii_fold", "author_key", "author_keys", "build_entry_contexts",
    "build_feature_matrix", "build_features", "capitalized_names", "char_ngrams", "columns_to_mask",
    "extract_arxiv_ids", "fill_missing_features", "jaccard", "parse_date_bounds", "parse_year",
    "preprocess", "tfidf_cosine_matrix", "title_levenshtein",
]
