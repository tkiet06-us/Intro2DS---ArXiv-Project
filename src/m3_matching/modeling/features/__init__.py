"""17 đặc trưng cho mỗi cặp (mục BibTeX, reference ứng viên) của một bài.

``build_feature_matrix`` trả tensor (m, n, 17), thiếu dữ liệu để NaN;
``fill_missing_features`` điền theo ý nghĩa từng đặc trưng.
"""

from pathlib import Path

from src.m3_matching.modeling.features.context import (
    _COMPOSITE_COLUMNS,
    _dense_percentile_rank,
    _fill_context_features,
    _margin_by_row,
    columns_to_mask,
    composite_score_matrix,
)
from src.m3_matching.modeling.features.matrix import build_feature_matrix, fill_missing_features
from src.m3_matching.modeling.features.pairs import (
    _arxiv_id_in_fields,
    _pair_vector,
    _Prepared,
    _prepare_candidate,
    _prepare_entry,
    _year_features,
    build_features,
)
from src.m3_matching.modeling.features.schema import (
    COMPOSITE_WEIGHTS,
    FEATURE_NAMES,
    MISSING_FILL_VALUES,
    NAN,
    RANK_DECIMALS,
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
    parse_year,
    preprocess,
)

#: Mọi file mã nguồn của package (dùng làm dấu vân tay để vô hiệu cache tensor khi code đổi).
SOURCE_FILES: tuple[Path, ...] = tuple(sorted(Path(__file__).parent.glob("*.py")))

__all__ = [
    "ARXIV_ID_PATTERN", "COMPOSITE_WEIGHTS", "FEATURE_NAMES", "MISSING_FILL_VALUES", "NAN",
    "RANK_DECIMALS", "SOURCE_FILES", "STOPWORDS", "VERSION_SUFFIX_PATTERN", "YEAR_DIFF_CAP",
    "_COMPOSITE_COLUMNS", "_Prepared", "_arxiv_id_in_fields", "_dense_percentile_rank",
    "_fill_context_features", "_is_plausible_new_id", "_margin_by_row", "_normalize_arxiv_id",
    "_pair_vector", "_prepare_candidate", "_prepare_entry", "_year_features", "ascii_fold",
    "author_key", "author_keys", "build_feature_matrix", "build_features", "char_ngrams",
    "columns_to_mask", "composite_score_matrix", "extract_arxiv_ids", "fill_missing_features",
    "jaccard", "parse_year", "preprocess", "tfidf_cosine_matrix", "title_levenshtein",
]
