"""11 đặc trưng cho mỗi cặp (entry, ứng viên) của một bài, tính trên dữ liệu đã qua ``preprocessing``.

``feature_tensor`` trả tensor (m, n, 11), thiếu dữ liệu để NaN; ``fill_missing_features`` điền theo
ý nghĩa từng đặc trưng.
"""

from pathlib import Path

from src.m3_matching.features.context import columns_to_mask
from src.m3_matching.features.matrix import build_feature_matrix, feature_tensor, fill_missing_features
from src.m3_matching.features.pairs import (
    _arxiv_id_in_fields,
    _ctx_author_in_text,
    _pair_vector,
    _temporal_feasible,
    _year_diff,
    build_features,
)
from src.m3_matching.features.schema import (
    FEATURE_NAMES,
    MISSING_FILL_VALUES,
    NAN,
    PRIMARY_TITLE_FEATURE,
    TEMPORAL_GRACE_DAYS,
    YEAR_DIFF_CAP,
)
from src.m3_matching.features.similarity import jaccard, tfidf_cosine_matrix, title_levenshtein

#: Mã nguồn của package, góp vào dấu vân tay cache tensor.
SOURCE_FILES: tuple[Path, ...] = tuple(sorted(Path(__file__).parent.glob("*.py")))

__all__ = [
    "FEATURE_NAMES", "MISSING_FILL_VALUES", "NAN", "PRIMARY_TITLE_FEATURE", "SOURCE_FILES",
    "TEMPORAL_GRACE_DAYS", "YEAR_DIFF_CAP", "_arxiv_id_in_fields", "_ctx_author_in_text", "_pair_vector",
    "_temporal_feasible", "_year_diff", "build_feature_matrix", "build_features", "columns_to_mask",
    "feature_tensor", "fill_missing_features", "jaccard", "tfidf_cosine_matrix", "title_levenshtein",
]
