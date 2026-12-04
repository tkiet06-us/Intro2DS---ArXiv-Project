"""Mô hình xếp hạng của M3: mỗi query là một entry BibTeX, ứng viên là các reference của cùng bài.

``RankingBatch`` (dữ liệu), ``rank_groups`` (top-k), ``MatchingModel`` (hợp đồng) và hai mô hình tham chiếu.
"""

from src.m3_matching.modeling.matching_model.base import MatchingModel, NotFittedError
from src.m3_matching.modeling.matching_model.batch import (
    PAD,
    DenseView,
    RankingBatch,
    _as_mask,
    _as_tensor,
    _id_tie_ranks,
    _object_array,
    indices_to_ids,
)
from src.m3_matching.modeling.matching_model.ranking import _DenseLayout, rank_groups
from src.m3_matching.modeling.matching_model.reference import (
    FeatureRankBaseline,
    PointwiseClassifierModel,
    _NanMedianImputer,
)

__all__ = [
    "PAD",
    "NotFittedError",
    "RankingBatch",
    "DenseView",
    "rank_groups",
    "indices_to_ids",
    "MatchingModel",
    "FeatureRankBaseline",
    "PointwiseClassifierModel",
    "_as_mask",
    "_as_tensor",
    "_id_tie_ranks",
    "_object_array",
    "_DenseLayout",
    "_NanMedianImputer",
]
