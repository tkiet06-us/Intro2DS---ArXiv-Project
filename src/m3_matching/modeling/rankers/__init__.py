"""Mô hình xếp hạng học từ đầu trên 11 đặc trưng (không dùng tri thức ngoài).

Mỗi lớp là một :class:`MatchingModel`; ``models.make_specs`` đăng ký chúng vào lưới huấn luyện.
"""
from src.m3_matching.modeling.rankers.boosting import LGBMRankerModel
from src.m3_matching.modeling.rankers.forest import ForestModel
from src.m3_matching.modeling.rankers.fusion import RankFusionModel
from src.m3_matching.modeling.rankers.linear import (
    ConditionalLogitModel,
    PairwiseLogisticModel,
)

__all__ = [
    "ConditionalLogitModel",
    "ForestModel",
    "LGBMRankerModel",
    "PairwiseLogisticModel",
    "RankFusionModel",
]
