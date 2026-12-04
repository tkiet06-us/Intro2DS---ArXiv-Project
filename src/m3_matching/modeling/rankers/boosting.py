"""LightGBM LambdaRank: mỗi entry là một ``group``, tối ưu thứ hạng trong nhóm; chấp nhận NaN."""
from __future__ import annotations

from typing import Any

from src.m3_matching.modeling.matching_model import MatchingModel


class LGBMRankerModel(MatchingModel):
    def __init__(self, **params: Any) -> None:
        self.params = params

    def _fit(self, X, y, groups, sample_weight) -> None:
        from lightgbm import LGBMRanker

        self.ranker_ = LGBMRanker(objective="lambdarank", **self.params)
        self.ranker_.fit(X, (y > 0.5).astype(int), group=groups, sample_weight=sample_weight)

    def _score(self, X):
        return self.ranker_.predict(X)

    def feature_importance(self) -> dict[str, float] | None:
        r = getattr(self, "ranker_", None)
        if r is None or self.feature_names is None:
            return None
        return {n: float(v) for n, v in zip(self.feature_names, r.feature_importances_)}
