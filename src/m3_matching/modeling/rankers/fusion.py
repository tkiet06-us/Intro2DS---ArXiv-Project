"""Reciprocal rank fusion: điểm = Σ 1 / (``k`` + hạng trong entry) qua các mô hình thành phần."""
from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from src.m3_matching.modeling.features import fill_missing_features
from src.m3_matching.modeling.matching_model import MatchingModel, RankingBatch
from src.m3_matching.modeling.rankers.groups import group_spans


class RankFusionModel(MatchingModel):
    """``components``: ``[(mô hình mẫu chưa fit, filled), ...]``; mỗi thành phần fit trên cùng batch.

    ``filled=True``: thành phần nhận tensor đã ``fill_missing_features`` như khi chạy riêng.
    """

    def __init__(self, components: Sequence[tuple[MatchingModel, bool]], *, k: float = 60.0) -> None:
        self.components = list(components)
        self.k = k

    def _view(self, X, groups, filled: bool, y=None, sample_weight=None) -> RankingBatch:
        return RankingBatch(X=fill_missing_features(X) if filled else X, groups=groups, y=y,
                            sample_weight=sample_weight, feature_names=self.feature_names)

    def _fit(self, X, y, groups, sample_weight) -> None:
        self.models_ = []
        for template, filled in self.components:
            model = copy.deepcopy(template)
            model.fit(self._view(X, groups, filled, y, sample_weight))
            self.models_.append((model, filled))

    def score(self, batch: RankingBatch) -> NDArray[np.float64]:
        """Cần biết ranh giới entry nên chấm trên cả batch thay vì ``_score``."""
        self._check_fitted()
        self._check_features(batch)
        groups = batch.groups[batch.groups > 0]
        total = np.zeros(batch.n_pairs)
        for model, filled in self.models_:
            s = model.score(self._view(batch.X, groups, filled))
            s = np.where(np.isnan(s), -np.inf, s)
            for a, b in group_spans(groups):
                rank = np.empty(b - a)
                rank[np.argsort(-s[a:b], kind="stable")] = np.arange(1, b - a + 1)
                total[a:b] += 1.0 / (self.k + rank)
        return total

    def _score(self, X):
        raise NotImplementedError("RankFusionModel chấm điểm qua score(batch)")
