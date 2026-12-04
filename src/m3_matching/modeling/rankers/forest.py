"""Random Forest theo từng cặp (bagging): ít overfit hơn boosting khi nhãn manual ít."""
from __future__ import annotations

from typing import Any

from sklearn.base import clone

from src.m3_matching.modeling.matching_model import PointwiseClassifierModel


class ForestModel(PointwiseClassifierModel):
    """Mỗi cây lấy tối đa ``max_rows`` cặp để fit nhanh trên khối auto lớn; NaN được điền median."""

    def __init__(self, estimator: Any, *, max_rows: int = 200_000) -> None:
        super().__init__(estimator, impute=True)
        self.max_rows = max_rows

    def _fit(self, X, y, groups, sample_weight) -> None:
        base = self.estimator
        self.estimator = clone(base).set_params(max_samples=min(1.0, self.max_rows / max(len(X), 1)))
        try:
            super()._fit(X, y, groups, sample_weight)
        finally:
            self.estimator = base
