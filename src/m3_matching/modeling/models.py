"""Danh mục mô hình xếp hạng của M3: Naive baseline, Logistic Regression, LightGBM, LambdaRank."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.m3_matching.modeling.matching_model import (
    FeatureRankBaseline,
    MatchingModel,
    PointwiseClassifierModel,
)

NAIVE_NAME = "baseline"


class LGBMRankerModel(MatchingModel):
    """LightGBM LambdaRank: ``group`` = một entry, các cặp của entry là các ứng viên.

    Chấp nhận NaN.
    """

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


@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: Callable[[], MatchingModel]
    filled: bool  # True: tensor đã fill_missing_features; False: giữ NaN thô
    trainable: bool = True


#: Số cây mặc định của LightGBM (trước đây 300).
DEFAULT_TREES = 200


def gbm_params(seed: int = 0, n_estimators: int = DEFAULT_TREES) -> dict[str, Any]:
    """Tham số LightGBM có regularization chặt hơn (review PR #17).

    Mỗi dòng là một *cặp* (entry, ứng viên), Train có hàng trăm nghìn cặp nhưng chỉ ~650 entry
    manual, nên cây nhỏ và lá lớn giảm khả năng học thuộc nhiễu: ``num_leaves`` 15 -> 7,
    ``min_child_samples`` 10 -> 50, lấy mẫu dòng/cột 80% mỗi cây, 200 cây thay vì 300.
    """
    return dict(n_estimators=n_estimators, learning_rate=0.05, num_leaves=7, min_child_samples=50,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                random_state=seed, n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True)


def make_specs(seed: int = 0, n_estimators: int = DEFAULT_TREES, which: Sequence[str] | None = None
               ) -> dict[str, ModelSpec]:
    """Naive baseline, Logistic Regression, LightGBM pointwise, LightGBM LambdaRank."""
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression

    gbm = gbm_params(seed, n_estimators)
    specs = {
        NAIVE_NAME: ModelSpec(NAIVE_NAME, lambda: FeatureRankBaseline("title_lev_sim"),
                              filled=False, trainable=False),  # ứng viên thiếu tiêu đề xếp sau cùng
        "logreg": ModelSpec(
            "logreg",
            lambda: PointwiseClassifierModel(
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000), impute=True),
            filled=True),
        "lgbm": ModelSpec(
            "lgbm",
            lambda: PointwiseClassifierModel(
                LGBMClassifier(class_weight="balanced", **gbm), impute=False),
            filled=False),
        "lgbm_rank": ModelSpec("lgbm_rank", lambda: LGBMRankerModel(**gbm), filled=False),
    }
    if which is not None:
        unknown = set(which) - set(specs)
        if unknown:
            raise ValueError(f"mô hình không có: {sorted(unknown)}; có {sorted(specs)}")
        specs = {k: v for k, v in specs.items() if k in which or k == NAIVE_NAME}
    return specs
