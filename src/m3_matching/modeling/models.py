"""Danh mục mô hình của lưới M3: tên, cách tạo, dạng tensor đầu vào (thô hay đã điền)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.m3_matching.modeling.features import PRIMARY_TITLE_FEATURE
from src.m3_matching.modeling.matching_model import (
    FeatureRankBaseline,
    MatchingModel,
    PointwiseClassifierModel,
)
from src.m3_matching.modeling.rankers import (
    ConditionalLogitModel,
    ForestModel,
    LGBMRankerModel,
    PairwiseLogisticModel,
    RankFusionModel,
)

NAIVE_NAME = "baseline"


@dataclass(frozen=True)
class ModelSpec:
    """Một mô hình trong lưới; ``factory`` tạo bản mới chưa fit."""

    name: str
    factory: Callable[[], MatchingModel]
    filled: bool  # True: tensor đã fill_missing_features; False: giữ NaN thô
    trainable: bool = True


#: Số cây mặc định của LightGBM.
DEFAULT_TREES = 200


def gbm_params(seed: int = 0, n_estimators: int = DEFAULT_TREES) -> dict[str, Any]:
    """Tham số LightGBM regularize chặt (nhiều cặp nhưng ít entry manual): 7 lá, ``min_child_samples=50``,
    lấy mẫu 80% dòng/cột mỗi cây."""
    return dict(n_estimators=n_estimators, learning_rate=0.05, num_leaves=7, min_child_samples=50,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                random_state=seed, n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True)


def make_specs(seed: int = 0, n_estimators: int = DEFAULT_TREES, which: Sequence[str] | None = None
               ) -> dict[str, ModelSpec]:
    """Naive baseline và 7 mô hình ML; ``which`` lọc mô hình ML (baseline luôn có)."""
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    gbm = gbm_params(seed, n_estimators)

    def logreg() -> MatchingModel:
        return PointwiseClassifierModel(LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000), impute=True)

    def lgbm_rank() -> MatchingModel:
        return LGBMRankerModel(**gbm)

    def random_forest() -> MatchingModel:
        return ForestModel(RandomForestClassifier(
            n_estimators=100, min_samples_leaf=50, max_features="sqrt", class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1))

    all_specs = [
        # Ứng viên thiếu tiêu đề xếp sau cùng.
        ModelSpec(NAIVE_NAME, lambda: FeatureRankBaseline(PRIMARY_TITLE_FEATURE), filled=False, trainable=False),
        ModelSpec("logreg", logreg, filled=True),
        ModelSpec("lgbm", lambda: PointwiseClassifierModel(LGBMClassifier(class_weight="balanced", **gbm),
                                                           impute=False), filled=False),
        ModelSpec("lgbm_rank", lgbm_rank, filled=False),
        ModelSpec("rf", random_forest, filled=True),
        ModelSpec("pairwise_lr", lambda: PairwiseLogisticModel(seed=seed), filled=True),
        ModelSpec("cond_logit", ConditionalLogitModel, filled=True),
        ModelSpec("fusion", lambda: RankFusionModel([(logreg(), True), (lgbm_rank(), False)]), filled=False),
    ]
    specs = {s.name: s for s in all_specs}
    if which is not None:
        unknown = set(which) - set(specs)
        if unknown:
            raise ValueError(f"mô hình không có: {sorted(unknown)}; có {sorted(specs)}")
        specs = {k: v for k, v in specs.items() if k in which or k == NAIVE_NAME}
    return specs
