"""Hai mô hình tham chiếu: Naive baseline theo một cột feature, và bọc estimator scikit-learn."""

from __future__ import annotations

import copy
import warnings
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.base import clone

from src.m3_matching.modeling.matching_model.base import MatchingModel


class FeatureRankBaseline(MatchingModel):
    """Naive baseline: xếp ứng viên theo một cột feature, không huấn luyện.

    Mặc định ``title_lev_sim`` (= ``features.PRIMARY_TITLE_FEATURE``; giữ hai nơi đồng bộ).

    Cặp có feature NaN xếp sau cùng; hòa điểm theo ``ref_arxiv_id`` tăng dần.
    """

    requires_fit = False

    def __init__(
        self,
        column: int | str = "title_lev_sim",
        *,
        higher_is_better: bool = True,
        feature_names: Sequence[str] | None = None,
    ) -> None:
        self.column = column
        self.higher_is_better = higher_is_better
        if feature_names is not None:
            self.feature_names = tuple(feature_names)

    def _column_index(self) -> int:
        if isinstance(self.column, int):
            return self.column
        if self.feature_names is None:
            raise KeyError(
                f"không tìm thấy feature {self.column!r}; truyền feature_names khi tạo "
                "mô hình hoặc dùng batch có feature_names"
            )
        if self.column in self.feature_names:
            return self.feature_names.index(self.column)
        raise KeyError(
            f"không tìm thấy feature {self.column!r}; truyền feature_names đúng thứ tự "
            "hoặc dùng chỉ số cột"
        )

    def _score(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        col = self._column_index()
        if not 0 <= col < X.shape[1]:
            raise IndexError(f"cột {col} ngoài phạm vi {X.shape[1]}")
        v = X[:, col]
        return v if self.higher_is_better else -v

    def feature_importance(self) -> dict[str, float] | None:
        if self.feature_names is None:
            return None
        return {n: float(i == self._column_index()) for i, n in enumerate(self.feature_names)}


class _NanMedianImputer:
    """Điền median từng cột; fit chỉ trên dữ liệu được đưa vào ``fit`` (Train)."""

    def fit(self, X: NDArray[np.float64]) -> "_NanMedianImputer":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # cột toàn NaN
            med = np.nanmedian(X, axis=0)
        self.fill_ = np.where(np.isnan(med), 0.0, med)  # giữ nguyên số cột
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        X = X.copy()
        r, c = np.nonzero(np.isnan(X))
        X[r, c] = self.fill_[c]
        return X


class PointwiseClassifierModel(MatchingModel):
    """Bọc estimator kiểu scikit-learn thành mô hình pointwise; điểm = xác suất lớp dương.

    ``impute=True`` (Logistic Regression) điền median học trên Train; ``impute=False`` cho mô hình
    chịu được NaN (LightGBM). ``sample_weight`` được chuyển cho ``estimator.fit``.
    """

    def __init__(self, estimator: Any, *, impute: bool = True, score_method: str = "auto") -> None:
        if score_method not in ("auto", "predict_proba", "decision_function"):
            raise ValueError("score_method không hợp lệ")
        self.estimator = estimator
        self.impute = impute
        self.score_method = score_method

    def _fit(self, X, y, groups, sample_weight) -> None:
        yb = (y > 0.5).astype(int)
        if np.unique(yb).size < 2:
            raise ValueError("cần cả ô dương và ô âm trong dữ liệu huấn luyện")
        try:
            est = clone(self.estimator)
        except TypeError:
            est = copy.deepcopy(self.estimator)
        self.imputer_ = _NanMedianImputer().fit(X) if self.impute else None
        Xt = X if self.imputer_ is None else self.imputer_.transform(X)
        if sample_weight is None:
            est.fit(Xt, yb)
        else:
            est.fit(Xt, yb, sample_weight=sample_weight)
        self.estimator_ = est

    def _score(self, X):
        Xt = X if self.imputer_ is None else self.imputer_.transform(X)
        est = self.estimator_
        method = self.score_method
        if method == "auto":
            method = "predict_proba" if hasattr(est, "predict_proba") else "decision_function"
        if method == "predict_proba":
            col = list(est.classes_).index(1)
            return est.predict_proba(Xt)[:, col]
        return est.decision_function(Xt)

    def feature_importance(self) -> dict[str, float] | None:
        est = getattr(self, "estimator_", None)
        if est is None or self.feature_names is None:
            return None
        if hasattr(est, "feature_importances_"):
            vals = est.feature_importances_
        elif hasattr(est, "coef_"):
            vals = np.abs(np.ravel(est.coef_))  # theo thang gốc của feature, không chuẩn hóa
        else:
            return None
        vals = np.asarray(vals, dtype=np.float64).ravel()
        if vals.size != len(self.feature_names):
            return None
        return {n: float(v) for n, v in zip(self.feature_names, vals)}
