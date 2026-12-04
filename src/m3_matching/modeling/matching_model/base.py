"""Hợp đồng chung của mô hình xếp hạng: chấm điểm từng cặp, xếp hạng, trả top-k ID ứng viên."""

from __future__ import annotations

import os
import pickle
import tempfile
from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.m3_matching.modeling.matching_model.batch import RankingBatch, _as_mask, _as_tensor, _id_tie_ranks
from src.m3_matching.modeling.matching_model.ranking import _DenseLayout, rank_groups


class NotFittedError(RuntimeError):
    """score/predict_scores/rank được gọi trước fit."""


class MatchingModel(ABC):
    """Lớp cơ sở: subclass cài ``_score`` (bắt buộc) và ``_fit`` (nếu có huấn luyện).

    Lớp cha lo đổi dạng dense/ragged, kiểm tra nhãn/shape/feature, NaN, khử trùng, tie-break.
    Nhận ``RankingBatch`` (khuyến nghị) hoặc tensor dense ``(X, y, mask)``.
    """

    #: False cho mô hình luật không cần huấn luyện.
    requires_fit: bool = True
    #: Số ô dương tối đa mỗi query khi fit (mỗi entry tối đa một đáp án). None = không kiểm tra.
    max_positives_per_query: int | None = 1
    #: Tên các cột feature theo đúng thứ tự (feature importance, poster).
    feature_names: tuple[str, ...] | None = None
    n_features_in_: int | None = None
    is_fitted_: bool = False

    def fit(
        self,
        X: RankingBatch | ArrayLike,
        y: ArrayLike | None = None,
        *,
        mask: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> "MatchingModel":
        """Huấn luyện từ ``RankingBatch`` hoặc ``(X, y, mask)`` dense; hàng rỗng bị bỏ khỏi ``groups``."""
        if isinstance(X, RankingBatch):
            if y is not None or mask is not None or sample_weight is not None:
                raise ValueError("với RankingBatch, y/mask/sample_weight nằm trong batch")
            batch = X
            if feature_names is not None:
                batch = replace(batch, feature_names=tuple(feature_names))
        else:
            if y is None:
                raise ValueError("thiếu y")
            batch = RankingBatch.from_dense(
                X, mask, y=y, sample_weight=sample_weight, feature_names=feature_names
            )
        batch.require_labels(self.max_positives_per_query)
        if batch.n_pairs == 0:
            raise ValueError("không có cặp huấn luyện nào (mọi hàng đều bị bỏ?)")

        self.is_fitted_ = False  # fit lỗi giữa chừng không để lại mô hình "đã fit"
        if batch.feature_names is not None:
            self.feature_names = batch.feature_names
        elif self.feature_names is not None and len(self.feature_names) != batch.n_features:
            raise ValueError("feature_names đã lưu không khớp số cột feature")
        self.n_features_in_ = batch.n_features
        self._fit(batch.X, batch.y, batch.groups[batch.groups > 0], batch.sample_weight)
        self.is_fitted_ = True
        return self

    def score(self, batch: RankingBatch) -> NDArray[np.float64]:
        """Điểm từng cặp, shape ``(n_pairs,)``. NaN nghĩa là mô hình không chấm được."""
        if not isinstance(batch, RankingBatch):
            raise TypeError("score nhận RankingBatch; dùng predict_scores cho tensor dense")
        self._check_fitted()
        self._check_features(batch)
        if batch.n_pairs == 0:
            return np.empty(0, dtype=np.float64)
        s = np.asarray(self._score(batch.X), dtype=np.float64)
        if s.shape != (batch.n_pairs,):
            raise ValueError(f"_score() phải trả shape ({batch.n_pairs},), nhận được {s.shape}")
        if np.isinf(s).any():
            raise ValueError("_score() không được trả ±inf (dành cho quy ước đệm); dùng NaN")
        return s

    def predict_scores(
        self,
        X: RankingBatch | ArrayLike,
        mask: ArrayLike | None = None,
        *,
        feature_names: Sequence[str] | None = None,
    ) -> NDArray[np.float64]:
        """Dense: shape ``X.shape[:-1]``, ô đệm -inf, ô NaN giữ NaN; với ``RankingBatch`` như ``score``."""
        batch, layout = self._prepare(X, mask, feature_names)
        s = self.score(batch)
        return s if layout is None else layout.scatter(s, -np.inf)

    def rank(
        self,
        X: RankingBatch | ArrayLike,
        k: int = 5,
        *,
        mask: ArrayLike | None = None,
        feature_names: Sequence[str] | None = None,
        tie_break: ArrayLike | str = "auto",
        min_score: float | None = None,
        return_scores: bool = False,
    ):
        """Top-k chỉ số ứng viên theo điểm giảm dần."""
        if k < 1:
            raise ValueError("k phải lớn hơn hoặc bằng 1")
        batch, layout = self._prepare(X, mask, feature_names)
        scores = self.score(batch)
        tb = self._resolve_tie_break(tie_break, batch, layout)
        idx, top = rank_groups(
            scores, batch.groups, k, tie_break=tb,
            candidate_ids=batch.candidate_ids, min_score=min_score,
        )
        if layout is not None:
            idx = layout.to_columns(idx, batch.offsets)
            if layout.squeeze:
                idx, top = idx[0], top[0]
        return (idx, top) if return_scores else idx

    def rank_ids(
        self,
        batch: RankingBatch,
        k: int = 5,
        *,
        tie_break: ArrayLike | str = "auto",
        min_score: float | None = None,
        return_scores: bool = False,
    ):
        """Top-k ID ứng viên ``(n_queries, k)`` cho ``cand_1..cand_k``; ô trống là None, không trùng ID."""
        if not isinstance(batch, RankingBatch) or batch.candidate_ids is None:
            raise ValueError("rank_ids cần RankingBatch có candidate_ids")
        idx, top = self.rank(
            batch, k, tie_break=tie_break, min_score=min_score, return_scores=True
        )
        ids = batch.ids_at(idx)
        return (ids, top) if return_scores else ids

    def feature_importance(self) -> dict[str, float] | None:
        """Độ quan trọng theo tên feature nếu mô hình hỗ trợ; ngược lại None."""
        return None

    def _fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        groups: NDArray[np.intp],
        sample_weight: NDArray[np.float64] | None,
    ) -> None:
        """Mặc định không làm gì (mô hình luật).

        ``X`` có thể chứa NaN; ``groups``: số ứng viên của từng query (định dạng ``group`` của
        LightGBM ranker); ``sample_weight``: theo cặp hoặc None.
        """

    @abstractmethod
    def _score(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Điểm ``(n_pairs,)``; NaN cho cặp không chấm được (xếp sau cùng), không trả ±inf."""

    def save(self, path: str | Path) -> None:
        """Ghi pickle nguyên tử (ghi file tạm rồi đổi tên)."""
        path = Path(path)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @classmethod
    def load(cls, path: str | Path) -> "MatchingModel":
        """Nạp mô hình. Pickle có thể chạy mã tùy ý: chỉ nạp file do chính nhóm tạo."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"file chứa {type(obj).__name__}, không phải {cls.__name__}")
        return obj

    def _check_fitted(self) -> None:
        if self.requires_fit and not self.is_fitted_:
            raise NotFittedError(f"{type(self).__name__} chưa được fit()")

    def _check_features(self, batch: RankingBatch) -> None:
        if self.n_features_in_ is not None and batch.n_features != self.n_features_in_:
            raise ValueError(
                f"mô hình học với {self.n_features_in_} feature, nhận {batch.n_features}"
            )
        if batch.feature_names is None:
            return
        if self.feature_names is None:
            if not self.requires_fit:  # mô hình luật nhận tên từ dữ liệu đầu tiên
                self.feature_names = batch.feature_names
        elif batch.feature_names != self.feature_names:
            diff = [
                f"{i}: {a!r} != {b!r}"
                for i, (a, b) in enumerate(zip(self.feature_names, batch.feature_names))
                if a != b
            ] or ["độ dài khác nhau"]
            raise ValueError("thứ tự/tên feature không khớp lúc fit: " + "; ".join(diff[:5]))

    def _prepare(
        self,
        X: RankingBatch | ArrayLike,
        mask: ArrayLike | None,
        feature_names: Sequence[str] | None,
    ) -> tuple[RankingBatch, _DenseLayout | None]:
        if isinstance(X, RankingBatch):
            if mask is not None:
                raise ValueError("với RankingBatch không dùng mask")
            if feature_names is not None:
                X = replace(X, feature_names=tuple(feature_names))
            return X, None
        X3, squeeze = _as_tensor(X)
        M = _as_mask(mask, X3.shape[:-1])
        batch = RankingBatch.from_dense(X3, M, feature_names=feature_names)
        return batch, _DenseLayout(M, squeeze)

    @staticmethod
    def _resolve_tie_break(
        tie_break: ArrayLike | str, batch: RankingBatch, layout: _DenseLayout | None
    ) -> NDArray | None:
        if isinstance(tie_break, str):
            if tie_break == "position":
                return None
            if tie_break not in ("auto", "id"):
                raise ValueError("tie_break phải là 'auto', 'id', 'position' hoặc mảng khóa")
            if batch.candidate_ids is None:
                if tie_break == "id":
                    raise ValueError("tie_break='id' cần candidate_ids")
                return None
            return _id_tie_ranks(batch.candidate_ids)
        tb = np.asarray(tie_break)
        if layout is not None:  # dense: (n_c,) dùng chung hoặc (n_q, n_c)
            shape = layout.mask.shape
            if tb.ndim == 1 and tb.size == shape[1]:
                tb = np.broadcast_to(tb, shape)
            if tb.shape != shape:
                raise ValueError(f"tie_break phải có shape {shape} hoặc ({shape[1]},)")
            tb = tb[layout.mask]
        return tb
