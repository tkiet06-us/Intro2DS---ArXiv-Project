"""``RankingBatch``: dữ liệu xếp hạng dạng phẳng (ragged), mỗi query là một entry BibTeX."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

PAD = -1


def _as_tensor(X: ArrayLike) -> tuple[NDArray[np.float64], bool]:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 2:
        return arr[None, ...], True
    if arr.ndim == 3:
        return arr, False
    raise ValueError(
        "X phải có shape (candidates, features) hoặc (queries, candidates, features)"
    )


def _as_mask(mask: ArrayLike | None, shape: tuple[int, ...]) -> NDArray[np.bool_]:
    if mask is None:
        return np.ones(shape, dtype=bool)
    M = np.asarray(mask, dtype=bool)
    if M.ndim == 1 and len(shape) == 2 and shape[0] == 1:
        M = M[None, :]
    if M.shape != shape:
        raise ValueError(f"mask phải có shape {shape}, nhận được {M.shape}")
    return M


def _object_array(values: Sequence[Any], n: int, what: str) -> NDArray[np.object_]:
    """Mảng object 1-D an toàn với phần tử là tuple (np.asarray sẽ làm phẳng tuple)."""
    values = list(values)
    if len(values) != n:
        raise ValueError(f"{what} phải có {n} phần tử, nhận được {len(values)}")
    out = np.empty(n, dtype=object)
    for i, v in enumerate(values):
        out[i] = v
    return out


def _id_tie_ranks(ids: NDArray[np.object_]) -> NDArray[np.int64]:
    """Hạng tăng dần theo chuỗi ID (khóa tie-break)."""
    return np.unique(np.asarray(ids).astype(str), return_inverse=True)[1].astype(np.int64)


class DenseView(NamedTuple):
    """Dạng đệm của một RankingBatch (ô đệm của X là NaN, của y là 0)."""

    X: NDArray[np.float64]  # (n_queries, max_group, n_features)
    mask: NDArray[np.bool_]  # (n_queries, max_group), đệm bên phải
    y: NDArray[np.float64] | None
    sample_weight: NDArray[np.float64] | None


@dataclass(frozen=True, eq=False)
class RankingBatch:
    """Dữ liệu xếp hạng phẳng, không đệm; các mảng không được sửa tại chỗ sau khi tạo.

    Dùng ``select_queries``, ``with_query_weights``, ``with_features_masked`` để lấy bản mới.
    """

    X: NDArray[np.float64]
    groups: NDArray[np.intp]
    y: NDArray[np.float64] | None = None
    sample_weight: NDArray[np.float64] | None = None
    candidate_ids: NDArray[np.object_] | None = None
    query_ids: NDArray[np.object_] | None = None
    feature_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        X = np.asarray(self.X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X phải có shape (n_pairs, n_features), nhận được {X.shape}")
        if np.isinf(X).any():
            raise ValueError("X chứa ±inf; chỉ cho phép NaN (thiếu dữ liệu)")

        raw_groups = np.asarray(self.groups)
        if raw_groups.ndim != 1 or (raw_groups.size and raw_groups.dtype.kind not in "iu"):
            raise ValueError("groups phải là mảng 1-D số nguyên")
        groups = raw_groups.astype(np.intp)
        if (groups < 0).any():
            raise ValueError("groups không được âm")
        n = X.shape[0]
        if int(groups.sum()) != n:
            raise ValueError(f"tổng groups ({int(groups.sum())}) phải bằng số cặp ({n})")

        y = None
        if self.y is not None:
            y = np.asarray(self.y, dtype=np.float64)
            if y.shape != (n,):
                raise ValueError(f"y phải có shape ({n},), nhận được {y.shape}")
            if not np.isin(y, (0.0, 1.0)).all():
                raise ValueError("y chỉ được nhận giá trị 0 hoặc 1 (không NaN)")

        w = None
        if self.sample_weight is not None:
            w = np.asarray(self.sample_weight, dtype=np.float64)
            if w.shape != (n,):
                raise ValueError(f"sample_weight phải có shape ({n},), nhận được {w.shape}")
            if not np.isfinite(w).all() or (w < 0).any():
                raise ValueError("sample_weight phải hữu hạn và không âm")

        ids = None
        if self.candidate_ids is not None:
            ids = _object_array(self.candidate_ids, n, "candidate_ids")
            if any(v is None for v in ids):
                raise ValueError("candidate_ids không được chứa None")

        qids = None
        if self.query_ids is not None:
            qids = _object_array(self.query_ids, groups.size, "query_ids")

        names = None
        if self.feature_names is not None:
            names = tuple(self.feature_names)
            if len(names) != X.shape[1]:
                raise ValueError("feature_names không khớp số cột feature")
            if len(set(names)) != len(names):
                raise ValueError("feature_names có tên trùng nhau")

        for key, val in (
            ("X", X), ("groups", groups), ("y", y), ("sample_weight", w),
            ("candidate_ids", ids), ("query_ids", qids), ("feature_names", names),
        ):
            object.__setattr__(self, key, val)

    @property
    def n_pairs(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_queries(self) -> int:
        return int(self.groups.size)

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def offsets(self) -> NDArray[np.intp]:
        """Vị trí đầu của từng query trong X."""
        return np.cumsum(self.groups) - self.groups

    @property
    def group_index(self) -> NDArray[np.intp]:
        """Query của từng cặp, shape (n_pairs,)."""
        return np.repeat(np.arange(self.n_queries), self.groups)

    def require_labels(self, max_positives: int | None = 1) -> None:
        """Có nhãn, và mỗi query có không quá ``max_positives`` ô dương."""
        if self.y is None:
            raise ValueError("batch không có nhãn y")
        if max_positives is not None and self.n_pairs:
            pos = np.bincount(self.group_index, weights=self.y, minlength=self.n_queries)
            bad = np.flatnonzero(pos > max_positives)
            if bad.size:
                raise ValueError(
                    f"{bad.size} query có hơn {max_positives} ô dương "
                    f"(ví dụ query #{int(bad[0])}); mỗi entry chỉ có tối đa một đáp án"
                )

    def select_queries(self, keep: ArrayLike) -> "RankingBatch":
        """Giữ các query có ``keep`` True (mảng bool độ dài n_queries)."""
        keep = np.asarray(keep)
        if keep.dtype != bool or keep.shape != (self.n_queries,):
            raise ValueError(f"keep phải là mảng bool shape ({self.n_queries},)")
        pk = np.repeat(keep, self.groups)
        return replace(
            self,
            X=self.X[pk],
            groups=self.groups[keep],
            y=None if self.y is None else self.y[pk],
            sample_weight=None if self.sample_weight is None else self.sample_weight[pk],
            candidate_ids=None if self.candidate_ids is None else self.candidate_ids[pk],
            query_ids=None if self.query_ids is None else self.query_ids[keep],
        )

    def with_query_weights(self, weights: ArrayLike) -> "RankingBatch":
        """Gán trọng số theo query; thay trọng số cũ."""
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (self.n_queries,):
            raise ValueError(f"weights phải có shape ({self.n_queries},)")
        return replace(self, sample_weight=np.repeat(w, self.groups))

    def with_features_masked(
        self, queries: ArrayLike, columns: Sequence[int | str]
    ) -> "RankingBatch":
        """Đặt NaN cho ``columns`` ở các query được chọn (che feature trùng luật, stress test)."""
        q = np.asarray(queries)
        if q.dtype != bool or q.shape != (self.n_queries,):
            raise ValueError(f"queries phải là mảng bool shape ({self.n_queries},)")
        cols = []
        for c in columns:
            if isinstance(c, str):
                if self.feature_names is None or c not in self.feature_names:
                    raise KeyError(f"không tìm thấy feature {c!r}")
                cols.append(self.feature_names.index(c))
            else:
                if not 0 <= int(c) < self.n_features:
                    raise IndexError(f"cột {c} ngoài phạm vi")
                cols.append(int(c))
        X = self.X.copy()
        rows = np.flatnonzero(np.repeat(q, self.groups))
        if rows.size and cols:
            X[np.ix_(rows, cols)] = np.nan
        return replace(self, X=X)

    @classmethod
    def concat(cls, batches: Sequence["RankingBatch"]) -> "RankingBatch":
        """Ghép nhiều batch (mỗi bài một batch); các trường tùy chọn phải đồng nhất."""
        batches = list(batches)
        if not batches:
            raise ValueError("concat cần ít nhất một batch")
        if len({b.feature_names for b in batches}) > 1:
            raise ValueError("các batch có feature_names khác nhau")
        if len({b.n_features for b in batches}) > 1:
            raise ValueError("các batch có số feature khác nhau")
        for attr in ("y", "sample_weight", "candidate_ids", "query_ids"):
            if len({getattr(b, attr) is None for b in batches}) > 1:
                raise ValueError(f"trường {attr} có ở một số batch nhưng thiếu ở batch khác")

        def cat(attr: str):
            if getattr(batches[0], attr) is None:
                return None
            return np.concatenate([getattr(b, attr) for b in batches])

        return cls(
            X=np.concatenate([b.X for b in batches]),
            groups=np.concatenate([b.groups for b in batches]),
            y=cat("y"),
            sample_weight=cat("sample_weight"),
            candidate_ids=cat("candidate_ids"),
            query_ids=cat("query_ids"),
            feature_names=batches[0].feature_names,
        )

    @classmethod
    def from_dense(
        cls,
        X: ArrayLike,
        mask: ArrayLike | None = None,
        *,
        y: ArrayLike | None = None,
        sample_weight: ArrayLike | None = None,
        candidate_ids: ArrayLike | None = None,
        query_ids: Sequence[Any] | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> "RankingBatch":
        """Dựng batch từ tensor đệm; ô ``mask`` False bị bỏ.

        ``sample_weight``: ``(n_queries, n_candidates)`` hoặc ``(n_queries,)``;
        ``candidate_ids``: ``(n_queries, n_candidates)`` hoặc ``(n_candidates,)`` dùng chung.
        """
        X3, squeeze = _as_tensor(X)
        shape = X3.shape[:-1]
        n_q, n_c = shape
        M = _as_mask(mask, shape)

        Y = None
        if y is not None:
            Y = np.asarray(y, dtype=np.float64)
            if Y.ndim == 1 and n_q == 1:
                Y = Y[None, :]
            if Y.shape != shape:
                raise ValueError(f"y phải có shape {shape}, nhận được {Y.shape}")

        W = None
        if sample_weight is not None:
            W = np.asarray(sample_weight, dtype=np.float64)
            if W.ndim == 1:
                if not squeeze and W.size == n_q:
                    W = np.broadcast_to(W[:, None], shape)
                elif W.size == n_c and n_q == 1:
                    W = W[None, :]
            if W.shape != shape:
                raise ValueError(
                    f"sample_weight phải có shape {shape} hoặc ({n_q},), nhận được {W.shape}"
                )

        ids = None
        if candidate_ids is not None:
            raw = np.asarray(candidate_ids, dtype=object)
            if raw.ndim == 1:
                raw = np.broadcast_to(raw, shape)
            if raw.shape != shape:
                raise ValueError(f"candidate_ids phải có shape {shape} hoặc ({n_c},)")
            ids = raw[M]

        return cls(
            X=X3[M],
            groups=M.sum(axis=1),
            y=None if Y is None else Y[M],
            sample_weight=None if W is None else W[M],
            candidate_ids=ids,
            query_ids=query_ids,
            feature_names=None if feature_names is None else tuple(feature_names),
        )

    def to_dense(self) -> DenseView:
        """Đệm về tensor ``(n_queries, max_group, n_features)``; ô đệm bên phải."""
        n_c = int(self.groups.max()) if self.n_queries else 0
        M = np.arange(n_c)[None, :] < self.groups[:, None]
        X3 = np.full((self.n_queries, n_c, self.n_features), np.nan)
        X3[M] = self.X
        Y = W = None
        if self.y is not None:
            Y = np.zeros((self.n_queries, n_c))
            Y[M] = self.y
        if self.sample_weight is not None:
            W = np.zeros((self.n_queries, n_c))
            W[M] = self.sample_weight
        return DenseView(X3, M, Y, W)

    def ids_at(self, idx: ArrayLike) -> NDArray[np.object_]:
        """Đổi chỉ số trong-query ``(n_queries, k)`` sang ID; PAD thành None."""
        if self.candidate_ids is None:
            raise ValueError("batch không có candidate_ids")
        idx = np.asarray(idx)
        if idx.ndim != 2 or idx.shape[0] != self.n_queries:
            raise ValueError(f"idx phải có shape ({self.n_queries}, k)")
        valid = idx >= 0
        if (idx >= self.groups[:, None]).any():
            raise IndexError("idx vượt quá số ứng viên của query")
        if self.n_pairs == 0:
            return np.full(idx.shape, None, dtype=object)
        glob = np.where(valid, self.offsets[:, None] + idx, 0)
        out = self.candidate_ids[glob]  # fancy indexing: luôn là bản sao
        out[~valid] = None
        return out


def indices_to_ids(order: ArrayLike, ids: ArrayLike) -> NDArray[np.object_]:
    """Đổi chỉ số xếp hạng (có PAD) sang ID, ô PAD thành None.

    Dùng thay cho ``ids[order]`` vì ``-1`` là chỉ số hợp lệ của Python và sẽ trả ứng viên cuối.
    """
    order_arr = np.asarray(order)
    one = order_arr.ndim == 1
    order_arr = order_arr[None, :] if one else order_arr
    if order_arr.ndim != 2:
        raise ValueError("order phải là mảng 1-D hoặc 2-D")
    ids_arr = np.asarray(ids, dtype=object)
    if ids_arr.ndim == 1:
        ids_arr = np.broadcast_to(ids_arr, (order_arr.shape[0], ids_arr.size))
    if ids_arr.ndim != 2 or ids_arr.shape[0] != order_arr.shape[0]:
        raise ValueError("ids phải là (n_candidates,) hoặc (n_queries, n_candidates)")
    valid = order_arr >= 0
    if (order_arr >= ids_arr.shape[1]).any():
        raise IndexError("order vượt quá số ứng viên")
    if ids_arr.shape[1] == 0:
        out = np.full(order_arr.shape, None, dtype=object)
    else:
        out = np.take_along_axis(ids_arr, np.where(valid, order_arr, 0), axis=1).astype(object)
        out[~valid] = None
    return out[0] if one else out
