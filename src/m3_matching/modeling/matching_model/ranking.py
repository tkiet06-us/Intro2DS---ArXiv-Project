"""Top-k theo nhóm (vector hóa) và ánh xạ kết quả ragged về tensor dense."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.m3_matching.modeling.matching_model.batch import PAD


def rank_groups(
    scores: ArrayLike,
    groups: ArrayLike,
    k: int = 5,
    *,
    tie_break: ArrayLike | None = None,
    candidate_ids: ArrayLike | None = None,
    min_score: float | None = None,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Top-k mỗi nhóm: điểm giảm dần, NaN xếp sau cùng; hòa thì ``tie_break`` nhỏ rồi vị trí trước.

    ``candidate_ids``: mỗi ID chỉ giữ lần xuất hiện tốt nhất trong nhóm.
    ``min_score``: loại ứng viên điểm ``< min_score`` (NaN cũng bị loại); không bao giờ làm MRR tăng.
    """
    if k < 1:
        raise ValueError("k phải lớn hơn hoặc bằng 1")
    scores = np.asarray(scores, dtype=np.float64)
    groups = np.asarray(groups, dtype=np.intp)
    n_q, n = groups.size, scores.size
    if scores.ndim != 1 or n != int(groups.sum()):
        raise ValueError("scores phải là mảng 1-D có độ dài bằng tổng groups")

    out_idx = np.full((n_q, k), PAD, dtype=np.intp)
    out_top = np.full((n_q, k), -np.inf)
    if n == 0:
        return out_idx, out_top

    gid = np.repeat(np.arange(n_q), groups)
    offsets = np.cumsum(groups) - groups
    is_nan = np.isnan(scores)
    key = np.where(is_nan, 0.0, scores)
    position = np.arange(n)
    keys: list[Any] = [position]
    if tie_break is not None:
        tb = np.asarray(tie_break)
        if tb.shape != (n,):
            raise ValueError(f"tie_break phải có shape ({n},), nhận được {tb.shape}")
        keys.append(tb)
    keys += [-key, is_nan, gid]  # khóa cuối là khóa chính
    order = np.lexsort(keys)
    g = gid[order]

    if candidate_ids is not None:
        ids = np.asarray(candidate_ids)
        if ids.shape != (n,):
            raise ValueError(f"candidate_ids phải có shape ({n},)")
        codes = np.unique(ids.astype(str), return_inverse=True)[1].astype(np.int64)
        combined = g.astype(np.int64) * (int(codes.max()) + 1) + codes[order]
        _, first = np.unique(combined, return_index=True)  # lần đầu = điểm tốt nhất
        keep = np.zeros(order.size, dtype=bool)
        keep[first] = True
        order, g = order[keep], g[keep]

    sc = scores[order]
    if min_score is not None:
        ok = sc >= min_score  # NaN so sánh False nên bị loại
        order, g, sc = order[ok], g[ok], sc[ok]

    count = np.bincount(g, minlength=n_q)
    start = np.cumsum(count) - count
    pos = np.arange(order.size) - start[g]
    sel = pos < k
    out_idx[g[sel], pos[sel]] = order[sel] - offsets[g[sel]]
    out_top[g[sel], pos[sel]] = sc[sel]
    return out_idx, out_top


class _DenseLayout:
    """Ghi nhớ cách ánh xạ kết quả ragged về tensor dense của người gọi."""

    def __init__(self, mask: NDArray[np.bool_], squeeze: bool) -> None:
        self.mask = mask
        self.squeeze = squeeze
        self.cols = np.nonzero(mask)[1]  # cột dense của từng cặp (thứ tự hàng trước)

    def scatter(self, values: NDArray[np.float64], fill: float) -> NDArray[np.float64]:
        out = np.full(self.mask.shape, fill)
        out[self.mask] = values
        return out[0] if self.squeeze else out

    def to_columns(self, idx: NDArray[np.intp], offsets: NDArray[np.intp]) -> NDArray[np.intp]:
        if self.cols.size == 0:
            return idx
        glob = np.where(idx >= 0, offsets[:, None] + idx, 0)
        return np.where(idx >= 0, self.cols[glob], PAD)
