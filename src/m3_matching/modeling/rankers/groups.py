"""Tiện ích duyệt các query (entry) trong mảng cặp phẳng của ``RankingBatch``."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray


def group_offsets(groups: NDArray[np.intp]) -> NDArray[np.intp]:
    """Vị trí bắt đầu của từng query, thêm phần tử cuối là tổng số cặp."""
    return np.concatenate([[0], np.cumsum(groups)]).astype(np.intp)


def group_spans(groups: NDArray[np.intp]) -> Iterator[tuple[int, int]]:
    """Khoảng ``[a, b)`` các cặp của từng query."""
    return pairwise(group_offsets(groups).tolist())


def linear_importance(names: Sequence[str] | None, coef: NDArray | None) -> Mapping[str, float] | None:
    """``|hệ số|`` theo tên feature cho mô hình tuyến tính."""
    if names is None or coef is None or len(coef) != len(names):
        return None
    return {n: float(abs(c)) for n, c in zip(names, coef)}
