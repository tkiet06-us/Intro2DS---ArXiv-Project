"""Ba đặc trưng ngữ cảnh trong bài (composite_*) và danh sách cột cần che khi train."""

from __future__ import annotations

import numpy as np

from src.m3_matching.modeling.features.schema import (
    COMPOSITE_WEIGHTS,
    FEATURE_NAMES,
    NAN,
    RANK_DECIMALS,
)

# Che một tín hiệu gốc của composite thì che cả ba cột, nếu không mô hình đọc lại luật qua hạng/margin.
_COMPOSITE_COLUMNS: tuple[str, ...] = (
    "composite_rank_in_pool",
    "composite_margin",
    "composite_col_rank_in_paper",
)


def columns_to_mask(rule_features: list[str]) -> list[str]:
    """Cột cần che khi train nếu luật gán nhãn dùng ``rule_features`` (kèm composite_* nếu cần)."""
    unknown = [name for name in rule_features if name not in FEATURE_NAMES]
    if unknown:
        raise KeyError(f"feature không tồn tại: {unknown}")
    cols = list(dict.fromkeys(rule_features))
    if any(name in COMPOSITE_WEIGHTS for name in rule_features):
        cols += [name for name in _COMPOSITE_COLUMNS if name not in cols]
    return cols


def composite_score_matrix(tensor: np.ndarray) -> np.ndarray:
    """Trung bình có trọng số của các tín hiệu còn dùng được; NaN khi cặp thiếu tiêu đề."""
    names = list(COMPOSITE_WEIGHTS)
    columns = [FEATURE_NAMES.index(name) for name in names]
    weights = np.array([COMPOSITE_WEIGHTS[name] for name in names])
    values = tensor[..., columns]
    available = ~np.isnan(values)
    total_weight = (available * weights).sum(axis=-1)
    weighted_sum = (np.where(available, values, 0.0) * weights).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = weighted_sum / total_weight
    has_title = tensor[..., FEATURE_NAMES.index("has_title")] == 1.0
    return np.where(has_title & (total_weight > 0), score, NAN)


def _dense_percentile_rank(scores: np.ndarray) -> np.ndarray:
    """Hạng dense giảm dần chuẩn hóa [0, 1] (0 = tốt nhất); NaN -> 1.0; không bao giờ trả NaN.

    Mẫu số là kích thước vector nên "thiếu dữ liệu" luôn tệ hơn "có dữ liệu nhưng kém".
    """
    result = np.ones(scores.shape)
    valid = ~np.isnan(scores)
    if valid.any():
        rounded = np.round(scores[valid], RANK_DECIMALS)
        dense_index = np.searchsorted(np.unique(-rounded), -rounded)
        result[valid] = dense_index / max(1, scores.size - 1)
    return result


def _margin_by_row(scores: np.ndarray) -> np.ndarray:
    """S[i,j] - max_{k != j} S[i,k]; ô NaN hoặc hàng < 2 điểm hợp lệ nhận 0.0."""
    result = np.zeros(scores.shape)
    for i, row in enumerate(scores):
        valid = ~np.isnan(row)
        if valid.sum() < 2:
            continue
        rounded = np.round(row[valid], RANK_DECIMALS)
        second, first = np.sort(rounded)[-2:]
        best_of_others = np.where(rounded == first, second, first)
        result[i, valid] = rounded - best_of_others
    return result


def _fill_context_features(tensor: np.ndarray) -> None:
    """Điền tại chỗ ba cột composite_* từ composite_score_matrix."""
    score = composite_score_matrix(tensor)
    tensor[..., FEATURE_NAMES.index("composite_rank_in_pool")] = np.apply_along_axis(
        _dense_percentile_rank, 1, score
    )
    tensor[..., FEATURE_NAMES.index("composite_margin")] = _margin_by_row(score)
    tensor[..., FEATURE_NAMES.index("composite_col_rank_in_paper")] = np.apply_along_axis(
        _dense_percentile_rank, 0, score
    )
