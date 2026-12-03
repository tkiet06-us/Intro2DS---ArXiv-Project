"""Tensor đặc trưng (m, n, 17) của một bài và bước điền giá trị thiếu."""

from __future__ import annotations

import numpy as np

from src.m3_matching.modeling.features.context import _fill_context_features
from src.m3_matching.modeling.features.pairs import (
    _pair_vector,
    _prepare_candidate,
    _prepare_entry,
)
from src.m3_matching.modeling.features.schema import FEATURE_NAMES, MISSING_FILL_VALUES, NAN
from src.m3_matching.modeling.features.similarity import tfidf_cosine_matrix
from src.schemas import Bibtex, Reference


def fill_missing_features(features: np.ndarray) -> np.ndarray:
    """Điền NaN theo MISSING_FILL_VALUES; gọi SAU khi đã tính ba cột composite_*."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 0 or features.shape[-1] != len(FEATURE_NAMES):
        raise ValueError(f"Trục cuối phải có {len(FEATURE_NAMES)} cột, nhận shape {features.shape}")
    fill = np.array([MISSING_FILL_VALUES[name] for name in FEATURE_NAMES])
    return np.where(np.isnan(features), fill, features)


def build_feature_matrix(
    entries: list[Bibtex],
    candidates: list[Reference],
    raw_texts: list[str | None] | None = None,
    fill_missing: bool = False,
) -> np.ndarray:
    """Tensor (m, n, 17) của MỘT bài.

    ``entries`` phải là TOÀN BỘ entry của bài (kể cả chưa gán nhãn) và ``candidates`` toàn bộ
    pool, vì cột hạng theo cột so mỗi entry với mọi entry khác.
    """
    if raw_texts is not None and len(raw_texts) != len(entries):
        raise ValueError(f"Có {len(raw_texts)} chuỗi thô nhưng {len(entries)} mục BibTeX")
    shape = (len(entries), len(candidates), len(FEATURE_NAMES))
    if 0 in shape:
        return np.full(shape, NAN)
    raws = raw_texts if raw_texts is not None else [None] * len(entries)
    prepared_entries = [_prepare_entry(entry, raw) for entry, raw in zip(entries, raws)]
    prepared_candidates = [_prepare_candidate(candidate) for candidate in candidates]
    cosine = tfidf_cosine_matrix(
        [p.title for p in prepared_entries], [p.title for p in prepared_candidates]
    )
    tensor = np.zeros(shape)
    for i, prepared_entry in enumerate(prepared_entries):
        for j, prepared_candidate in enumerate(prepared_candidates):
            tensor[i, j] = _pair_vector(prepared_entry, prepared_candidate, cosine[i, j])
    _fill_context_features(tensor)
    # Điền SAU _fill_context_features: composite_score cần NaN gốc để bỏ tín hiệu thiếu.
    return fill_missing_features(tensor) if fill_missing else tensor
