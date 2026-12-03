"""Tensor đặc trưng (m, n, 11) của một bài và bước điền giá trị thiếu."""

from __future__ import annotations

import numpy as np

from src.m3_matching.modeling.features.citation import EntryContext
from src.m3_matching.modeling.features.pairs import (
    _pair_vector,
    _prepare_candidate,
    _prepare_entry,
)
from src.m3_matching.modeling.features.schema import FEATURE_NAMES, MISSING_FILL_VALUES, NAN
from src.m3_matching.modeling.features.similarity import tfidf_cosine_matrix
from src.schemas import Bibtex, Reference


def fill_missing_features(features: np.ndarray) -> np.ndarray:
    """Điền NaN theo MISSING_FILL_VALUES."""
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
    contexts: list[EntryContext | None] | None = None,
) -> np.ndarray:
    """Tensor (m, n, 11) của MỘT bài.

    ``candidates`` phải là toàn bộ pool của bài (idf của hai cột TF-IDF học trên pool). ``raw_texts`` và ``contexts`` (ngữ cảnh
    trích dẫn từ cây M2) song song với ``entries``; ``contexts=None`` thì các cột ``ctx_*`` và
    ``temporal_feasible`` đều NaN.
    """
    if raw_texts is not None and len(raw_texts) != len(entries):
        raise ValueError(f"Có {len(raw_texts)} chuỗi thô nhưng {len(entries)} mục BibTeX")
    if contexts is not None and len(contexts) != len(entries):
        raise ValueError(f"Có {len(contexts)} ngữ cảnh trích dẫn nhưng {len(entries)} mục BibTeX")
    shape = (len(entries), len(candidates), len(FEATURE_NAMES))
    if 0 in shape:
        return np.full(shape, NAN)
    raws = raw_texts if raw_texts is not None else [None] * len(entries)
    ctxs = contexts if contexts is not None else [None] * len(entries)
    prepared_entries = [_prepare_entry(entry, raw, ctx) for entry, raw, ctx in zip(entries, raws, ctxs)]
    prepared_candidates = [_prepare_candidate(candidate) for candidate in candidates]
    cosine = tfidf_cosine_matrix(
        [p.title for p in prepared_entries], [p.title for p in prepared_candidates]
    )
    # Ngữ cảnh cite -> tiêu đề ứng viên; idf vẫn chỉ học trên tiêu đề ứng viên của chính bài.
    ctx_cosine = tfidf_cosine_matrix(
        [p.context for p in prepared_entries], [p.title for p in prepared_candidates]
    )
    tensor = np.zeros(shape)
    for i, prepared_entry in enumerate(prepared_entries):
        for j, prepared_candidate in enumerate(prepared_candidates):
            tensor[i, j] = _pair_vector(prepared_entry, prepared_candidate, cosine[i, j], ctx_cosine[i, j])
    return fill_missing_features(tensor) if fill_missing else tensor
