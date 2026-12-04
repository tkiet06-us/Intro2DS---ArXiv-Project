"""Tensor đặc trưng (m, n, 11) của một bài và bước điền giá trị thiếu."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.m3_matching.features.pairs import _pair_vector
from src.m3_matching.features.schema import FEATURE_NAMES, MISSING_FILL_VALUES, NAN
from src.m3_matching.features.similarity import tfidf_cosine_matrix
from src.m3_matching.preprocessing import EntryContext, PreparedRecord, prepare_records
from src.schemas import Bibtex, Reference


def fill_missing_features(features: np.ndarray) -> np.ndarray:
    """Điền NaN theo MISSING_FILL_VALUES."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 0 or features.shape[-1] != len(FEATURE_NAMES):
        raise ValueError(f"Trục cuối phải có {len(FEATURE_NAMES)} cột, nhận shape {features.shape}")
    fill = np.array([MISSING_FILL_VALUES[name] for name in FEATURE_NAMES])
    return np.where(np.isnan(features), fill, features)


def feature_tensor(
    entries: Sequence[PreparedRecord], candidates: Sequence[PreparedRecord], fill_missing: bool = False
) -> np.ndarray:
    """Tensor (m, n, 11) của MỘT bài từ entry và ứng viên đã làm sạch.

    ``candidates`` phải là toàn bộ pool của bài: idf của hai cột TF-IDF học trên tiêu đề ứng viên.
    """
    shape = (len(entries), len(candidates), len(FEATURE_NAMES))
    if 0 in shape:
        return np.full(shape, NAN)
    cosine = tfidf_cosine_matrix([e.title for e in entries], [c.title for c in candidates])
    # Ngữ cảnh cite -> tiêu đề ứng viên; idf vẫn chỉ học trên tiêu đề ứng viên của chính bài.
    ctx_cosine = tfidf_cosine_matrix([e.context for e in entries], [c.title for c in candidates])
    tensor = np.zeros(shape)
    for i, entry in enumerate(entries):
        for j, candidate in enumerate(candidates):
            tensor[i, j] = _pair_vector(entry, candidate, cosine[i, j], ctx_cosine[i, j])
    return fill_missing_features(tensor) if fill_missing else tensor


def build_feature_matrix(
    entries: list[Bibtex],
    candidates: list[Reference],
    raw_texts: list[str | None] | None = None,
    fill_missing: bool = False,
    contexts: list[EntryContext | None] | None = None,
) -> np.ndarray:
    """Làm sạch rồi tính :func:`feature_tensor` cho dữ liệu thô của một bài.

    ``raw_texts`` và ``contexts`` song song với ``entries``; ``contexts=None`` thì các cột ``ctx_*`` và
    ``temporal_feasible`` đều NaN.
    """
    prepared = prepare_records(entries, candidates, raw_texts, contexts)
    return feature_tensor(prepared.entries, prepared.candidates, fill_missing)
