"""Độ đo tương đồng chuỗi: n-gram, Jaccard, Levenshtein, cosine TF-IDF."""

from __future__ import annotations

import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer

from src.m3_matching.modeling.features.schema import NAN


def char_ngrams(text: str, n: int = 3) -> set[str]:
    """Tập n-gram ký tự liên tiếp, ví dụ char_ngrams("night", 2) = {"ni","ig","gh","ht"}."""
    if not text:
        return set()
    if len(text) < n:
        return {text}
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def jaccard(set_a: set, set_b: set) -> float:
    """|A ∩ B| / |A ∪ B|; NaN nếu một trong hai tập rỗng (thiếu dữ liệu)."""
    if not set_a or not set_b:
        return NAN
    return len(set_a & set_b) / len(set_a | set_b)


def title_levenshtein(title_a: str, title_b: str) -> float:
    """1 - khoảng cách / độ dài chuỗi dài hơn; NaN nếu một chuỗi rỗng."""
    if not title_a or not title_b:
        return NAN
    return Levenshtein.normalized_similarity(title_a, title_b)


def tfidf_cosine_matrix(entry_titles: list[str], candidate_titles: list[str]) -> np.ndarray:
    """Cosine TF-IDF (m, n); idf chỉ học trên tiêu đề ứng viên của chính bài (không rò rỉ)."""
    shape = (len(entry_titles), len(candidate_titles))
    nan_matrix = np.full(shape, NAN)
    corpus = [title for title in candidate_titles if title]
    if 0 in shape or not corpus:
        return nan_matrix
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
    try:
        vectorizer.fit(corpus)
    except ValueError:  # từ điển rỗng
        return nan_matrix
    # Hàng đã chuẩn hóa L2 nên tích vô hướng là cosine.
    entry_vectors = vectorizer.transform(entry_titles)
    candidate_vectors = vectorizer.transform(candidate_titles)
    result = (entry_vectors @ candidate_vectors.T).toarray()
    result[[not title for title in entry_titles], :] = NAN
    result[:, [not title for title in candidate_titles]] = NAN
    return result
