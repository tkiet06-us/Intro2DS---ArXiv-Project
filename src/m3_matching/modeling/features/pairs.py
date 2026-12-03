"""Vector đặc trưng của một cặp (mục BibTeX, ứng viên)."""

from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz import fuzz

from src.m3_matching.modeling.features.schema import NAN, YEAR_DIFF_CAP
from src.m3_matching.modeling.features.similarity import char_ngrams, jaccard, title_levenshtein
from src.m3_matching.modeling.features.text import (
    _normalize_arxiv_id,
    author_keys,
    extract_arxiv_ids,
    parse_year,
    preprocess,
)
from src.schemas import Bibtex, Reference


@dataclass(frozen=True)
class _Prepared:
    """Dữ liệu đã làm sạch của một bên, tính một lần dùng nhiều lần."""

    title: str
    words: frozenset[str]
    char3: frozenset[str]
    authors: tuple[tuple[str, str], ...]
    year: int | None
    arxiv_ids: frozenset[str] = frozenset()  # chỉ phía BibTeX
    arxiv_id: str = ""  # chỉ phía ứng viên


def _prepare_entry(entry: Bibtex, raw_text: str | None = None) -> _Prepared:
    """Làm sạch một mục BibTeX; raw_text bổ sung ID arXiv và năm khi trường bị thiếu."""
    title = preprocess(entry.title, remove_stopwords=True)
    raw_text = raw_text or getattr(entry, "raw", None)
    text_fields = (entry.url, entry.journal, entry.doi, raw_text)
    return _Prepared(
        title=title,
        words=frozenset(title.split()),
        char3=frozenset(char_ngrams(title)),
        authors=tuple(author_keys(entry.authors)),
        year=entry.year if entry.year is not None else parse_year(raw_text),
        arxiv_ids=frozenset(extract_arxiv_ids(" ".join(f for f in text_fields if f))),
    )


def _prepare_candidate(candidate: Reference) -> _Prepared:
    title = preprocess(candidate.ref_title, remove_stopwords=True)
    return _Prepared(
        title=title,
        words=frozenset(title.split()),
        char3=frozenset(char_ngrams(title)),
        authors=tuple(author_keys(candidate.ref_authors)),
        year=parse_year(candidate.ref_submission_date),
        arxiv_id=_normalize_arxiv_id(candidate.ref_arxiv_id),
    )


def _arxiv_id_in_fields(entry: _Prepared, candidate: _Prepared) -> float:
    """1.0 trùng ID, 0.0 mục có ID nhưng toàn ID khác, NaN mục không có ID nào để so."""
    if not entry.arxiv_ids or not candidate.arxiv_id:
        return NAN
    return float(candidate.arxiv_id in entry.arxiv_ids)


def _year_features(entry: _Prepared, candidate: _Prepared) -> tuple[float, float, float]:
    """(year_match, year_diff, has_year); hai giá trị đầu NaN nếu thiếu năm."""
    if entry.year is None or candidate.year is None:
        return NAN, NAN, 0.0
    signed = candidate.year - entry.year
    capped = max(-YEAR_DIFF_CAP, min(YEAR_DIFF_CAP, signed))  # chặn năm sai/lạ
    return float(signed == 0), abs(capped) / YEAR_DIFF_CAP, 1.0


def _pair_vector(entry: _Prepared, candidate: _Prepared, tfidf_cosine: float) -> list[float]:
    """Vector của một cặp; feature thiếu đầu vào là NaN, ba cột ngữ cảnh để NaN."""
    has_title = bool(entry.title and candidate.title)
    has_authors = bool(entry.authors and candidate.authors)
    year_match, year_diff, has_year = _year_features(entry, candidate)
    if has_title:
        lev = title_levenshtein(entry.title, candidate.title)
        word_jaccard = jaccard(entry.words, candidate.words)
        char3_jaccard = jaccard(entry.char3, candidate.char3)
        token_set = fuzz.token_set_ratio(entry.title, candidate.title) / 100
        containment = fuzz.partial_ratio(entry.title, candidate.title) / 100
        tfidf = tfidf_cosine
    else:
        lev = word_jaccard = char3_jaccard = token_set = containment = tfidf = NAN
    if has_authors:
        first_match = float(entry.authors[0][0] == candidate.authors[0][0])
        surname_jaccard = jaccard({a[0] for a in entry.authors}, {a[0] for a in candidate.authors})
    else:
        first_match = surname_jaccard = NAN
    return [
        _arxiv_id_in_fields(entry, candidate),
        lev,
        word_jaccard,
        char3_jaccard,
        token_set,
        containment,
        tfidf,
        first_match,
        surname_jaccard,
        year_match,
        year_diff,
        float(has_title),
        float(has_authors),
        has_year,
        NAN,  # composite_rank_in_pool
        NAN,  # composite_margin
        NAN,  # composite_col_rank_in_paper
    ]


def build_features(
    entry: Bibtex,
    candidate: Reference,
    tfidf_cosine: float = NAN,
    raw_text: str | None = None,
) -> list[float]:
    """Vector cho MỘT cặp; TF-IDF cần cả pool nên truyền sẵn hoặc dùng build_feature_matrix."""
    prepared_entry = _prepare_entry(entry, raw_text)
    return _pair_vector(prepared_entry, _prepare_candidate(candidate), tfidf_cosine)
