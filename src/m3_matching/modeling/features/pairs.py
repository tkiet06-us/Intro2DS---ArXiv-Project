"""Vector đặc trưng của một cặp (mục BibTeX, ứng viên)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from rapidfuzz import fuzz

from src.m3_matching.modeling.features.citation import EntryContext, capitalized_names
from src.m3_matching.modeling.features.schema import NAN, TEMPORAL_GRACE_DAYS, YEAR_DIFF_CAP
from src.m3_matching.modeling.features.similarity import char_ngrams, jaccard, title_levenshtein
from src.m3_matching.modeling.features.text import (
    _normalize_arxiv_id,
    author_keys,
    extract_arxiv_ids,
    parse_date_bounds,
    parse_year,
    preprocess,
)
from src.schemas import Bibtex, Reference


@dataclass(frozen=True)
class _Prepared:
    """Dữ liệu đã làm sạch của một bên, tính một lần dùng nhiều lần."""

    title: str
    char3: frozenset[str]
    authors: tuple[tuple[str, str], ...]
    year: int | None
    arxiv_ids: frozenset[str] = frozenset()  # chỉ phía BibTeX
    arxiv_id: str = ""  # chỉ phía ứng viên
    context: str = ""  # chỉ phía BibTeX: các câu cite entry, đã làm sạch (bỏ stopword)
    context_names: frozenset[str] = frozenset()  # chỉ phía BibTeX: từ viết hoa trong các câu cite
    # Phía BibTeX: khoảng ngày của version đầu tiên cite entry; phía ứng viên: khoảng ngày nộp bài.
    date_bounds: tuple[date, date] | None = None


def _prepare_entry(
    entry: Bibtex, raw_text: str | None = None, context: EntryContext | None = None
) -> _Prepared:
    """Làm sạch một mục BibTeX; raw_text bổ sung ID arXiv và năm khi trường bị thiếu.

    ``context`` (từ cây M2) cho ngữ cảnh trích dẫn và ngày cite; None thì ba cột ``ctx_*``/``temporal_*`` là NaN.
    """
    title = preprocess(entry.title, remove_stopwords=True)
    raw_text = raw_text or getattr(entry, "raw", None)
    text_fields = (entry.url, entry.journal, entry.doi, raw_text)
    return _Prepared(
        title=title,
        char3=frozenset(char_ngrams(title)),
        authors=tuple(author_keys(entry.authors)),
        year=entry.year if entry.year is not None else parse_year(raw_text),
        arxiv_ids=frozenset(extract_arxiv_ids(" ".join(f for f in text_fields if f))),
        context=preprocess(context.text, remove_stopwords=True) if context else "",
        context_names=capitalized_names(context.text) if context else frozenset(),
        date_bounds=parse_date_bounds(context.cite_date) if context else None,
    )


def _prepare_candidate(candidate: Reference) -> _Prepared:
    title = preprocess(candidate.ref_title, remove_stopwords=True)
    return _Prepared(
        title=title,
        char3=frozenset(char_ngrams(title)),
        authors=tuple(author_keys(candidate.ref_authors)),
        year=parse_year(candidate.ref_submission_date),
        arxiv_id=_normalize_arxiv_id(candidate.ref_arxiv_id),
        date_bounds=parse_date_bounds(candidate.ref_submission_date),
    )


def _arxiv_id_in_fields(entry: _Prepared, candidate: _Prepared) -> float:
    """1.0 trùng ID, 0.0 mục có ID nhưng toàn ID khác, NaN mục không có ID nào để so."""
    if not entry.arxiv_ids or not candidate.arxiv_id:
        return NAN
    return float(candidate.arxiv_id in entry.arxiv_ids)


def _year_diff(entry: _Prepared, candidate: _Prepared) -> float:
    """Chênh năm tuyệt đối chuẩn hóa 0..1; NaN nếu một bên thiếu năm."""
    if entry.year is None or candidate.year is None:
        return NAN
    capped = max(-YEAR_DIFF_CAP, min(YEAR_DIFF_CAP, candidate.year - entry.year))  # chặn năm sai/lạ
    return abs(capped) / YEAR_DIFF_CAP


def _ctx_author_in_text(entry: _Prepared, candidate: _Prepared) -> float:
    """1.0 nếu họ tác giả đầu của ứng viên là một từ viết hoa trong các câu cite; NaN nếu thiếu một bên.

    0.0 chỉ nghĩa "câu cite không nêu tên tác giả này" (trích dẫn dạng số cũng cho 0.0 ở mọi ứng viên của
    hàng), nên tín hiệu có ích khi 1.0 xuất hiện ở một số ứng viên chứ không ở tất cả.
    """
    if not entry.context or not candidate.authors:
        return NAN
    return float(candidate.authors[0][0] in entry.context_names)


def _temporal_feasible(entry: _Prepared, candidate: _Prepared) -> float:
    """1.0 nếu ứng viên có thể đã tồn tại lúc entry được cite, 0.0 nếu chắc chắn chưa; NaN nếu thiếu ngày.

    So đầu *sớm nhất* của ngày nộp ứng viên với đầu *muộn nhất* của ngày cite (+ dung sai), để ngày chỉ có
    tháng/năm không bao giờ loại nhầm cặp đúng.
    """
    if entry.date_bounds is None or candidate.date_bounds is None:
        return NAN
    return float(candidate.date_bounds[0] <= entry.date_bounds[1] + timedelta(days=TEMPORAL_GRACE_DAYS))


def _pair_vector(
    entry: _Prepared, candidate: _Prepared, tfidf_cosine: float, ctx_tfidf_cosine: float = NAN
) -> list[float]:
    """Vector của một cặp; feature thiếu đầu vào là NaN."""
    has_title = bool(entry.title and candidate.title)
    has_authors = bool(entry.authors and candidate.authors)
    if has_title:
        lev = title_levenshtein(entry.title, candidate.title)
        char3_jaccard = jaccard(entry.char3, candidate.char3)
        containment = fuzz.partial_ratio(entry.title, candidate.title) / 100
        tfidf = tfidf_cosine
    else:
        lev = char3_jaccard = containment = tfidf = NAN
    if has_authors:
        first_match = float(entry.authors[0][0] == candidate.authors[0][0])
        surname_jaccard = jaccard({a[0] for a in entry.authors}, {a[0] for a in candidate.authors})
    else:
        first_match = surname_jaccard = NAN
    return [
        _arxiv_id_in_fields(entry, candidate),
        lev,
        char3_jaccard,
        containment,
        tfidf,
        first_match,
        surname_jaccard,
        _year_diff(entry, candidate),
        ctx_tfidf_cosine,
        _ctx_author_in_text(entry, candidate),
        _temporal_feasible(entry, candidate),
    ]


def build_features(
    entry: Bibtex,
    candidate: Reference,
    tfidf_cosine: float = NAN,
    raw_text: str | None = None,
    context: EntryContext | None = None,
    ctx_tfidf_cosine: float = NAN,
) -> list[float]:
    """Vector cho MỘT cặp; hai cosine TF-IDF cần cả pool nên truyền sẵn hoặc dùng build_feature_matrix."""
    prepared_entry = _prepare_entry(entry, raw_text, context)
    return _pair_vector(prepared_entry, _prepare_candidate(candidate), tfidf_cosine, ctx_tfidf_cosine)
