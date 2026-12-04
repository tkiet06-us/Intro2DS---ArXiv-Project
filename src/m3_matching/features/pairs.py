"""Vector đặc trưng của một cặp (entry, ứng viên) từ dữ liệu đã làm sạch."""

from __future__ import annotations

from datetime import timedelta

from rapidfuzz import fuzz

from src.m3_matching.features.schema import NAN, TEMPORAL_GRACE_DAYS, YEAR_DIFF_CAP
from src.m3_matching.features.similarity import jaccard, title_levenshtein
from src.m3_matching.preprocessing import EntryContext, PreparedRecord, prepare_candidate, prepare_entry
from src.schemas import Bibtex, Reference


def _arxiv_id_in_fields(entry: PreparedRecord, candidate: PreparedRecord) -> float:
    """1.0 trùng ID, 0.0 mục có ID nhưng toàn ID khác, NaN mục không có ID nào để so."""
    if not entry.arxiv_ids or not candidate.arxiv_id:
        return NAN
    return float(candidate.arxiv_id in entry.arxiv_ids)


def _year_diff(entry: PreparedRecord, candidate: PreparedRecord) -> float:
    """Chênh năm tuyệt đối chuẩn hóa 0..1; NaN nếu một bên thiếu năm."""
    if entry.year is None or candidate.year is None:
        return NAN
    capped = max(-YEAR_DIFF_CAP, min(YEAR_DIFF_CAP, candidate.year - entry.year))  # chặn năm sai/lạ
    return abs(capped) / YEAR_DIFF_CAP


def _ctx_author_in_text(entry: PreparedRecord, candidate: PreparedRecord) -> float:
    """1.0 nếu họ tác giả đầu của ứng viên là một từ viết hoa trong các câu cite; NaN nếu thiếu một bên.

    0.0 chỉ nghĩa "câu cite không nêu tên tác giả này" (trích dẫn dạng số cũng cho 0.0 ở mọi ứng viên của
    hàng), nên tín hiệu có ích khi 1.0 xuất hiện ở một số ứng viên chứ không ở tất cả.
    """
    if not entry.context or not candidate.authors:
        return NAN
    return float(candidate.authors[0][0] in entry.context_names)


def _temporal_feasible(entry: PreparedRecord, candidate: PreparedRecord) -> float:
    """1.0 nếu ứng viên có thể đã tồn tại lúc entry được cite, 0.0 nếu chắc chắn chưa; NaN nếu thiếu ngày.

    So đầu *sớm nhất* của ngày nộp ứng viên với đầu *muộn nhất* của ngày cite (+ dung sai), để ngày chỉ có
    tháng/năm không bao giờ loại nhầm cặp đúng.
    """
    if entry.date_bounds is None or candidate.date_bounds is None:
        return NAN
    return float(candidate.date_bounds[0] <= entry.date_bounds[1] + timedelta(days=TEMPORAL_GRACE_DAYS))


def _pair_vector(
    entry: PreparedRecord, candidate: PreparedRecord, tfidf_cosine: float, ctx_tfidf_cosine: float = NAN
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
    return _pair_vector(prepare_entry(entry, raw_text, context), prepare_candidate(candidate), tfidf_cosine,
                        ctx_tfidf_cosine)
