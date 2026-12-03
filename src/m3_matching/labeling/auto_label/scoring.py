"""Ma trận điểm (m mục x n ứng viên) của một bài, đầu vào cho các luật gán nhãn."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from src.m3_matching.modeling import features as feat
from src.schemas import Bibtex, Reference


@dataclass
class PaperScores:
    """Ma trận điểm (m mục x n ứng viên) của một bài. NaN = thiếu dữ liệu để so."""

    entry_keys: list[str]
    candidate_ids: list[str]
    id_match: np.ndarray  # bool: ID arXiv của ứng viên xuất hiện trong url/journal/doi của mục
    entry_has_id: np.ndarray  # bool (m,): mục có ít nhất một ID arXiv
    lev: np.ndarray
    lev_compact: np.ndarray  # Levenshtein sau khi bỏ mọi khoảng trắng (xem _compact)
    token_set: np.ndarray
    partial: np.ndarray
    first_author: np.ndarray  # 1/0, NaN nếu một bên không có tác giả
    any_author: np.ndarray  # 1 nếu chung ít nhất một họ, NaN nếu thiếu tác giả
    year_diff: np.ndarray  # |năm ứng viên - năm mục|, NaN nếu thiếu năm
    short_len: np.ndarray  # độ dài tiêu đề NGẮN hơn của cặp (ký tự, sau chuẩn hóa)

    def metric(self, name: str) -> np.ndarray:
        return getattr(self, name)


def _title(text: str | None) -> str:
    # Tường minh remove_stopwords=False: luật so cả tiêu đề, không phụ thuộc mặc định preprocess.
    return feat.preprocess(text, remove_stopwords=False)


def _compact(title: str) -> str:
    """Bỏ khoảng trắng: M2 hiện tách chữ hoa trong ngoặc nhọn thành "V ariational A pproach"
    (từ ``{V}ariational {A}pproach``), làm Levenshtein thường bị phạt oan."""
    return title.replace(" ", "")


def _entry_ids(entry: Bibtex) -> set[str]:
    text = " ".join(f for f in (entry.url, entry.journal, entry.doi) if f)
    return feat.extract_arxiv_ids(text)


def _similarity(a: list[str], b: list[str], scorer, scale: float) -> np.ndarray:
    """``cdist`` của rapidfuzz, chia về 0..1; ô có chuỗi rỗng ở một bên là NaN."""
    out = np.full((len(a), len(b)), np.nan)
    rows = [i for i, s in enumerate(a) if s]
    cols = [j for j, s in enumerate(b) if s]
    if rows and cols:
        sub = process.cdist([a[i] for i in rows], [b[j] for j in cols], scorer=scorer,
                            dtype=np.float64, workers=1)
        out[np.ix_(rows, cols)] = sub / scale
    return out


def score_paper(entries: Sequence[Bibtex], candidates: Sequence[Reference]) -> PaperScores:
    """Tính mọi điểm cần cho luật trên ma trận m x n của một bài."""
    m, n = len(entries), len(candidates)
    e_titles = [_title(e.title) for e in entries]
    c_titles = [_title(c.ref_title) for c in candidates]
    c_ids = [feat._normalize_arxiv_id(c.ref_arxiv_id) for c in candidates]
    e_ids = [_entry_ids(e) for e in entries]
    e_auth = [feat.author_keys(e.authors) for e in entries]
    c_auth = [feat.author_keys(c.ref_authors) for c in candidates]
    e_year = [e.year for e in entries]
    c_year = [feat.parse_year(c.ref_submission_date) for c in candidates]

    id_match = np.array([[cid in ids for cid in c_ids] for ids in e_ids], dtype=bool).reshape(m, n)
    first = np.full((m, n), np.nan)
    anya = np.full((m, n), np.nan)
    ydiff = np.full((m, n), np.nan)
    short = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            if e_auth[i] and c_auth[j]:
                first[i, j] = float(e_auth[i][0][0] == c_auth[j][0][0])
                anya[i, j] = float(bool({a[0] for a in e_auth[i]} & {a[0] for a in c_auth[j]}))
            if e_year[i] is not None and c_year[j] is not None:
                ydiff[i, j] = abs(c_year[j] - e_year[i])
            short[i, j] = min(len(e_titles[i]), len(c_titles[j]))
    return PaperScores(
        entry_keys=[e.citation_key for e in entries],
        candidate_ids=[c.ref_arxiv_id for c in candidates],
        id_match=id_match,
        entry_has_id=np.array([bool(ids) for ids in e_ids], dtype=bool),
        lev=_similarity(e_titles, c_titles, Levenshtein.normalized_similarity, 1.0),
        lev_compact=_similarity([_compact(t) for t in e_titles], [_compact(t) for t in c_titles],
                                Levenshtein.normalized_similarity, 1.0),
        token_set=_similarity(e_titles, c_titles, fuzz.token_set_ratio, 100.0),
        partial=_similarity(e_titles, c_titles, fuzz.partial_ratio, 100.0),
        first_author=first,
        any_author=anya,
        year_diff=ydiff,
        short_len=short,
    )
