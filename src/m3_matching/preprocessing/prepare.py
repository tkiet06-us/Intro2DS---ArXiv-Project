"""Làm sạch từng entry và từng ứng viên của một bài trước khi tính đặc trưng.

Mỗi đối tượng được xử lý độc lập (không cần nhãn hay bên còn lại của cặp), nên làm một lần cho mọi bài.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from src.m3_matching.preprocessing.citation import EntryContext, capitalized_names
from src.m3_matching.preprocessing.text import (
    _normalize_arxiv_id,
    author_keys,
    char_ngrams,
    extract_arxiv_ids,
    parse_date_bounds,
    parse_year,
    preprocess,
)
from src.schemas import Bibtex, Reference

if TYPE_CHECKING:
    from src.m3_matching.data.papers import Paper

log = logging.getLogger("m3.preprocess")


@dataclass(frozen=True)
class PreparedRecord:
    """Dữ liệu đã làm sạch của một entry hoặc một ứng viên."""

    title: str
    char3: frozenset[str]
    authors: tuple[tuple[str, str], ...]
    year: int | None
    arxiv_ids: frozenset[str] = frozenset()  # chỉ phía entry
    arxiv_id: str = ""  # chỉ phía ứng viên
    context: str = ""  # chỉ phía entry: các câu cite entry, đã làm sạch (bỏ stopword)
    context_names: frozenset[str] = frozenset()  # chỉ phía entry: từ viết hoa trong các câu cite
    # Phía entry: khoảng ngày của version đầu tiên cite entry; phía ứng viên: khoảng ngày nộp bài.
    date_bounds: tuple[date, date] | None = None


@dataclass(frozen=True)
class PreparedPaper:
    """Các entry và ứng viên đã làm sạch của một bài, cùng thứ tự với ``Paper.entries``/``Paper.candidates``."""

    entries: tuple[PreparedRecord, ...]
    candidates: tuple[PreparedRecord, ...]


def prepare_entry(entry: Bibtex, raw_text: str | None = None, context: EntryContext | None = None) -> PreparedRecord:
    """Làm sạch một entry; ``raw_text`` bổ sung ID arXiv và năm khi trường bị thiếu.

    ``context`` (từ cây M2) cho câu trích dẫn và ngày cite; None thì để trống.
    """
    title = preprocess(entry.title, remove_stopwords=True)
    raw_text = raw_text or getattr(entry, "raw", None)
    text_fields = (entry.url, entry.journal, entry.doi, raw_text)
    return PreparedRecord(
        title=title,
        char3=frozenset(char_ngrams(title)),
        authors=tuple(author_keys(entry.authors)),
        year=entry.year if entry.year is not None else parse_year(raw_text),
        arxiv_ids=frozenset(extract_arxiv_ids(" ".join(f for f in text_fields if f))),
        context=preprocess(context.text, remove_stopwords=True) if context else "",
        context_names=capitalized_names(context.text) if context else frozenset(),
        date_bounds=parse_date_bounds(context.cite_date) if context else None,
    )


def prepare_candidate(candidate: Reference) -> PreparedRecord:
    """Làm sạch một ứng viên: tiêu đề, tác giả, năm và ngày nộp, ID arXiv chuẩn hóa."""
    title = preprocess(candidate.ref_title, remove_stopwords=True)
    return PreparedRecord(
        title=title,
        char3=frozenset(char_ngrams(title)),
        authors=tuple(author_keys(candidate.ref_authors)),
        year=parse_year(candidate.ref_submission_date),
        arxiv_id=_normalize_arxiv_id(candidate.ref_arxiv_id),
        date_bounds=parse_date_bounds(candidate.ref_submission_date),
    )


def prepare_records(
    entries: Sequence[Bibtex],
    candidates: Sequence[Reference],
    raw_texts: Sequence[str | None] | None = None,
    contexts: Sequence[EntryContext | None] | None = None,
) -> PreparedPaper:
    """Làm sạch mọi entry và ứng viên của một bài; ``raw_texts``, ``contexts`` song song với ``entries``."""
    if raw_texts is not None and len(raw_texts) != len(entries):
        raise ValueError(f"Có {len(raw_texts)} chuỗi thô nhưng {len(entries)} mục BibTeX")
    if contexts is not None and len(contexts) != len(entries):
        raise ValueError(f"Có {len(contexts)} ngữ cảnh trích dẫn nhưng {len(entries)} mục BibTeX")
    raws = raw_texts if raw_texts is not None else [None] * len(entries)
    ctxs = contexts if contexts is not None else [None] * len(entries)
    return PreparedPaper(
        entries=tuple(prepare_entry(e, raw, ctx) for e, raw, ctx in zip(entries, raws, ctxs)),
        candidates=tuple(prepare_candidate(c) for c in candidates),
    )


def prepare_paper(paper: Paper) -> PreparedPaper:
    """Làm sạch một bài từ entry, ứng viên, chuỗi thô và ngữ cảnh của nó."""
    return prepare_records(paper.entries, paper.candidates, paper.raw_texts, paper.contexts)


def _prepare_job(job: tuple[str, list[Bibtex], list[Reference], list | None, list | None]):
    aid, entries, candidates, raws, contexts = job
    return aid, prepare_records(entries, candidates, raws, contexts)


def prepare_papers(papers: Sequence[Paper], workers: int = 1) -> None:
    """Điền ``paper.prepared`` cho mọi bài, chạy song song khi ``workers > 1``."""
    jobs = [(p.arxiv_id, p.entries, p.candidates, p.raw_texts, p.contexts) for p in papers]
    by_id = {p.arxiv_id: p for p in papers}
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_prepare_job, jobs, chunksize=max(1, len(jobs) // (workers * 4))))
    else:
        results = [_prepare_job(job) for job in jobs]
    for aid, prepared in results:
        by_id[aid].prepared = prepared
    log.info("đã làm sạch %d bài", len(papers))
