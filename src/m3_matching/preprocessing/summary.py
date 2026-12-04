"""Thống kê độ đầy đủ của dữ liệu sau làm sạch, theo tập và theo phía (entry / ứng viên)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import pandas as pd

from src.m3_matching.preprocessing.prepare import PreparedRecord, prepare_paper

if TYPE_CHECKING:
    from src.m3_matching.data.papers import Paper

#: Trường được đếm ở mỗi phía: tên cột -> điều kiện "có dữ liệu".
_ENTRY_FIELDS: dict[str, Callable[[PreparedRecord], bool]] = {
    "title": lambda r: bool(r.title),
    "authors": lambda r: bool(r.authors),
    "year": lambda r: r.year is not None,
    "arxiv_id": lambda r: bool(r.arxiv_ids),
    "context": lambda r: bool(r.context),
    "date": lambda r: r.date_bounds is not None,
}
_CANDIDATE_FIELDS: dict[str, Callable[[PreparedRecord], bool]] = {
    "title": lambda r: bool(r.title),
    "authors": lambda r: bool(r.authors),
    "year": lambda r: r.year is not None,
    "arxiv_id": lambda r: bool(r.arxiv_id),
    "date": lambda r: r.date_bounds is not None,
}
_PARTITIONS = ("train", "valid", "test")


def preprocess_stats(papers: Sequence[Paper]) -> pd.DataFrame:
    """Tỉ lệ entry / ứng viên còn dữ liệu ở từng trường sau làm sạch, tách theo Train/Valid/Test.

    Trường không áp dụng cho một phía (``context`` của ứng viên) để trống.
    """
    rows = []
    for part in _PARTITIONS:
        group = [p for p in papers if p.partition == part]
        prepared = [p.prepared or prepare_paper(p) for p in group]
        for side, fields, records in (
            ("entry", _ENTRY_FIELDS, [r for pp in prepared for r in pp.entries]),
            ("candidate", _CANDIDATE_FIELDS, [r for pp in prepared for r in pp.candidates]),
        ):
            row = {"partition": part, "side": side, "n_papers": len(group), "n": len(records)}
            for name, has in fields.items():
                row[f"has_{name}"] = sum(map(has, records)) / len(records) if records else float("nan")
            rows.append(row)
    cols = ["partition", "side", "n_papers", "n"] + [f"has_{n}" for n in _ENTRY_FIELDS]
    return pd.DataFrame(rows).reindex(columns=cols)
