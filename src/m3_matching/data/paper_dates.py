"""Ngày nộp từng version của bài: v1 từ ``submission_date``, v2.. từ ``revised_dates``.

Hai nguồn cho cùng kết quả ``(version_dates, default_dates)``: ``metadata.json`` của từng bài hoặc bảng
Parquet ``papers``.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from src.common.ids import from_folder_name, to_folder_name

log = logging.getLogger(__name__)

#: ``(arxiv_id, version) -> ngày ISO``.
VersionDates = dict[tuple[str, int], str | None]
#: ``arxiv_id -> ngày v1`` (hoặc ngày sửa sớm nhất khi thiếu ``submission_date``).
DefaultDates = dict[str, str | None]


def iter_metadata_ids(raw_dir: str | Path) -> list[str]:
    """arXiv ID của mọi thư mục bài có ``metadata.json`` trong ``raw_dir``."""
    raw_root = Path(raw_dir)
    if not raw_root.is_dir():
        return []
    ids: list[str] = []
    for path in sorted(raw_root.iterdir()):
        if not path.is_dir() or not (path / "metadata.json").is_file():
            continue
        try:
            ids.append(from_folder_name(path.name))
        except ValueError:
            log.warning("bỏ qua thư mục tên không hợp lệ: %s", path.name)
    return ids


def _add_dates(aid: str, v1_date: str | None, revised_dates: Iterable[str | None] | None,
               version_dates: VersionDates, default_dates: DefaultDates) -> None:
    """Ghi ngày các version của một bài vào hai dict kết quả."""
    revised = list(revised_dates) if revised_dates is not None else []
    if v1_date:
        version_dates[(aid, 1)] = v1_date
    for idx, rev_date in enumerate(revised, start=2):
        if rev_date:
            version_dates[(aid, idx)] = rev_date
    default_dates[aid] = v1_date or next((d for d in revised if d), None)


def load_paper_dates(raw_dir: str | Path,
                     arxiv_ids: Iterable[str] | None = None) -> tuple[VersionDates, DefaultDates]:
    """Đọc ``metadata.json`` của từng bài; bài thiếu hoặc lỗi file bị bỏ qua (có cảnh báo)."""
    raw_root = Path(raw_dir)
    target_ids = list(arxiv_ids) if arxiv_ids is not None else iter_metadata_ids(raw_root)
    version_dates: VersionDates = {}
    default_dates: DefaultDates = {}
    for aid in target_ids:
        meta_path = raw_root / to_folder_name(aid) / "metadata.json"
        if not meta_path.is_file():
            log.warning("bài %s thiếu metadata.json trong %s: bỏ qua", aid, raw_root)
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("bài %s: lỗi đọc %s (%s): bỏ qua", aid, meta_path, exc)
            continue
        _add_dates(aid, meta.get("submission_date"), meta.get("revised_dates"), version_dates, default_dates)
    return version_dates, default_dates


def _text_or_none(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def paper_dates_from_table(papers: pd.DataFrame,
                           arxiv_ids: Iterable[str] | None = None) -> tuple[VersionDates, DefaultDates]:
    """Như :func:`load_paper_dates` nhưng đọc từ bảng ``papers``."""
    wanted = set(arxiv_ids) if arxiv_ids is not None else None
    version_dates: VersionDates = {}
    default_dates: DefaultDates = {}
    for row in papers[["arxiv_id", "submission_date", "revised_dates"]].itertuples(index=False):
        if wanted is not None and row.arxiv_id not in wanted:
            continue
        revised = row.revised_dates if row.revised_dates is not None else []
        _add_dates(row.arxiv_id, _text_or_none(row.submission_date), [_text_or_none(d) for d in revised],
                   version_dates, default_dates)
    return version_dates, default_dates


def dates_by_paper(version_dates: Mapping[tuple[str, int], str | None]) -> dict[str, dict[int, str | None]]:
    """``(arxiv_id, version) -> ngày`` thành ``arxiv_id -> {version: ngày}``."""
    out: dict[str, dict[int, str | None]] = {}
    for (aid, version), date in version_dates.items():
        out.setdefault(aid, {})[int(version)] = date
    return out
