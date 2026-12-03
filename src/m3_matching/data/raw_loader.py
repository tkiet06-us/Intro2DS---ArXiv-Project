"""Đọc dữ liệu M1/M2 từ ``raw_dir`` (``metadata.json``, ``references.json``) và ``processed_dir`` (``refs.bib``, ``hierarchy.json``).

Dùng khi chưa có bảng Parquet; kết quả đưa thẳng vào ``papers.load_papers``.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Iterable

import bibtexparser
import pandas as pd
from bibtexparser.bparser import BibTexParser

from src.common.ids import from_folder_name, to_folder_name
from src.m2_parsing.dedup import _infer_kind
from src.m3_matching.modeling.features.citation import DEFAULT_CITE_KINDS, CiteSource, build_cite_sources

log = logging.getLogger(__name__)

BIBTEX_COLUMNS = ["arxiv_id", "citation_key", "entry_type", "title", "authors", "year",
                  "doi", "journal", "url", "raw_text"]
REFERENCE_COLUMNS = ["arxiv_id", "ref_arxiv_id", "ref_title", "ref_authors",
                     "ref_submission_date", "ref_s2_id"]
# Hai bảng M2 dùng để dựng ngữ cảnh trích dẫn (xem tài liệu Milestone 2).
ELEMENT_COLUMNS = ["element_id", "arxiv_id", "kind", "content"]
HIERARCHY_COLUMNS = ["arxiv_id", "version", "element_id", "parent_id"]
# Trường BibTeX có thể chứa ID arXiv (eprint = {2306.01708}...). Gộp vào cột raw_text để
# features.extract_arxiv_ids quét được, vì schema Bibtex không có các trường này.
_ID_FIELDS = ("eprint", "archiveprefix", "note", "howpublished")
_YEAR = re.compile(r"(1[89]\d{2}|20\d{2})")
_AND = re.compile(r"\s+and\s+")


def _authors(raw: str | None) -> list[str]:
    """``"A and B and C"`` -> ``["A", "B", "C"]``."""
    if not raw:
        return []
    return [a.strip().strip("{}").strip() for a in _AND.split(raw.replace("\n", " ")) if a.strip()]


def _year(raw: str | None) -> int | None:
    match = _YEAR.search(raw or "")
    return int(match.group(1)) if match else None


def _read_bib(path: Path, arxiv_id: str) -> list[dict]:
    parser = BibTexParser(common_strings=True)
    parser.ignore_nonstandard_types = False
    db = bibtexparser.loads(path.read_text(encoding="utf-8", errors="replace"), parser=parser)
    rows = []
    for e in db.entries:
        raw = " ".join(str(e[k]) for k in _ID_FIELDS if e.get(k))
        rows.append(dict(
            arxiv_id=arxiv_id, citation_key=e.get("ID"), entry_type=e.get("ENTRYTYPE", "misc"),
            title=e.get("title"), authors=_authors(e.get("author")), year=_year(e.get("year")),
            doi=e.get("doi"), journal=e.get("journal") or e.get("booktitle"), url=e.get("url"),
            raw_text=raw or None,
        ))
    return rows


def _read_references(path: Path, arxiv_id: str) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [dict(
        arxiv_id=arxiv_id, ref_arxiv_id=from_folder_name(key),  # "2403-13187" -> "2403.13187"
        ref_title=r.get("ref_title"), ref_authors=r.get("ref_authors") or [],
        ref_submission_date=r.get("ref_submission_date"), ref_s2_id=r.get("ref_s2_id"),
    ) for key, r in data.items()]


def load_raw_tables(
    raw_dir: str | Path,
    arxiv_ids: Iterable[str],
    processed_dir: str | Path | None = None,
    *,
    require_metadata: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc ``refs.bib`` (từ ``processed_dir``) và ``references.json`` (từ ``raw_dir``) thành ``(bibtex_df, references_df)``.

    Nếu ``processed_dir`` là ``None``, tìm ``refs.bib`` ngay trong ``raw_dir`` (tương thích cấu trúc cũ).
    Khi ``require_metadata=True``, bài thiếu ``metadata.json`` trong ``raw_dir`` sẽ bị bỏ qua.
    """
    raw_root = Path(raw_dir)
    proc_root = Path(processed_dir) if processed_dir is not None else raw_root
    bib_rows: list[dict] = []
    ref_rows: list[dict] = []
    for aid in arxiv_ids:
        folder_name = to_folder_name(aid)
        raw_folder = raw_root / folder_name
        proc_folder = proc_root / folder_name
        if require_metadata and not (raw_folder / "metadata.json").is_file():
            log.warning("bài %s thiếu metadata.json trong %s: bỏ qua", aid, raw_folder)
            continue
        if (proc_folder / "refs.bib").is_file():
            bib_rows += _read_bib(proc_folder / "refs.bib", aid)
        if (raw_folder / "references.json").is_file():
            ref_rows += _read_references(raw_folder / "references.json", aid)
    bib = pd.DataFrame(bib_rows, columns=BIBTEX_COLUMNS)
    bib["year"] = bib["year"].astype("Int64")
    return bib, pd.DataFrame(ref_rows, columns=REFERENCE_COLUMNS)


def iter_metadata_ids(raw_dir: str | Path) -> list[str]:
    """Liệt kê arXiv ID của mọi thư mục bài có ``metadata.json`` hợp lệ trong ``raw_dir``."""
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


def load_paper_dates(
    raw_dir: str | Path,
    arxiv_ids: Iterable[str] | None = None,
) -> tuple[dict[tuple[str, int], str | None], dict[str, str | None]]:
    """Đọc ``metadata.json`` trong ``raw_dir`` thành ``(version_dates, default_dates)``.

    Chỉ giữ các bài có ``metadata.json`` hợp lệ; bài thiếu ``metadata.json`` bị bỏ qua.
    ``version_dates``: ``(arxiv_id, version) -> ngày ISO`` (v1 từ ``submission_date``, v2.. từ ``revised_dates``).
    ``default_dates``: ``arxiv_id -> ngày v1`` (hoặc ngày sửa sớm nhất nếu thiếu ``submission_date``).
    """
    raw_root = Path(raw_dir)
    target_ids = list(arxiv_ids) if arxiv_ids is not None else iter_metadata_ids(raw_root)
    version_dates: dict[tuple[str, int], str | None] = {}
    default_dates: dict[str, str | None] = {}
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
        v1_date = meta.get("submission_date")
        revised = [d for d in (meta.get("revised_dates") or []) if d]
        if v1_date:
            version_dates[(aid, 1)] = v1_date
        for idx, rev_date in enumerate(meta.get("revised_dates") or [], start=2):
            if rev_date:
                version_dates[(aid, idx)] = rev_date
        default_dates[aid] = v1_date or (revised[0] if revised else None)
    return version_dates, default_dates


def _parse_hierarchy_json(
    path: Path,
    dates: Mapping[int, str | None],
    kinds: tuple[str, ...],
) -> list[CiteSource]:
    """Đọc một file ``hierarchy.json`` M2 thành danh sách :class:`CiteSource`."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    raw_elems = doc.get("elements") or {}
    elems: dict[str, tuple[str, str | None]] = {}
    for eid, val in raw_elems.items():
        if isinstance(val, Mapping):
            content = val.get("content")
            kind = str(val.get("kind") or _infer_kind(eid, content or "").value)
        else:
            content = val
            kind = _infer_kind(eid, content or "").value
        elems[eid] = (kind, content)
    triples: list[tuple[int, str, str]] = []
    for ver_key, edges in (doc.get("hierarchy") or {}).items():
        ver_str = str(ver_key).lstrip("vV")
        if not ver_str.isdigit() or not isinstance(edges, Mapping):
            continue
        ver = int(ver_str)
        for eid, pid in edges.items():
            triples.append((ver, eid, pid))
    return build_cite_sources(elems, triples, dates, kinds=kinds)


def load_hierarchy_cite_sources(
    processed_dir: str | Path,
    version_dates: Mapping[tuple[str, int], str | None],
    arxiv_ids: Iterable[str],
    *,
    kinds: tuple[str, ...] = DEFAULT_CITE_KINDS,
) -> dict[str, list[CiteSource]]:
    """Đọc ``hierarchy.json`` từ ``processed_dir`` thành ``{arxiv_id: [CiteSource, ...]}``.

    Bài ``empty_record`` không có ``hierarchy.json`` vẫn hợp lệ và trả về danh sách rỗng.
    """
    proc_root = Path(processed_dir)
    dates_by_paper: dict[str, dict[int, str | None]] = {}
    for (aid, version), date in version_dates.items():
        dates_by_paper.setdefault(aid, {})[int(version)] = date
    sources: dict[str, list[CiteSource]] = {}
    for aid in arxiv_ids:
        hier_path = proc_root / to_folder_name(aid) / "hierarchy.json"
        if not hier_path.is_file():
            sources[aid] = []
            continue
        try:
            sources[aid] = _parse_hierarchy_json(hier_path, dates_by_paper.get(aid, {}), kinds)
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("bài %s: lỗi đọc %s (%s): coi ngữ cảnh rỗng", aid, hier_path, exc)
            sources[aid] = []
    return sources


def load_cite_sources_from_dirs(
    raw_dir: str | Path,
    processed_dir: str | Path | None = None,
    arxiv_ids: Iterable[str] | None = None,
    *,
    kinds: tuple[str, ...] = DEFAULT_CITE_KINDS,
) -> tuple[dict[str, list[CiteSource]], dict[str, str | None]]:
    """Đọc ngày từ ``raw_dir/*/metadata.json`` và cây trích dẫn từ ``processed_dir/*/hierarchy.json``."""
    proc_dir = processed_dir if processed_dir is not None else raw_dir
    version_dates, default_dates = load_paper_dates(raw_dir, arxiv_ids)
    sources = load_hierarchy_cite_sources(proc_dir, version_dates, default_dates, kinds=kinds)
    return sources, default_dates


def _as_frame(table: pd.DataFrame | str | Path, columns: list[str], arxiv_ids: set[str] | None) -> pd.DataFrame:
    """DataFrame có sẵn, hoặc đường dẫn tới file/thư mục Parquet (chỉ đọc các cột cần và các bài được hỏi)."""
    if isinstance(table, pd.DataFrame):
        df = table[columns]
    else:
        filters = [("arxiv_id", "in", sorted(arxiv_ids))] if arxiv_ids else None
        df = pd.read_parquet(table, columns=columns, filters=filters)
    return df[df["arxiv_id"].isin(arxiv_ids)] if arxiv_ids else df


def load_cite_sources(
    elements: pd.DataFrame | str | Path,
    hierarchy: pd.DataFrame | str | Path,
    version_dates: Mapping[tuple[str, int], str | None],
    arxiv_ids: Iterable[str] | None = None,
    *,
    kinds: tuple[str, ...] = DEFAULT_CITE_KINDS,
) -> dict[str, list[CiteSource]]:
    """Đọc bảng ``elements`` và ``hierarchy`` của M2 thành ``{arxiv_id: [CiteSource, ...]}``.

    ``version_dates``: ``(arxiv_id, version) -> ngày ISO``, lấy từ bảng papers của M1 (ngày nộp từng version).
    Bài không có element nào cite được vẫn có mặt trong kết quả với danh sách rỗng, để phân biệt với bài
    chưa nạp. Dùng kết quả với ``build_entry_contexts(keys, sources[aid], default_date=<ngày v1>)``.
    """
    wanted = set(arxiv_ids) if arxiv_ids is not None else None
    elems = _as_frame(elements, ELEMENT_COLUMNS, wanted)
    edges = _as_frame(hierarchy, HIERARCHY_COLUMNS, wanted)

    elems_by_paper = {
        aid: {r.element_id: (r.kind, r.content) for r in g.itertuples(index=False)}
        for aid, g in elems.groupby("arxiv_id", sort=False)
    }
    dates_by_paper: dict[str, dict[int, str | None]] = {}
    for (aid, version), date in version_dates.items():
        dates_by_paper.setdefault(aid, {})[int(version)] = date
    sources: dict[str, list[CiteSource]] = {}
    for aid, g in edges.groupby("arxiv_id", sort=False):
        dates = dates_by_paper.get(aid, {})
        triples = zip(g["version"], g["element_id"], g["parent_id"])
        sources[aid] = build_cite_sources(elems_by_paper.get(aid, {}), triples, dates, kinds=kinds)
    for aid in wanted or ():
        if aid not in sources:
            log.warning("bài %s không có cạnh hierarchy nào: ngữ cảnh trích dẫn sẽ rỗng", aid)
            sources[aid] = []
    return sources