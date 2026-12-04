"""Nguồn ngữ cảnh trích dẫn (:class:`CiteSource`) của từng bài, đọc từ cây phân cấp M2.

Hai nguồn: ``hierarchy.json`` của từng bài, hoặc hai bảng Parquet ``elements`` + ``hierarchy``.
Bài không có cây vẫn có mặt trong kết quả với danh sách rỗng.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from src.common.ids import to_folder_name
from src.m2_parsing.dedup.fulltext import _infer_kind
from src.m3_matching.data.paper_dates import (
    DefaultDates,
    dates_by_paper,
    load_paper_dates,
)
from src.m3_matching.modeling.features.citation import (
    DEFAULT_CITE_KINDS,
    CiteSource,
    build_cite_sources,
)

log = logging.getLogger(__name__)

ELEMENT_COLUMNS = ["element_id", "arxiv_id", "kind", "content"]
HIERARCHY_COLUMNS = ["arxiv_id", "version", "element_id", "parent_id"]

CiteSources = dict[str, list[CiteSource]]


def _element(eid: str, val: object) -> tuple[str, str | None]:
    """``(kind, content)`` của một element; file cũ chỉ ghi content thì suy kind từ id/nội dung."""
    if isinstance(val, Mapping):
        content = val.get("content")
        return str(val.get("kind") or _infer_kind(eid, content or "").value), content
    return _infer_kind(eid, val or "").value, val


def _parse_hierarchy_json(path: Path, dates: Mapping[int, str | None], kinds: tuple[str, ...]) -> list[CiteSource]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    elems = {eid: _element(eid, val) for eid, val in (doc.get("elements") or {}).items()}
    triples: list[tuple[int, str, str]] = []
    for ver_key, edges in (doc.get("hierarchy") or {}).items():
        ver_str = str(ver_key).lstrip("vV")
        if not ver_str.isdigit() or not isinstance(edges, Mapping):
            continue
        triples += [(int(ver_str), eid, pid) for eid, pid in edges.items()]
    return build_cite_sources(elems, triples, dates, kinds=kinds)


def load_hierarchy_cite_sources(
    processed_dir: str | Path,
    version_dates: Mapping[tuple[str, int], str | None],
    arxiv_ids: Iterable[str],
    *,
    kinds: tuple[str, ...] = DEFAULT_CITE_KINDS,
) -> CiteSources:
    """Đọc ``<processed_dir>/<id>/hierarchy.json``; thiếu file hoặc lỗi đọc thì ngữ cảnh rỗng."""
    proc_root = Path(processed_dir)
    dates = dates_by_paper(version_dates)
    sources: CiteSources = {}
    for aid in arxiv_ids:
        hier_path = proc_root / to_folder_name(aid) / "hierarchy.json"
        sources[aid] = []
        if not hier_path.is_file():
            continue
        try:
            sources[aid] = _parse_hierarchy_json(hier_path, dates.get(aid, {}), kinds)
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("bài %s: lỗi đọc %s (%s): coi ngữ cảnh rỗng", aid, hier_path, exc)
    return sources


def load_cite_sources_from_dirs(
    raw_dir: str | Path,
    processed_dir: str | Path | None = None,
    arxiv_ids: Iterable[str] | None = None,
    *,
    kinds: tuple[str, ...] = DEFAULT_CITE_KINDS,
) -> tuple[CiteSources, DefaultDates]:
    """Ngày từ ``raw_dir/<id>/metadata.json``, cây từ ``processed_dir/<id>/hierarchy.json``.

    Chỉ các bài có ``metadata.json`` được đọc cây.
    """
    version_dates, default_dates = load_paper_dates(raw_dir, arxiv_ids)
    with_metadata = list(default_dates)
    proc_dir = processed_dir if processed_dir is not None else raw_dir
    return load_hierarchy_cite_sources(proc_dir, version_dates, with_metadata, kinds=kinds), default_dates


def _as_frame(table: pd.DataFrame | str | Path, columns: list[str], arxiv_ids: set[str] | None) -> pd.DataFrame:
    """DataFrame có sẵn hoặc đường dẫn Parquet (chỉ đọc các cột và các bài cần)."""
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
) -> CiteSources:
    """Đọc hai bảng ``elements`` và ``hierarchy`` thành ``{arxiv_id: [CiteSource, ...]}``."""
    wanted = set(arxiv_ids) if arxiv_ids is not None else None
    elems = _as_frame(elements, ELEMENT_COLUMNS, wanted)
    edges = _as_frame(hierarchy, HIERARCHY_COLUMNS, wanted)
    elems_by_paper = {
        aid: {r.element_id: (r.kind, r.content) for r in g.itertuples(index=False)}
        for aid, g in elems.groupby("arxiv_id", sort=False)
    }
    dates = dates_by_paper(version_dates)
    sources: CiteSources = {}
    for aid, g in edges.groupby("arxiv_id", sort=False):
        triples = zip(g["version"], g["element_id"], g["parent_id"])
        sources[aid] = build_cite_sources(elems_by_paper.get(aid, {}), triples, dates.get(aid, {}), kinds=kinds)
    for aid in wanted or ():
        if aid not in sources:
            log.warning("bài %s không có cạnh hierarchy nào: ngữ cảnh trích dẫn sẽ rỗng", aid)
            sources[aid] = []
    return sources
