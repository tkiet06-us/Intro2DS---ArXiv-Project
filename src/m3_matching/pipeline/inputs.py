"""Đầu vào của pipeline M3: bảng ``bibtex``/``references`` và nguồn ngữ cảnh trích dẫn.

Ưu tiên bảng Parquet trong ``processed_dir``; không có thì đọc file của từng bài: ``refs.bib``, ``hierarchy.json``
trong ``processed_dir`` (M2), ``metadata.json``, ``references.json`` trong ``raw_dir`` (M1).
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.common.ids import to_folder_name
from src.m3_matching.data.cite_sources import (
    CiteSources,
    load_cite_sources,
    load_cite_sources_from_dirs,
)
from src.m3_matching.data.paper_dates import DefaultDates, paper_dates_from_table
from src.m3_matching.data.papers import read_table
from src.m3_matching.data.raw_loader import load_raw_tables
from src.m3_matching.pipeline.runlog import Progress

log = logging.getLogger("m3.run")


def _read_any(base: Path, name: str) -> pd.DataFrame | None:
    """Bảng ``name`` trong ``base``: ``.parquet``, thư mục shard ``name/*.parquet``, ``.csv`` hoặc ``.jsonl``."""
    if (base / name).is_dir() and any((base / name).glob("*.parquet")):
        return pd.read_parquet(base / name)
    for ext in (".parquet", ".csv", ".jsonl"):
        if (base / f"{name}{ext}").exists():
            return read_table(base / f"{name}{ext}")
    return None


def _paper_files_dir(processed_dir: str | Path | None, ids: Sequence[str]) -> Path | None:
    """``processed_dir`` nếu chứa thư mục bài ``<id>/`` có ``refs.bib``/``hierarchy.json``; không thì ``None``."""
    if processed_dir is None:
        return None
    base = Path(processed_dir)
    for aid in ids:
        folder = base / to_folder_name(aid)
        if (folder / "refs.bib").is_file() or (folder / "hierarchy.json").is_file():
            return base
    return None


def load_tables(
    arxiv_ids: Sequence[str],
    processed_dir: str | Path | None = None,
    raw_dir: str | Path | None = None,
    every_s: float = 30.0,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """``(bibtex, references, nguồn)`` của các bài ``arxiv_ids``; ``nguồn`` là ``"parquet"`` hoặc ``"raw"``."""
    ids = list(arxiv_ids)
    if processed_dir is not None:
        base = Path(processed_dir)
        bib, ref = _read_any(base, "bibtex"), _read_any(base, "references")
        if bib is not None and ref is not None:
            keep = set(ids)
            bib = bib[bib["arxiv_id"].isin(keep)].reset_index(drop=True)
            ref = ref[ref["arxiv_id"].isin(keep)].reset_index(drop=True)
            log.info("Đọc Parquet từ %s", base)
            return bib, ref, "parquet"
        log.warning("Không thấy bibtex/references trong %s", base)
    if raw_dir is None:
        raise FileNotFoundError("không có bảng bibtex/references: truyền --processed-dir chứa Parquet "
                                "hoặc --raw-dir data/raw/papers_all")
    proc_for_raw = _paper_files_dir(processed_dir, ids)
    log.info("Đọc thô refs.bib (%s) + references.json (%s)", proc_for_raw or raw_dir, raw_dir)
    bibs, refs = [], []
    prog = Progress(len(ids), "đọc dữ liệu thô (bài)", every_s)
    chunk = 100
    for i in range(0, len(ids), chunk):
        b, r = load_raw_tables(raw_dir, ids[i:i + chunk], processed_dir=proc_for_raw, require_metadata=True)
        bibs.append(b)
        refs.append(r)
        prog.tick(len(ids[i:i + chunk]))
    bib, ref = pd.concat(bibs, ignore_index=True), pd.concat(refs, ignore_index=True)
    if bib.empty and ref.empty:  # sai thư mục: dừng ngay thay vì chạy tiếp với bảng rỗng
        raise FileNotFoundError(f"{raw_dir}: không có refs.bib/references.json của bài nào đã gán nhãn; "
                                "kiểm tra --raw-dir hoặc --processed-dir")
    return bib, ref, "raw"


def load_contexts(
    arxiv_ids: Sequence[str],
    data_source: str,
    processed_dir: str | Path | None = None,
    raw_dir: str | Path | None = None,
) -> tuple[CiteSources | None, DefaultDates | None]:
    """``(cite_sources, default_dates)`` cho ``load_papers``.

    Parquet: bảng ``papers``, ``elements``, ``hierarchy``; thô: ``metadata.json`` + ``hierarchy.json`` của
    từng bài. Thiếu nguồn thì ``(None, None)`` và các cột ngữ cảnh là NaN.
    """
    ids = sorted(arxiv_ids)
    if data_source == "parquet":
        base = Path(processed_dir)
        papers, elems, edges = (_read_any(base, n) for n in ("papers", "elements", "hierarchy"))
        if papers is None or elems is None or edges is None:
            log.warning("Thiếu bảng papers/elements/hierarchy trong %s: không có ngữ cảnh trích dẫn", base)
            return None, None
        version_dates, default_dates = paper_dates_from_table(papers, ids)
        return load_cite_sources(elems, edges, version_dates, ids), default_dates
    if raw_dir is None:
        return None, None
    return load_cite_sources_from_dirs(raw_dir, _paper_files_dir(processed_dir, ids), ids)
