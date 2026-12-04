"""Đọc bảng ``bibtex``/``references`` từ file của từng bài khi chưa có Parquet.

``refs.bib`` (M2) nằm trong ``processed_dir``, ``references.json`` và ``metadata.json`` (M1) trong ``raw_dir``.
Ngày version và ngữ cảnh trích dẫn ở ``paper_dates`` và ``cite_sources`` (tái xuất ở đây).
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path

import bibtexparser
import pandas as pd
from bibtexparser.bparser import BibTexParser

from src.common.ids import from_folder_name, to_folder_name
from src.m3_matching.data.cite_sources import (  # noqa: F401  (tái xuất)
    ELEMENT_COLUMNS,
    HIERARCHY_COLUMNS,
    load_cite_sources,
    load_cite_sources_from_dirs,
    load_hierarchy_cite_sources,
)
from src.m3_matching.data.paper_dates import (  # noqa: F401  (tái xuất)
    iter_metadata_ids,
    load_paper_dates,
    paper_dates_from_table,
)

log = logging.getLogger(__name__)

BIBTEX_COLUMNS = ["arxiv_id", "citation_key", "entry_type", "title", "authors", "year",
                  "doi", "journal", "url", "raw_text"]
REFERENCE_COLUMNS = ["arxiv_id", "ref_arxiv_id", "ref_title", "ref_authors",
                     "ref_submission_date", "ref_s2_id"]
# Trường BibTeX có thể chứa ID arXiv (eprint = {2306.01708}...): gộp vào cột raw_text để dò ID.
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


# Header một entry: ``@type{key,`` hoặc ``@type{key}`` (key có thể chứa khoảng trắng, entry có thể rỗng).
_BIB_HEADER = re.compile(r"^[ \t]*@(?P<type>\w+)[ \t]*[{(][ \t]*(?P<key>[^,{}()\n]*?)[ \t]*(?=[,})\n])", re.MULTILINE)
_NON_ENTRY_TYPES = {"string", "preamble", "comment"}
_KEY_PLACEHOLDER = "m3placeholderkey"


def _parse_bib_text(text: str) -> list[dict]:
    parser = BibTexParser(common_strings=True)
    parser.ignore_nonstandard_types = False
    return bibtexparser.loads(text, parser=parser).entries


def _bib_blocks(text: str) -> list[tuple[str, str, str]]:
    """``(entry_type, key, khối văn bản)`` của mọi entry theo thứ tự trong file (key đầu tiên nếu trùng)."""
    heads = [m for m in _BIB_HEADER.finditer(text) if m.group("type").lower() not in _NON_ENTRY_TYPES]
    blocks, seen = [], set()
    for m, nxt in zip(heads, [*heads[1:], None]):
        key = m.group("key").strip()
        if key and key not in seen:
            seen.add(key)
            blocks.append((m.group("type").lower(), key, text[m.start():nxt.start() if nxt else len(text)]))
    return blocks


def _parse_block(entry_type: str, key: str, block: str) -> dict:
    """Đọc lại riêng một entry parser bỏ sót (key có khoảng trắng); rỗng thì chỉ còn key và loại."""
    head = _BIB_HEADER.match(block)
    fixed = block[:head.start("key")] + _KEY_PLACEHOLDER + block[head.end("key"):] if head else block
    entries = _parse_bib_text(fixed)
    entry = dict(entries[0]) if entries else {"ENTRYTYPE": entry_type}
    entry["ID"] = key
    return entry


def _bib_row(entry: dict, arxiv_id: str) -> dict:
    raw = " ".join(str(entry[k]) for k in _ID_FIELDS if entry.get(k))
    return dict(
        arxiv_id=arxiv_id, citation_key=entry.get("ID"), entry_type=entry.get("ENTRYTYPE", "misc"),
        title=entry.get("title"), authors=_authors(entry.get("author")), year=_year(entry.get("year")),
        doi=entry.get("doi"), journal=entry.get("journal") or entry.get("booktitle"), url=entry.get("url"),
        raw_text=raw or None,
    )


def _read_bib(path: Path, arxiv_id: str) -> list[dict]:
    """Mỗi key trong ``refs.bib`` đúng một dòng, kể cả entry rỗng (``@misc{supp,}``) hay key có khoảng trắng."""
    text = path.read_text(encoding="utf-8", errors="replace")
    parsed: dict[str, dict] = {}
    for e in _parse_bib_text(text):
        parsed.setdefault(e.get("ID"), e)
    entries = [parsed.pop(key, None) or _parse_block(etype, key, block) for etype, key, block in _bib_blocks(text)]
    entries += parsed.values()  # entry parser đọc được nhưng không khớp header nào
    recovered = sum(1 for e in entries if not any(v for k, v in e.items() if k not in ("ID", "ENTRYTYPE")))
    if recovered:
        log.info("bài %s: %d entry rỗng trong %s vẫn được giữ", arxiv_id, recovered, path.name)
    return [_bib_row(e, arxiv_id) for e in entries]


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
    """``(bibtex_df, references_df)`` của các bài ``arxiv_ids``.

    ``processed_dir=None``: ``refs.bib`` nằm ngay trong ``raw_dir``. ``require_metadata``: bỏ bài thiếu
    ``metadata.json``.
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
