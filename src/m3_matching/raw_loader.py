"""P4-01 (Owner: Kiệt) – Đọc dữ liệu thô của từng bài thành 2 DataFrame cho ``train.load_papers``.

Dùng khi CHƯA xuất ``bibtex.parquet`` / ``references.parquet``: đọc thẳng
``data/raw/papers_all/<id>/refs.bib`` (entry BibTeX, M2) và ``references.json`` (reference
arXiv, M1) của các bài có file nhãn trong ``data/labels``. Không ghi file nào.

Dùng::

    from src.m3_matching import train as T
    from src.m3_matching.raw_loader import load_raw_tables
    split, label_files = T.load_labels("data/labels")
    split = {a: v for a, v in split.items() if a in label_files}   # chỉ bài đã có file nhãn
    bib, ref = load_raw_tables("data/raw/papers_all", list(split))
    papers = T.load_papers(bib, ref, split, label_files)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import bibtexparser
import pandas as pd
from bibtexparser.bparser import BibTexParser

from src.common.ids import from_folder_name, to_folder_name

BIBTEX_COLUMNS = ["arxiv_id", "citation_key", "entry_type", "title", "authors", "year",
                  "doi", "journal", "url", "raw_text"]
REFERENCE_COLUMNS = ["arxiv_id", "ref_arxiv_id", "ref_title", "ref_authors",
                     "ref_submission_date", "ref_s2_id"]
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


def load_raw_tables(raw_dir: str | Path, arxiv_ids: Iterable[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc ``refs.bib`` và ``references.json`` của các bài thành ``(bibtex_df, references_df)``.

    Args:
        raw_dir: Thư mục chứa các thư mục bài (``data/raw/papers_all``).
        arxiv_ids: ID dạng chuẩn (``2410.13025``) của các bài cần đọc.

    Returns:
        Hai DataFrame đúng tên cột ``train.load_papers`` cần. Bài thiếu file nào thì phần đó rỗng
        (``check_labels`` sẽ báo nếu nhãn trỏ tới entry hoặc reference không tồn tại).
    """
    raw_dir = Path(raw_dir)
    bib_rows: list[dict] = []
    ref_rows: list[dict] = []
    for aid in arxiv_ids:
        folder = raw_dir / to_folder_name(aid)
        if (folder / "refs.bib").exists():
            bib_rows += _read_bib(folder / "refs.bib", aid)
        if (folder / "references.json").exists():
            ref_rows += _read_references(folder / "references.json", aid)
    bib = pd.DataFrame(bib_rows, columns=BIBTEX_COLUMNS)
    bib["year"] = bib["year"].astype("Int64")
    return bib, pd.DataFrame(ref_rows, columns=REFERENCE_COLUMNS)
