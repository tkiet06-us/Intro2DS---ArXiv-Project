"""Đọc mục BibTeX và pool reference của từng bài từ thư mục ``<root>/<yymm-id>/`` (M1/M2).

Ưu tiên ``refs.bib`` của M2; chưa có thì trích lại từ nguồn TeX bằng các hàm của M2.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from src.common.ids import from_folder_name
from src.m2_parsing.bibtex import extract_bibtex, parse_bib_file
from src.m2_parsing.dedup import dedup_bibtex_versions
from src.m2_parsing.tex import resolve_paper
from src.m3_matching.paths import DEFAULT_PAPERS_DIR
from src.schemas import Bibtex, Reference

logger = logging.getLogger(__name__)

REFERENCES_NAME = "references.json"
PROCESSED_BIB_NAME = "refs.bib"


@dataclass
class PaperRecord:
    """Một bài: các mục BibTeX (sau dedup) và pool reference có arXiv ID."""

    arxiv_id: str
    entries: list[Bibtex] = field(default_factory=list)
    candidates: list[Reference] = field(default_factory=list)
    entry_source: str = "none"  # processed | raw | none


def load_candidates(paper_dir: Path, arxiv_id: str) -> list[Reference]:
    """Đọc pool ứng viên từ ``references.json`` của M1, sắp tăng dần theo ``ref_arxiv_id``."""
    path = paper_dir / REFERENCES_NAME
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    refs: list[Reference] = []
    for key in sorted(raw):
        info = raw[key] or {}
        refs.append(Reference(
            arxiv_id=arxiv_id,
            ref_arxiv_id=from_folder_name(key),
            ref_title=info.get("ref_title"),
            ref_authors=[str(a) for a in info.get("ref_authors") or []],
            ref_submission_date=info.get("ref_submission_date"),
            ref_s2_id=info.get("ref_s2_id"),
        ))
    return refs


def _to_bibtex(arxiv_id: str, entry: dict) -> Bibtex:
    """Đổi dict entry của M2 thành ``Bibtex``, bỏ các khóa ngoài schema."""
    allowed = set(Bibtex.model_fields) - {"arxiv_id"}
    data = {k: v for k, v in entry.items() if k in allowed}
    data["authors"] = [str(a) for a in data.get("authors") or []]
    return Bibtex(arxiv_id=arxiv_id, **data)


def _version_dirs(paper_dir: Path) -> list[tuple[int, Path]]:
    found = []
    for path in paper_dir.glob("v*"):
        if path.is_dir() and path.name[1:].isdigit():
            found.append((int(path.name[1:]), path))
    return sorted(found)


def extract_entries_from_raw(paper_dir: Path) -> list[dict]:
    """Trích mục BibTeX từ nguồn TeX thô của mọi version rồi khử trùng như M2."""
    by_version: dict[int, list[dict]] = {}
    for version, vdir in _version_dirs(paper_dir):
        latex = resolve_paper(vdir)
        # Trích trên nội dung đã ghép, TRƯỚC cleanup, giống run_m2.
        by_version[version] = extract_bibtex(latex, vdir) if latex else []
    entries, _ = dedup_bibtex_versions(by_version)
    return entries


def load_paper(
    paper_dir: Path, processed_root: Path | None = None
) -> PaperRecord:
    """Đọc một bài: pool từ M1, mục BibTeX từ M2 (``refs.bib``) hoặc trích lại từ TeX thô."""
    arxiv_id = from_folder_name(paper_dir.name)
    record = PaperRecord(arxiv_id=arxiv_id, candidates=load_candidates(paper_dir, arxiv_id))
    processed_bib = processed_root / paper_dir.name / PROCESSED_BIB_NAME if processed_root else None
    try:
        if processed_bib is not None and processed_bib.is_file():
            raw_entries = parse_bib_file(processed_bib)
            record.entry_source = "processed"
        else:
            raw_entries = extract_entries_from_raw(paper_dir)
            record.entry_source = "raw"
        seen: set[str] = set()
        for entry in raw_entries:
            key = str(entry.get("citation_key", "")).strip()
            if not key or key in seen:
                continue
            seen.add(key)
            record.entries.append(_to_bibtex(arxiv_id, entry))
    except Exception:  # một bài lỗi không làm dừng cả dải
        logger.exception("Không đọc được mục BibTeX của %s", arxiv_id)
        record.entries = []
        record.entry_source = "none"
    return record


def iter_paper_dirs(raw_root: Path, ids: set[str] | None = None) -> list[Path]:
    """Liệt kê thư mục bài trong ``raw_root`` (có ``references.json``), lọc theo ``ids`` nếu có."""
    dirs = []
    for path in sorted(raw_root.iterdir()):
        if not path.is_dir() or not (path / REFERENCES_NAME).is_file():
            continue
        if ids is not None and from_folder_name(path.name) not in ids:
            continue
        dirs.append(path)
    return dirs


__all__ = [
    "DEFAULT_PAPERS_DIR", "PaperRecord", "extract_entries_from_raw", "iter_paper_dirs", "load_candidates", "load_paper",
]
