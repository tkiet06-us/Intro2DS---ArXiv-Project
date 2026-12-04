"""Điều phối trích xuất BibTeX (``.tex``/``.bib``/``.bbl``) và ghi file ``refs.bib`` chuẩn hóa."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from src.common.utils_io import atomic_write_text
from src.m2_parsing.bibtex.bibfile import (
    extract_cited_keys,
    find_bbl_files,
    find_bib_files,
    parse_bbl_file,
    parse_bib_file,
)
from src.m2_parsing.bibtex.bibitem import extract_bibitems
from src.m2_parsing.dedup.normalize import as_text
from src.m2_parsing.tex.syntax import read_tex_file

logger = logging.getLogger(__name__)


def _deduplicate_entries(entries: list[dict]) -> list[dict]:
    """Loại bỏ các entry trùng ``citation_key`` (không phân biệt hoa/thường), giữ lần đầu."""
    seen_keys: set[str] = set()
    unique_entries: list[dict] = []
    for entry in entries:
        key = entry.get("citation_key")
        if key:
            key_lower = key.casefold()
            if key_lower not in seen_keys:
                seen_keys.add(key_lower)
                unique_entries.append(entry)
    return unique_entries


def extract_bibtex(latex: str, version_dir: str | Path | None = None) -> list[dict]:
    """Trích xuất BibTeX từ ``\\bibitem`` trong ``.tex``, file ``.bib``, hoặc fallback sang ``.bbl``."""
    entries = extract_bibitems(latex)
    if version_dir is None:
        return _deduplicate_entries(entries)

    vdir = Path(version_dir)
    cited_keys = extract_cited_keys(latex) if latex else None
    filter_keys = cited_keys if (cited_keys and "*" not in cited_keys) else None
    for bib_path in find_bib_files(latex, vdir):
        entries.extend(parse_bib_file(bib_path, filter_keys=filter_keys))

    if not entries and vdir.is_dir():
        for bbl_path in find_bbl_files(vdir):
            entries.extend(parse_bbl_file(bbl_path))

    if not entries and vdir.is_dir():
        tex_files = (
            path for path in vdir.rglob("*") if path.suffix.lower() == ".tex" and path.is_file()
        )
        for tex_path in sorted(tex_files):
            try:
                content = read_tex_file(tex_path)
                if r"\bibitem" in content:
                    found = extract_bibitems(content)
                    if found:
                        entries.extend(found)
                        break
            except OSError as exc:
                logger.debug("%s: lỗi đọc file fallback %s: %s", vdir, tex_path, exc)

    return _deduplicate_entries(entries)


def convert_bbl_to_bib(
    version_dir: str | Path,
    out_bib_path: str | Path | None = None,
) -> list[dict]:
    """Convert toàn bộ file ``.bbl`` trong ``version_dir`` sang danh sách entry (và ghi ra nếu có)."""
    vdir = Path(version_dir)
    entries: list[dict] = []
    for bbl_path in find_bbl_files(vdir):
        entries.extend(parse_bbl_file(bbl_path))

    entries = _deduplicate_entries(entries)
    if not entries:
        return []

    if out_bib_path is not None:
        write_bibtex(entries, Path(out_bib_path))

    return entries


def _escape_bib_value(value: object) -> str:
    return re.sub(r"(?<!\\)%", r"\\%", str(value)).replace("{", "").replace("}", "")


def format_bibtex_entry(entry: dict, fallback_key: str = "cite1") -> str:
    """Dựng chuỗi một entry BibTeX từ dict đã chuẩn hóa."""
    key = as_text(entry.get("citation_key")) or fallback_key
    entry_type = as_text(entry.get("entry_type")) or "misc"
    authors = entry.get("authors") or []
    if isinstance(authors, str):
        authors = [authors]
    author_text = " and ".join(str(author) for author in authors if as_text(author))

    fields = (
        ("title", entry.get("title")),
        ("author", author_text or None),
        ("year", entry.get("year")),
        ("journal", entry.get("journal")),
        ("doi", entry.get("doi")),
        ("url", entry.get("url")),
    )
    body = ",\n".join(
        f"  {name} = {{{_escape_bib_value(value)}}}" for name, value in fields if value not in (None, "")
    )
    return f"@{entry_type}{{{key},\n{body}\n}}\n"


def write_bibtex(entries: list[dict], path: str | Path) -> None:
    """Ghi danh sách entry ra file ``refs.bib`` (UTF-8, ghi tạm rồi đổi tên)."""
    text = "".join(
        format_bibtex_entry(entry, fallback_key=f"cite{index + 1}") for index, entry in enumerate(entries)
    )
    atomic_write_text(path, text)


__all__ = [
    "convert_bbl_to_bib",
    "extract_bibtex",
    "format_bibtex_entry",
    "write_bibtex",
]
