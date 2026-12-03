"""Đọc file ``.bib``, ``.bbl`` (kể cả ``amsrefs``) và trích xuất citation keys đã dùng."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from src.m2_parsing.bibtex.bibitem import extract_bibitems
from src.m2_parsing.bibtex.fields import (
    apply_eprint_metadata,
    authors_from_text,
    find_doi,
    is_valid_title,
    normalize_arxiv_in_journal,
)
from src.m2_parsing.bibtex.text import latex_to_text
from src.m2_parsing.dedup.normalize import as_text, clean_doi
from src.m2_parsing.tex.syntax import (
    read_braced,
    read_delimited,
    read_quoted,
    read_tex_file,
    strip_comments,
)

logger = logging.getLogger(__name__)

_BIB_RESOURCE_RE = re.compile(r"\\(?:bibliography|addbibresource)\s*\{([^{}]+)\}", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<![\d.])((?:18|19|20|21)\d{2})[a-z]?(?!\d|\.\d)", re.IGNORECASE)
_CITE_RE = re.compile(
    r"\\(?:[a-zA-Z]*cite[a-zA-Z]*|nocite)\s*(?:\[[^\]]*\]\s*)*\{([^{}]+)\}",
    re.IGNORECASE,
)
_ENTRY_OPEN_RE = re.compile(r"@\s*(?P<type>[A-Za-z]+)\s*(?P<open>[{(])")
_ENTRY_START_RE = re.compile(
    _ENTRY_OPEN_RE.pattern + r"\s*(?P<key>[^,{}]+?)\s*,",
    re.IGNORECASE,
)
_FIELD_RE = re.compile(r"(?P<name>[A-Za-z][\w-]*)\s*=\s*", re.IGNORECASE)
_AMSREFS_BIB_RE = re.compile(
    r"\\bib\s*\{(?P<key>[^{}]+)\}\s*\{(?P<type>[^{}]+)\}\s*\{",
    re.IGNORECASE,
)


def _parse_bib_fields(body: str) -> dict[str, str]:
    """Tách các cặp ``field = value`` trong thân một entry ``.bib``."""
    fields: dict[str, str] = {}
    position = 0
    while match := _FIELD_RE.search(body, position):
        name = match.group("name").lower()
        value_start = match.end()
        opener = body[value_start : value_start + 1]
        if opener == "{":
            value, end = read_braced(body, value_start + 1)
        elif opener == '"':
            value, end = read_quoted(body, value_start + 1)
        else:
            end = value_start
            while end < len(body) and body[end] != ",":
                end += 1
            value = body[value_start:end].strip()

        clean_value = value.strip()
        if name in {"author", "editor"} and fields.get(name):
            if clean_value:
                fields[name] = f"{fields[name]} and {clean_value}"
        else:
            fields[name] = clean_value

        position = max(end, value_start + 1)
    return fields


def _entry_from_bib_fields(citation_key: str, fields: dict[str, str], entry_type: str) -> dict:
    """Chuẩn hóa một entry ``.bib`` đã tách field thành dict phẳng."""
    authors = authors_from_text(fields.get("author") or fields.get("editor") or "")
    title = latex_to_text(fields.get("title", "")) or None
    if title and not is_valid_title(title):
        title = None
    journal = latex_to_text(fields.get("journal") or fields.get("booktitle") or "") or None
    if journal:
        journal = normalize_arxiv_in_journal(journal) or None
    year_text = fields.get("year") or fields.get("date") or ""
    year_match = _YEAR_RE.search(year_text) if year_text else None
    year = int(year_match.group(1)) if year_match else None
    doi = clean_doi(fields.get("doi", "")) or find_doi(fields.get("url", ""))
    url = as_text(fields.get("url"))
    url, journal = apply_eprint_metadata(fields.get("eprint"), url, journal)

    return {
        "citation_key": citation_key.strip(),
        "entry_type": entry_type or "misc",
        "title": title,
        "authors": authors,
        "year": year,
        "doi": doi,
        "journal": journal,
        "url": url,
    }


def extract_cited_keys(latex: str) -> set[str]:
    """Trích xuất tất cả các citation keys được sử dụng trong văn bản LaTeX."""
    if not latex:
        return set()
    source = strip_comments(latex)
    keys: set[str] = set()
    for match in _CITE_RE.finditer(source):
        for k in match.group(1).split(","):
            k = k.strip()
            if k and not k.startswith("%"):
                keys.add(k)
    return keys


def _strip_bib_comments(text: str) -> str:
    """Bỏ comment phần trăm trước khi tách entry, giữ nguyên giá trị field."""
    out: list[str] = []
    entry_close = ""
    brace_depth = 0
    in_quote = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            out.append(text[i : i + 2])
            i += 2
            continue
        if ch == "%" and brace_depth == 0 and not in_quote:
            newline = text.find("\n", i + 1)
            if newline == -1:
                break
            i = newline
            continue
        if not entry_close:
            if ch == "@" and (match := _ENTRY_OPEN_RE.match(text, i)):
                entry_close = "}" if match.group("open") == "{" else ")"
                out.append(match.group())
                i = match.end()
                continue
        elif ch == '"' and brace_depth == 0:
            in_quote = not in_quote
        elif not in_quote:
            if ch == entry_close and brace_depth == 0:
                entry_close = ""
            elif ch == "{":
                brace_depth += 1
            elif ch == "}" and brace_depth:
                brace_depth -= 1
        out.append(ch)
        i += 1
    return "".join(out)


def parse_bib_file(path: str | Path, filter_keys: set[str] | None = None) -> list[dict]:
    """Đọc một file ``.bib`` và trả về danh sách entry đã chuẩn hóa."""
    text = _strip_bib_comments(read_tex_file(path))
    filter_keys_lower = {k.casefold() for k in filter_keys} if filter_keys else None

    entries: list[dict] = []
    for match in _ENTRY_START_RE.finditer(text):
        entry_type = match.group("type").lower()
        if entry_type in {"comment", "string", "preamble"}:
            continue
        key = match.group("key").strip()
        if filter_keys is not None and key not in filter_keys and key.casefold() not in filter_keys_lower:
            continue
        open_char = match.group("open")
        close_char = "}" if open_char == "{" else ")"
        body, _ = read_delimited(text, match.end("open"), open_char, close_char)
        fields = _parse_bib_fields(body)
        entries.append(_entry_from_bib_fields(key, fields, entry_type))
    return entries


def _extract_amsrefs_bibitems(text: str) -> list[dict]:
    """Fallback cho file .bbl sinh bởi gói ``amsrefs`` (``\\bib{key}{type}{...}``)."""
    entries: list[dict] = []
    position = 0
    while match := _AMSREFS_BIB_RE.search(text, position):
        body, end = read_braced(text, match.end())
        position = max(end, match.end())
        citation_key = match.group("key").strip()
        entry_type = match.group("type").strip().lower() or "misc"
        if citation_key:
            fields = _parse_bib_fields(body)
            entries.append(_entry_from_bib_fields(citation_key, fields, entry_type))
    return entries


def find_bbl_files(version_dir: Path) -> list[Path]:
    """Tìm các file ``.bbl`` trong thư mục nguồn của version."""
    if not version_dir.is_dir():
        return []
    return sorted(
        path.resolve()
        for path in version_dir.rglob("*")
        if path.suffix.lower() == ".bbl" and path.is_file()
    )


def parse_bbl_file(path: str | Path) -> list[dict]:
    """Đọc một file ``.bbl`` và convert ngược về danh sách entry chuẩn hóa."""
    bbl_path = Path(path)
    text = read_tex_file(bbl_path)

    entries = extract_bibitems(text)
    if not entries:
        entries = _extract_amsrefs_bibitems(strip_comments(text))

    if not entries:
        logger.warning(
            "%s: không convert được entry nào từ file .bbl, giữ nguyên file .bbl gốc.",
            bbl_path,
        )
    return entries


def find_bib_files(latex: str, version_dir: Path) -> list[Path]:
    """Tìm các file ``.bib`` được ``\\bibliography{}`` / ``\\addbibresource{}`` chỉ định."""
    names: list[str] = []
    for match in _BIB_RESOURCE_RE.finditer(latex):
        names.extend(name.strip() for name in match.group(1).split(",") if name.strip())

    paths: list[Path] = []
    for name in names:
        candidate = version_dir / (name if name.endswith(".bib") else f"{name}.bib")
        if not candidate.is_file():
            candidate = version_dir / name
        if candidate.is_file():
            paths.append(candidate.resolve())
        else:
            logger.warning("%s: không tìm thấy file .bib được tham chiếu: %s", version_dir, name)

    if not paths and version_dir.is_dir():
        paths = sorted(
            path.resolve()
            for path in version_dir.rglob("*")
            if path.suffix.lower() == ".bib" and path.is_file()
        )
    return paths


__all__ = [
    "extract_cited_keys",
    "find_bbl_files",
    "find_bib_files",
    "parse_bbl_file",
    "parse_bib_file",
]
