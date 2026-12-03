"""Trích xuất entry BibTeX từ các lệnh ``\\bibitem`` trong LaTeX/``.bbl``."""

from __future__ import annotations

import re

from src.m2_parsing.bibtex.fields import (
    apply_eprint_metadata,
    authors_from_text,
    bibinfo_fields,
    find_doi,
    find_emphasis,
    find_quoted_span,
    find_url,
    find_year,
    is_valid_title,
    journal_from_suffix,
)
from src.m2_parsing.bibtex.text import latex_to_text
from src.m2_parsing.dedup.normalize import as_text, clean_doi
from src.m2_parsing.tex.syntax import split_top_level, strip_comments

_BIBITEM_RE = re.compile(
    r"\\bibitem\b\s*(?:\[[^\]]*\]\s*)?\{(?P<key>[^{}]+)\}",
    re.IGNORECASE,
)
_THEBIBLIOGRAPHY_END_RE = re.compile(r"\\end\s*\{\s*thebibliography\s*\}", re.IGNORECASE)
_DOCUMENT_END_RE = re.compile(r"\\end\s*\{\s*document\s*\}", re.IGNORECASE)

_BBL_NEW_BLOCK_RE = re.compile(r"\\newblock\b", re.IGNORECASE)
_BBL_PAGES_RE = re.compile(r"\bpages?\s+[\d\-\–]+", re.IGNORECASE)

_APA_RE = re.compile(
    r"^(?P<authors>.+?)\s*\(\s*(?:18|19|20|21)\d{2}[a-z]?\s*\)\s*[.,]?\s*(?P<rest>\S.*)$",
    re.DOTALL,
)
_AAS_MARKER_RE = re.compile(
    r"\\(?:mnras|apjs|apjl|apj|aj|aapr|aap|pasp|araa|icarus|solphys|jgr|nat|prl|prd|physrev)\b"
    r"|\\dodoi\b|\\doarXiv\b|\\doeprint\b",
    re.IGNORECASE,
)
_EPRINT_TEXT_RE = re.compile(
    r"(?:\\eprint(?:\s*\[[^\]]*\])?\s*\{([^{}]+)\}|\barXiv:\s*([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?|[a-z\-]+(?:\.[a-z]{2})?/[0-9]{7}(?:v[0-9]+)?))",
    re.IGNORECASE,
)


def _apa_match(text: str) -> re.Match[str] | None:
    match = _APA_RE.match(text)
    if match is None or not re.search(r"[A-Za-z0-9]", match["rest"]):
        return None
    return match


def _split_plain(raw: str) -> tuple[str, str, str]:
    """Tách ``(authors, title, suffix)`` cho ``\\bibitem`` không có ``\\emph``."""
    raw = raw.strip()
    match = _apa_match(raw)
    if match:
        parts = re.split(r"(?<=[a-z0-9\)])\.\s+", match["rest"], maxsplit=1)
        return match["authors"], parts[0], parts[1] if len(parts) > 1 else ""

    parts = re.split(r"(?<![\s.][A-Z])(?<=[a-z0-9\)])\.\s+", raw)
    if len(parts) >= 3:
        return parts[0], parts[1], " ".join(parts[2:])

    if len(parts) == 2:
        m = re.match(r"^(.*\b[A-Z]\.)\s+(\S.*)$", parts[0], re.DOTALL)
        if m:
            return m[1], m[2], parts[1]
    return "", raw, ""


def _strip_bbl_year_tail(block: str) -> str:
    text = block.strip()
    _, span = find_year(text)
    if span is None:
        return text
    if text[span[1] :].strip(" \t\r\n,;:.)"):
        return text
    return text[: span[0]].strip(" \t\r\n,;:.")


def _parse_bbl_bibitem(citation_key: str, raw_text: str) -> dict | None:
    """Parse riêng ``\\bibitem`` có ``\\newblock``; trả ``None`` nếu không phải dạng này."""
    source = raw_text.strip()
    blocks = [block.strip() for block in _BBL_NEW_BLOCK_RE.split(source) if block.strip()]
    if len(blocks) < 2:
        return None

    authors = authors_from_text(_strip_bbl_year_tail(blocks[0]))
    if not authors:
        return None

    year, _ = find_year(source)
    chosen_index: int | None = None
    title: str | None = None
    for index, block in enumerate(blocks[1:], start=1):
        text = latex_to_text(_strip_bbl_year_tail(block))
        if text and is_valid_title(text, authors=authors):
            chosen_index, title = index, text
            break

    suffix_blocks = [
        block for index, block in enumerate(blocks[1:], start=1) if index != chosen_index
    ]
    suffix = _BBL_PAGES_RE.sub(" ", ", ".join(suffix_blocks))
    journal = journal_from_suffix(suffix)
    if journal:
        journal = re.sub(r"^in\s+", "", journal.strip(), flags=re.IGNORECASE).strip(" ,;:.")
    if not journal and year is None and chosen_index is None:
        return None

    return {
        "citation_key": citation_key.strip(),
        "entry_type": "misc",
        "title": title,
        "authors": authors,
        "year": year,
        "doi": find_doi(source),
        "journal": journal or None,
        "url": find_url(source),
    }


def _looks_like_aas(raw_text: str) -> bool:
    if bibinfo_fields(raw_text):
        return False
    if find_emphasis(raw_text) is not None or find_quoted_span(raw_text) is not None:
        return False
    return bool(_AAS_MARKER_RE.search(raw_text))


def _parse_aas_entry(citation_key: str, raw_text: str, entry_type: str = "misc") -> dict | None:
    year, span = find_year(raw_text)
    if year is None or span is None:
        return None
    before = raw_text[: span[0]].strip(" ,;.")
    after = raw_text[span[1] :].strip(" ,;.")
    authors = authors_from_text(before)
    if not authors:
        return None
    journal = journal_from_suffix(after)
    return {
        "citation_key": citation_key.strip(),
        "entry_type": entry_type or "misc",
        "title": None,
        "authors": authors,
        "year": year,
        "doi": find_doi(raw_text),
        "journal": journal,
        "url": find_url(raw_text),
    }


def _parse_entry(citation_key: str, raw_text: str, entry_type: str = "misc") -> dict:
    """Phân tích một entry từ thân ``\\bibitem``."""
    raw_text = strip_comments(raw_text).strip()
    bibinfo = bibinfo_fields(raw_text)
    year, year_span = find_year(raw_text)

    doi = find_doi(raw_text) or clean_doi(bibinfo.get("doi", ""))
    url = find_url(raw_text) or as_text(bibinfo.get("url"))
    journal = latex_to_text(bibinfo.get("journal", "")) or None

    emphasis = find_emphasis(raw_text)
    quoted = find_quoted_span(raw_text)

    if bibinfo.get("title"):
        title = latex_to_text(bibinfo["title"]) or None
        authors_prefix = ""
        suffix = raw_text
    elif quoted is not None:
        quoted_title, quoted_start, quoted_end = quoted
        title = latex_to_text(quoted_title) or None
        authors_prefix = raw_text[:quoted_start]
        suffix = raw_text[quoted_end:]
    elif not bibinfo.get("title") and (bibinfo.get("journal") or bibinfo.get("volume") or bibinfo.get("pages")):
        title = None
        authors_prefix = bibinfo.get("author", "")
        suffix = raw_text
    elif _looks_like_aas(raw_text):
        aas = _parse_aas_entry(citation_key, raw_text, entry_type)
        if aas is not None:
            return aas
        authors_prefix, title_text, suffix = _split_plain(raw_text)
        title = latex_to_text(title_text) or None
    elif _apa_match(raw_text):
        authors_prefix, plain_title, suffix = _split_plain(raw_text)
        title = latex_to_text(plain_title) or None
    elif emphasis is not None:
        inner, start, end = emphasis
        candidate_title = latex_to_text(inner) or None
        if candidate_title and is_valid_title(candidate_title, journal=journal):
            title = candidate_title
            authors_prefix = raw_text[:start]
            suffix = raw_text[end:]
        else:
            authors_prefix, title_text, suffix = _split_plain(raw_text)
            title = latex_to_text(title_text) or None
    else:
        authors_prefix, title_text, suffix = _split_plain(raw_text)
        if not authors_prefix and not suffix:
            before_year = raw_text[: year_span[0]] if year_span else raw_text
            segments = split_top_level(before_year, ",")
            if len(segments) >= 2:
                authors_prefix = segments[0]
                title_text = segments[1]
                suffix = ",".join(segments[2:]) + (raw_text[year_span[1] :] if year_span else "")
        title = latex_to_text(title_text) or None

    authors = authors_from_text(bibinfo.get("author") or authors_prefix)
    if journal is None:
        journal = journal_from_suffix(suffix)
        if journal and not _apa_match(raw_text):
            journal = re.sub(r"^in\s+", "", journal, flags=re.IGNORECASE).strip(" ,;:.")

    eprint_val = bibinfo.get("eprint")
    if not eprint_val:
        eprint_match = _EPRINT_TEXT_RE.search(raw_text)
        if eprint_match:
            eprint_val = eprint_match.group(1) or eprint_match.group(2)
    url, journal = apply_eprint_metadata(eprint_val, url, journal)

    if title and not is_valid_title(title, authors, journal):
        title = None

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


def extract_bibitems(latex: str) -> list[dict]:
    """Trích xuất toàn bộ ``\\bibitem`` từ chuỗi LaTeX đã gộp."""
    if not latex:
        return []

    source = strip_comments(latex.replace("\r\n", "\n").replace("\r", "\n"))
    matches = list(_BIBITEM_RE.finditer(source))
    entries: list[dict] = []
    for index, match in enumerate(matches):
        body_start = match.end()
        next_start = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        boundary = next_start
        for end_pattern in (_THEBIBLIOGRAPHY_END_RE, _DOCUMENT_END_RE):
            found = end_pattern.search(source, body_start, next_start)
            if found is not None:
                boundary = min(boundary, found.start())
        citation_key = match.group("key").strip()
        if citation_key:
            body = source[body_start:boundary]
            entries.append(
                _parse_bbl_bibitem(citation_key, body) or _parse_entry(citation_key, body)
            )
    return entries


__all__ = ["extract_bibitems"]
