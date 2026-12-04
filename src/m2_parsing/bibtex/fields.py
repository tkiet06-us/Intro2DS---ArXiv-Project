"""Trích xuất và kiểm tra từng trường BibTeX (year, DOI, URL, authors, journal, title)."""

from __future__ import annotations

import re

from src.m2_parsing.bibtex.text import expand_journal_macros, latex_to_text, read_href
from src.m2_parsing.dedup.normalize import (
    GENERIC_REFERENCE_TITLE_RE,
    GENERIC_REFERENCE_TITLES,
    as_text,
    author_signature,
    clean_doi,
)
from src.m2_parsing.tex.syntax import (
    brace_depth_at,
    is_escaped,
    read_braced,
    split_top_level,
)

_YEAR_RE = re.compile(r"(?<![\d.])((?:18|19|20|21)\d{2})[a-z]?(?!\d|\.\d)", re.IGNORECASE)
_DOI_RE = re.compile(
    r"(?:\bdoi\s*:\s*|https?://(?:dx\.)?doi\.org/|\\doi\s*\{\s*)"
    r"(?P<doi>10\.\d{4,9}/[^\s{}<>\"']+)",
    re.IGNORECASE,
)
_BARE_DOI_RE = re.compile(r"(?<![\w/])(?P<doi>10\.\d{4,9}/[^\s{}<>\"']+)", re.IGNORECASE)
_URL_COMMAND_RE = re.compile(r"\\url\s*\{([^{}]*)\}", re.IGNORECASE)
_HREF_START_RE = re.compile(r"\\href\s*\{", re.IGNORECASE)
_BARE_URL_RE = re.compile(r"https?://[^\s{}<>\"']+", re.IGNORECASE)
_BIBINFO_RE = re.compile(r"\\(?:bibinfo|bibfield)\s*\{([^{}]+)\}\s*\{", re.IGNORECASE)
_EMPHASIS_START_RE = re.compile(r"\\(?:emph|textit)\s*\{", re.IGNORECASE)
_TEX_EM_START_RE = re.compile(r"\{\s*\\(?:em|it)\s+", re.IGNORECASE)

_PROTECT_PATTERNS = (
    re.compile(r"\\(?:url|href)\s*\{[^{}]*\}", re.IGNORECASE),
    re.compile(r"\\(?:dodoi|doi)\s*\{[^{}]*\}", re.IGNORECASE),
    re.compile(r"\\(?:doarXiv|doeprint)\s*\{[^{}]*\}", re.IGNORECASE),
    re.compile(r"\\eprint(?:\s*\[[^\]]*\])?\s*\{[^{}]*\}", re.IGNORECASE),
    re.compile(r"https?://[^\s{}<>\"']+", re.IGNORECASE),
    re.compile(r"\bdoi\s*:\s*10\.\d{4,9}/[^\s{}]+", re.IGNORECASE),
    re.compile(r"\b10\.\d{4,9}/[^\s{}]+", re.IGNORECASE),
    re.compile(r"\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?", re.IGNORECASE),
    re.compile(r"\barxiv\.org\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?", re.IGNORECASE),
    re.compile(r"\barxiv\.org/(?:abs|pdf)/\d{4}\.\d{4,5}(?:v\d+)?", re.IGNORECASE),
)

_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ("\\textquotedblleft", "\\textquotedblright"),
    ("\\textquoteleft", "\\textquoteright"),
    ("\\enquote{", "}"),
    ("``", "''"),
    ("“", "”"),
    ("«", "»"),
    ('"', '"'),
)

_ARXIV_ID_RE = re.compile(
    r"\barxiv(?:\.org)?\s*[:\s]\s*(?P<id>\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)
_INITIALS_RE = re.compile(r"^(?:[A-Z]\.?(?:\s*[-]?\s*[A-Z]\.?)*)$")
_AUTHOR_INVALID_RE = re.compile(
    r"(?:``|''|https?://|www\.|10\.\d{4,9}/|\barxiv\b|\bpreprint\b)",
    re.IGNORECASE,
)
_EPRINT_PREFIX_RE = re.compile(r"^(?:arXiv:\s*|https?://arxiv\.org/abs/)", re.IGNORECASE)


def protect_spans(text: str) -> str:
    """Thay URL/DOI/arXiv ID bằng khoảng trắng để không nhặt năm sai từ chúng."""
    chars = list(text)
    for pattern in _PROTECT_PATTERNS:
        for match in pattern.finditer(text):
            for index in range(match.start(), match.end()):
                chars[index] = " "
    return "".join(chars)


def find_year(raw: str) -> tuple[int | None, tuple[int, int] | None]:
    """Tìm năm xuất bản trong phần văn bản không phải URL/DOI/arXiv ID."""
    masked = protect_spans(raw)
    candidates = list(_YEAR_RE.finditer(masked))
    if not candidates:
        return None, None

    def score(match: re.Match) -> int:
        before = masked[match.start() - 1 : match.start()]
        after = masked[match.end() : match.end() + 1]
        points = 0
        if before == "(":
            points += 3
        if after in ".,;:)":
            points += 2
        if before == "-":
            points -= 2
        return points

    best = max(candidates, key=score)
    return int(best.group(1)), best.span()


def find_doi(raw: str) -> str | None:
    """Tìm DOI ở các dạng ``doi:``, ``doi.org``, ``\\doi{}`` hoặc DOI trần."""
    match = _DOI_RE.search(raw)
    if match:
        return clean_doi(match.group("doi"))
    match = _BARE_DOI_RE.search(raw)
    if match:
        return clean_doi(match.group("doi"))
    return None


def find_url(raw: str) -> str | None:
    """Tìm URL ở ``\\url{}``, ``\\href{}{}`` hoặc URL trần."""
    match = _URL_COMMAND_RE.search(raw)
    if match:
        return as_text(match.group(1))
    match = _HREF_START_RE.search(raw)
    if match:
        href = read_href(raw, match)
        if href:
            return as_text(href[0])
    match = _BARE_URL_RE.search(raw)
    if match:
        return as_text(match.group(0).rstrip(".,;:)]}"))
    return None


def bibinfo_fields(raw: str) -> dict[str, str]:
    """Gom các cặp ``\\bibinfo{field}{value}`` thành dict."""
    fields: dict[str, str] = {}
    authors: list[str] = []
    for match in _BIBINFO_RE.finditer(raw):
        name = match.group(1).strip().lower()
        value, _ = read_braced(raw, match.end())
        if name == "author":
            if value.strip():
                authors.append(value.strip())
        else:
            fields.setdefault(name, value)
    if authors:
        fields["author"] = " and ".join(authors)
    return fields


def find_emphasis(raw: str) -> tuple[str, int, int] | None:
    """Tìm tiêu đề được đánh dấu ``\\emph{}`` / ``\\textit{}`` / ``{\\em ...}``."""
    match = _EMPHASIS_START_RE.search(raw)
    if match:
        inner, end = read_braced(raw, match.end())
        return inner, match.start(), end
    match = _TEX_EM_START_RE.search(raw)
    if match:
        inner, end = read_braced(raw, match.end())
        return inner, match.start(), end
    return None


def find_quoted_span(raw: str) -> tuple[str, int, int] | None:
    """Tìm span title trong cặp nháy, hỗ trợ macro LaTeX và ngoặc lồng."""
    candidates: list[tuple[int, str, str]] = []
    for opener, closer in _QUOTE_PAIRS:
        position = 0
        while True:
            found = raw.find(opener, position)
            if found < 0:
                break
            position = found + 1
            if opener != "\\enquote{" and is_escaped(raw, found):
                continue
            if brace_depth_at(raw, found) != 0:
                continue
            candidates.append((found, opener, closer))
    candidates.sort(key=lambda item: item[0])

    for start, opener, closer in candidates:
        inner_start = start + len(opener)
        if opener == "\\enquote{":
            inner, end = read_braced(raw, inner_start)
            return inner, start, end

        depth = 0
        index = inner_start
        while index < len(raw):
            if depth == 0 and raw.startswith(closer, index):
                return raw[inner_start:index], start, index + len(closer)
            if raw[index] == "\\":
                index += 2
                continue
            if raw[index] == "{":
                depth += 1
            elif raw[index] == "}":
                depth = max(0, depth - 1)
            index += 1
    return None


def _split_author_segments(text: str) -> list[str]:
    """Tách danh sách tác giả ở mức ngoặc 0, không cắt ``and`` trong ``{...}``."""
    parts: list[str] = []
    start = 0
    depth = 0
    index = 0
    lowered = text.casefold()
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        elif depth == 0:
            if lowered.startswith(" and ", index):
                parts.append(text[start:index])
                index += 5
                start = index
                continue
            if char in ";&":
                parts.append(text[start:index])
                index += 1
                start = index
                continue
        index += 1
    parts.append(text[start:])
    return parts


def _is_initials(token: str) -> bool:
    cleaned = latex_to_text(token, strip_period=False).strip()
    return bool(_INITIALS_RE.fullmatch(cleaned))


def _valid_author(name: str) -> bool:
    if not name or len(name) > 120:
        return False
    if _AUTHOR_INVALID_RE.search(name):
        return False
    if re.search(r"\b(?:18|19|20|21)\d{2}\b", name):
        return False
    if name.casefold().strip(" .") in {"et al", "others", "and"}:
        return False
    return bool(re.search(r"[A-Za-z]", name))


def _tidy_author(name: str) -> str:
    name = name.strip(" ,;&")
    name = re.sub(r"^(?:and|&)\s+", "", name, flags=re.IGNORECASE).strip()
    return name[:-1] if re.search(r"[A-Za-z]{3,}\.$", name) else name


def authors_from_text(text: str) -> list[str]:
    """Tách danh sách tác giả theo ``and``/``&``/``;`` rồi xử lý dạng ``Họ, Tên``."""
    if not text:
        return []
    text = re.sub(r",?\s*\bet\s+al\.?", "", text, flags=re.IGNORECASE)

    out: list[str] = []
    for segment in _split_author_segments(text):
        segment = re.sub(r"^\s*(?:\\?&|and)\s+", "", segment, flags=re.IGNORECASE)
        cleaned = latex_to_text(segment, strip_period=False)
        cleaned = re.sub(r",?\s*\bet\s+al\.?", "", cleaned, flags=re.IGNORECASE).strip(" ,;&")
        if not cleaned:
            continue
        tokens = [token.strip(" ,;&") for token in cleaned.split(",") if token.strip(" ,;&")]
        if not tokens:
            continue

        pairs: list[str] = []
        if len(tokens) == 2 and not _is_initials(tokens[1]):
            pairs = tokens if all(" " in token for token in tokens) else [cleaned]
        elif (
            len(tokens) >= 4
            and len(tokens) % 2 == 0
            and all(len(token.split()) == 1 for token in tokens[1::2])
            and not any(_is_initials(token) for token in tokens[1::2])
        ):
            pairs = [f"{tokens[index]}, {tokens[index + 1]}" for index in range(0, len(tokens), 2)]
        else:
            index = 0
            while index < len(tokens):
                token = tokens[index]
                next_token = tokens[index + 1] if index + 1 < len(tokens) else None
                if next_token is not None and _is_initials(next_token):
                    pairs.append(f"{token}, {next_token}")
                    index += 2
                    continue
                pairs.append(token)
                index += 1

        out.extend(pairs)

    seen: set[tuple[str, str]] = set()
    authors: list[str] = []
    for raw_name in out:
        name = _tidy_author(raw_name)
        if not _valid_author(name):
            continue
        signature = author_signature(latex_to_text(name))
        if signature in seen:
            continue
        seen.add(signature)
        authors.append(name)
    return authors


def normalize_arxiv_in_journal(text: str, arxiv_id: str | None = None) -> str:
    """Bỏ category ``[cs]`` và thay ``arXiv preprint`` bằng ID cụ thể nếu có."""
    arxiv_match = _ARXIV_ID_RE.search(text)
    resolved_id = arxiv_match.group("id") if arxiv_match else arxiv_id
    if resolved_id and re.search(r"arxiv\s+preprint", text, re.IGNORECASE):
        return f"arXiv:{resolved_id}"
    text = re.sub(r"\s*\[[a-z\-]+(?:\.[A-Za-z\-]+)?\]\s*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def journal_from_suffix(suffix: str) -> str | None:
    """Lấy tên tạp chí/hội nghị từ phần sau tiêu đề, bỏ năm, trang và URL/DOI."""
    suffix = re.sub(r"\\(?:nolinebreak|linebreak|hspace|vspace)\s*(?:\{[^{}]*\})?", " ", suffix)
    suffix = re.sub(r"\(\s*\)", " ", suffix)
    suffix = expand_journal_macros(suffix)
    arxiv_match = _ARXIV_ID_RE.search(suffix)
    arxiv_id = arxiv_match.group("id") if arxiv_match else None
    masked = protect_spans(suffix)
    masked = _YEAR_RE.sub(" ", masked)

    candidates: list[str] = []
    for part in split_top_level(masked, ","):
        text = latex_to_text(part).strip(" ,;:.")
        if not text or not re.search(r"[A-Za-z0-9]", text):
            continue
        if len(text.split()) > 1:
            text = re.sub(r"\s+\d+\s*(?:\(\d+\))?$", "", text).strip(" ,;:.")
        if not text or not re.search(r"[A-Za-z]", text):
            continue
        if re.fullmatch(r"(?:pp?\.?\s*)?\d+(?:\s*[-–]\s*\d+)?", text, re.IGNORECASE):
            continue
        if re.fullmatch(r"[A-Z]?\d{2,6}[A-Z]?", text):
            continue
        if re.fullmatch(r"\d+\s*\([^)]*\)", text):
            continue
        if re.fullmatch(r"(?:vol|volume|no|number)\.?\s*\d+", text, re.IGNORECASE):
            continue
        if re.match(
            r"^(?:edited|ed\.?)\s+by\b|^available\s+online\b|^accessed\s+on\b|^draft\s+version\b",
            text,
            re.IGNORECASE,
        ):
            continue
        candidates.append(text)
    journal = ", ".join(candidates)
    journal = normalize_arxiv_in_journal(journal, arxiv_id)
    return journal.strip(" ,;:.") or None


def is_valid_title(
    title: str | None,
    authors: list[str] | None = None,
    journal: str | None = None,
) -> bool:
    """Kiểm tra chuỗi có thực sự là tiêu đề hợp lệ hay không."""
    if not title:
        return False
    t = title.strip()
    if len(t) < 2:
        return False
    t_normalized = re.sub(r"[^\w]+", " ", t.casefold(), flags=re.UNICODE).strip()
    if t_normalized in GENERIC_REFERENCE_TITLES or GENERIC_REFERENCE_TITLE_RE.match(t):
        return False
    if len(t) > 600:
        return False
    if re.fullmatch(r"(?:[A-Za-z]\.?)(?:\s+[A-Za-z]\.?)+", t):
        return False
    if re.fullmatch(r"[\d\s\(\)\-\–\:\,\.]+", t):
        return False
    if re.fullmatch(r"(?:18|19|20|21)\d{2}[a-z]?", t, re.IGNORECASE):
        return False
    if re.match(r"^(?:https?://|www\.|doi\s*:|10\.\d{4,9}/)", t, re.IGNORECASE):
        return False
    if t.lower() in {"pp", "p", "page", "pages", "vol", "volume", "no", "number", "ibid", "al", "et al", "others"}:
        return False
    if authors:
        t_folded = re.sub(r"[^\w]+", "", t.casefold(), flags=re.UNICODE)
        for a in authors:
            a_folded = re.sub(r"[^\w]+", "", a.casefold(), flags=re.UNICODE)
            if t_folded and t_folded == a_folded:
                return False
    if journal:
        j_clean = re.sub(r"[^\w]+", "", journal.casefold(), flags=re.UNICODE)
        t_clean = re.sub(r"[^\w]+", "", t.casefold(), flags=re.UNICODE)
        if j_clean and t_clean:
            if t_clean == j_clean:
                return False
            if t_clean.startswith(j_clean) and t_clean[len(j_clean) :].isdigit():
                return False
            if j_clean.startswith(t_clean) and len(t_clean) < 15:
                return False
    return True


def apply_eprint_metadata(
    eprint_val: str | None, url: str | None, journal: str | None
) -> tuple[str | None, str | None]:
    """Chuẩn hóa ``eprint`` thành URL arXiv và gắn vào ``journal`` nếu chưa có."""
    if not eprint_val:
        return url, journal
    eprint_clean = _EPRINT_PREFIX_RE.sub("", eprint_val.strip())
    if not url:
        url = f"https://arxiv.org/abs/{eprint_clean}"
    if not journal:
        journal = f"arXiv:{eprint_clean}"
    elif "arxiv" not in journal.lower():
        journal = f"{journal}, arXiv:{eprint_clean}"
    return url, journal
