"""P2-04 – Trích xuất và chuẩn hóa BibTeX từ ``\\bibitem`` hoặc file ``.bib``.

Module nhận chuỗi LaTeX đã gộp (còn nguyên phần References) và/hoặc thư mục nguồn của
một version, rồi trả về danh sách entry phẳng đúng các trường của ``src.schemas.Bibtex``
(trừ ``arxiv_id`` do caller gắn). Ngoài ra module có helper ghi ``refs.bib`` chuẩn hóa.

Hai dạng nguồn theo ``Docs/latex_spec.md`` mục 1.2 và giả thuyết H6:

1. ``\\begin{thebibliography} ... \\bibitem{key} ... \\end{thebibliography}``
2. ``\\bibliography{refs}`` / ``\\addbibresource{refs.bib}`` + file ``.bib`` đi kèm

Tham khảo cú pháp BibTeX: ``@type{key, field = {value}, ...}`` với giá trị có thể dùng
ngoặc nhọn lồng nhau hoặc nháy kép.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import unicodedata
from pathlib import Path

from src.m2_parsing.latex_parser import strip_comments

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Regex và hằng số
# ---------------------------------------------------------------------------
_BIBITEM_RE = re.compile(
    r"\\bibitem\b\s*(?:\[[^\]]*\]\s*)?\{(?P<key>[^{}]+)\}",
    re.IGNORECASE,
)
_THEBIBLIOGRAPHY_END_RE = re.compile(r"\\end\s*\{\s*thebibliography\s*\}", re.IGNORECASE)
_DOCUMENT_END_RE = re.compile(r"\\end\s*\{\s*document\s*\}", re.IGNORECASE)
_BIB_RESOURCE_RE = re.compile(r"\\(?:bibliography|addbibresource)\s*\{([^{}]+)\}", re.IGNORECASE)

# .bbl do BibTeX/unsrt sinh ra: các trường nằm ở các \newblock riêng biệt.
_BBL_NEW_BLOCK_RE = re.compile(r"\\newblock\b", re.IGNORECASE)
_BBL_PAGES_RE = re.compile(r"\bpages?\s+[\d\-\–]+", re.IGNORECASE)

# Năm 4 chữ số, không dính vào chữ số khác (tránh cắt "20201").
_YEAR_RE = re.compile(r"(?<![\d.])((?:18|19|20|21)\d{2})[a-z]?(?!\d|\.\d)", re.IGNORECASE)

_DOI_RE = re.compile(
    r"(?:\bdoi\s*:\s*|https?://(?:dx\.)?doi\.org/|\\doi\s*\{\s*)"
    r"(?P<doi>10\.\d{4,9}/[^\s{}<>\"']+)",
    re.IGNORECASE,
)
_BARE_DOI_RE = re.compile(r"(?<![\w/])(?P<doi>10\.\d{4,9}/[^\s{}<>\"']+)", re.IGNORECASE)
_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", re.IGNORECASE)

_URL_COMMAND_RE = re.compile(r"\\url\s*\{([^{}]*)\}", re.IGNORECASE)
_HREF_START_RE = re.compile(r"\\href\s*\{", re.IGNORECASE)
_BARE_URL_RE = re.compile(r"https?://[^\s{}<>\"']+", re.IGNORECASE)

_BIBINFO_RE = re.compile(r"\\(?:bibinfo|bibfield)\s*\{([^{}]+)\}\s*\{", re.IGNORECASE)
_EMPHASIS_START_RE = re.compile(
    r"\\(?:emph|textit)\s*\{",
    re.IGNORECASE,
)
_TEX_EM_START_RE = re.compile(r"\{\s*\\(?:em|it)\s+", re.IGNORECASE)
_FORMAT_START_RE = re.compile(
    r"\\(?:emph|textit|textbf|textsc|texttt|textrm|textsf|textnormal|textup|textsl|text|underline|mbox|url|enquote)\s*\{",
    re.IGNORECASE,
)
_CITE_RE = re.compile(
    r"\\(?:[a-zA-Z]*cite[a-zA-Z]*|nocite)\s*(?:\[[^\]]*\]\s*)*\{([^{}]+)\}",
    re.IGNORECASE,
)
_COMMAND_RE = re.compile(r"\\[A-Za-z@]+\*?")
_LATEX_ESCAPES = {
    r"\&": "&",
    r"\%": "%",
    r"\$": "$",
    r"\#": "#",
    r"\_": "_",
    r"\{": "{",
    r"\}": "}",
    r"\ ": " ",
    "~": " ",
    "---": "—",
    "--": "–",
}

# Entry trong file .bib: @article{key, ...} hoặc @article(key, ...)
_ENTRY_OPEN_RE = re.compile(r"@\s*(?P<type>[A-Za-z]+)\s*(?P<open>[{(])")
_ENTRY_START_RE = re.compile(
    _ENTRY_OPEN_RE.pattern + r"\s*(?P<key>[^,{}]+?)\s*,",
    re.IGNORECASE,
)
_FIELD_RE = re.compile(r"(?P<name>[A-Za-z][\w-]*)\s*=\s*", re.IGNORECASE)

# Dạng APA thường gặp ở \bibitem không có \emph: "Lee, B. (2019). Graph nets."
_APA_RE = re.compile(
    r"^(?P<authors>.+?)\s*\(\s*(?:18|19|20|21)\d{2}[a-z]?\s*\)\s*[.,]?\s*(?P<rest>\S.*)$",
    re.DOTALL,
)


def _apa_match(text: str) -> re.Match[str] | None:
    """Chỉ coi là APA khi sau ``(năm)`` còn tiêu đề thật, không chỉ dấu chấm."""
    match = _APA_RE.match(text)
    if match is None or not re.search(r"[A-Za-z0-9]", match["rest"]):
        return None
    return match

# Một số bài toán học dùng gói amsrefs trong .bbl: \bib{key}{article}{ title={...}, ... }
_AMSREFS_BIB_RE = re.compile(
    r"\\bib\s*\{(?P<key>[^{}]+)\}\s*\{(?P<type>[^{}]+)\}\s*\{",
    re.IGNORECASE,
)

# Dấu nháy mở/đóng thường gặp trong .bbl/.tex. Mỗi cặp là (mở, đóng); cặp dài
# phải đứng trước để không bị cặp ngắn ăn mất tiền tố.
_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ("\\textquotedblleft", "\\textquotedblright"),
    ("\\textquoteleft", "\\textquoteright"),
    ("\\enquote{", "}"),
    ("``", "''"),
    ("“", "”"),
    ("«", "»"),
    ('"', '"'),
)

# Macro tạp chí AASTeX: nếu không map, \mnras sẽ bị xóa thành chuỗi rỗng.
_JOURNAL_MACROS: dict[str, str] = {
    r"\mnras": "MNRAS",
    r"\apjs": "ApJS",
    r"\apjl": "ApJL",
    r"\apj": "ApJ",
    r"\aj": "AJ",
    r"\aapr": "A&AR",
    r"\aap": "A&A",
    r"\pasp": "PASP",
    r"\araa": "ARA&A",
    r"\icarus": "Icarus",
    r"\solphys": "Sol. Phys.",
    r"\jgr": "J. Geophys. Res.",
    r"\nat": "Nature",
    r"\prl": "Phys. Rev. Lett.",
    r"\prd": "Phys. Rev. D",
    r"\physrev": "Phys. Rev.",
}
_JOURNAL_MACRO_RE = re.compile(
    "|".join(re.escape(name) for name in sorted(_JOURNAL_MACROS, key=len, reverse=True))
    + r"(?![A-Za-z])"
)
_AAS_MARKER_RE = re.compile(
    r"\\(?:mnras|apjs|apjl|apj|aj|aapr|aap|pasp|araa|icarus|solphys|jgr|nat|prl|prd|physrev)\b"
    r"|\\dodoi\b|\\doarXiv\b|\\doeprint\b",
    re.IGNORECASE,
)

# Nhãn xuất bản chung không bao giờ là title thật.
_GENERIC_TITLE_VALUES = frozenset(
    {
        "arxiv",
        "arxiv preprint",
        "arxivorg",
        "preprint",
        "preprint arxiv",
        "researchgate",
        "github",
        "available online",
        "in press",
        "to appear",
        "none",
        "null",
    }
)
_GENERIC_TITLE_RE = re.compile(
    r"^(?:arxiv(?:\.org)?\s*[:\s]|arxiv\s+preprint\b|preprint\b|researchgate\b|github\b|"
    r"available\s+online\b|in\s+press\b|to\s+appear\b)",
    re.IGNORECASE,
)
_ARXIV_ID_RE = re.compile(
    r"\barxiv(?:\.org)?\s*[:\s]\s*(?P<id>\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Tiện ích cú pháp
# ---------------------------------------------------------------------------
def _read_delimited(text: str, start: int, open_char: str = "{", close_char: str = "}") -> tuple[str, int]:
    """Đọc nội dung giữa cặp ngoặc, tính cả ngoặc lồng nhau.

    Args:
        text: Chuỗi nguồn.
        start: Vị trí ngay sau ngoặc mở.
        open_char: Ký tự mở (mặc định ``{``).
        close_char: Ký tự đóng (mặc định ``}``).

    Returns:
        (nội dung bên trong, vị trí ngay sau ngoặc đóng). Thiếu ngoặc đóng thì lấy đến hết.
    """
    depth, index = 1, start
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth == 0:
                return text[start:index], index + 1
        index += 1
    return text[start:], len(text)


def _read_braced(text: str, start: int) -> tuple[str, int]:
    """Đọc nội dung nhóm ``{...}`` có lồng nhau; ``start`` nằm ngay sau ``{``."""
    return _read_delimited(text, start, "{", "}")


def _read_quoted(text: str, start: int) -> tuple[str, int]:
    """Đọc chuỗi trong nháy kép kiểu BibTeX; ``start`` nằm ngay sau ``"``."""
    pieces: list[str] = []
    index = start
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            pieces.append(text[index : index + 2])
            index += 2
            continue
        if char == '"':
            return "".join(pieces), index + 1
        pieces.append(char)
        index += 1
    return "".join(pieces), len(text)


def _split_top_level(text: str, separator: str = ",") -> list[str]:
    """Tách theo ``separator`` ở độ sâu ngoặc 0, bỏ qua dấu đã escape."""
    parts: list[str] = []
    start = 0
    depth = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        elif char == separator and depth == 0:
            parts.append(text[start:index])
            start = index + 1
        index += 1
    parts.append(text[start:])
    return parts


def _strip_comments(text: str) -> str:
    """Xóa comment nhưng giữ ``\\%`` (dùng chung quy tắc với latex_parser)."""
    return strip_comments(text)


_ACCENT_MAP = {
    '"': "\u0308",  # diaeresis / umlaut (ví dụ \"o -> ö)
    "'": "\u0301",  # acute (ví dụ \'e -> é)
    "^": "\u0302",  # circumflex (ví dụ \^o -> ô)
    "`": "\u0300",  # grave (ví dụ \`e -> è)
    "~": "\u0303",  # tilde (ví dụ \~n -> ñ)
    "=": "\u0304",  # macron (ví dụ \=a -> ā)
    ".": "\u0307",  # dot above (ví dụ \.z -> ż)
    "c": "\u0327",  # cedilla (ví dụ \c{c} -> ç)
    "v": "\u030c",  # caron / hacek (ví dụ \v{s} -> š)
    "H": "\u030b",  # hungarumlaut (ví dụ \H{o} -> ő)
    "u": "\u0306",  # breve (ví dụ \u{a} -> ă)
    "r": "\u030a",  # ring above (ví dụ \r{a} -> å)
    "k": "\u0328",  # ogonek (ví dụ \k{a} -> ą)
    "d": "\u0323",  # dot below (ví dụ \d{o} -> ọ)
    "b": "\u0331",  # macron below
}

_SPECIAL_LATEX_MACROS = {
    r"\ss": "ß",
    r"\ae": "æ",
    r"\oe": "œ",
    r"\aa": "å",
    r"\o": "ø",
    r"\l": "ł",
    r"\AE": "Æ",
    r"\OE": "Œ",
    r"\AA": "Å",
    r"\O": "Ø",
    r"\L": "Ł",
}

_ACCENT_RE = re.compile(
    r"""\\(?:(["'^`~=.])\s*\{?\s*([a-zA-Z]|\\[ij]\b)\s*\}?|([cvHurkdb])\s*\{\s*([a-zA-Z]|\\[ij]\b)\s*\}|([cvHurkdb])\s+([a-zA-Z]))"""
)


def _replace_latex_accents(text: str) -> str:
    """Chuyển các macro dấu TeX và ký tự đặc biệt sang ký tự Unicode tương ứng."""
    for macro, char in _SPECIAL_LATEX_MACROS.items():
        text = re.sub(re.escape(macro) + r"(?![a-zA-Z])\s*", char, text)
    text = re.sub(r"\\([ij])\b", r"\1", text)

    def sub_accent(m: re.Match) -> str:
        accent_char = m.group(1) or m.group(3) or m.group(5)
        base_char = m.group(2) or m.group(4) or m.group(6)
        if base_char.startswith("\\"):
            base_char = base_char[1:]
        combining = _ACCENT_MAP.get(accent_char)
        if combining:
            return unicodedata.normalize("NFC", base_char + combining)
        return base_char

    text = _ACCENT_RE.sub(sub_accent, text)
    return unicodedata.normalize("NFC", text)


def _latex_to_text(text: str, *, strip_period: bool = True) -> str:
    """Chuyển các macro định dạng thường gặp và escape TeX thành văn bản đọc được.

    Args:
        text: Chuỗi LaTeX.
        strip_period: Xóa dấu chấm cuối (đúng cho title/journal). Với tên tác giả phải
            giữ lại vì ``J.``/``A.`` là viết tắt, không phải dấu hết câu.
    """
    # Tiền xử lý các ký tự có dấu TeX sang Unicode trước khi strip commands
    text = _replace_latex_accents(text)

    # \bibinfo{field}{value}: giữ value, bỏ tên field (IEEEtran hay dùng).
    while match := _BIBINFO_RE.search(text):
        value, end = _read_braced(text, match.end())
        text = text[: match.start()] + value + text[end:]

    # \href{url}{text}: giữ text hiển thị, kể cả braces lồng nhau trong title.
    text = _replace_hrefs_with_text(text)

    # \emph{...}, \textit{...}: bóc ngoặc, lặp để xử lý macro lồng nhau.
    while match := _FORMAT_START_RE.search(text):
        inner, end = _read_braced(text, match.end())
        text = text[: match.start()] + inner + text[end:]

    text = re.sub(r"\\\\(?:\[[^\]]*\])?", " ", text)
    # Chuyển macro dấu nháy của LaTeX sang ký tự Unicode trước khi xóa command.
    text = text.replace(r"\textquotedblleft", "“").replace(r"\textquotedblright", "”")
    text = text.replace(r"\textquoteleft", "‘").replace(r"\textquoteright", "’")
    # Tạm thay \{ và \} bằng placeholder để không bị xóa cùng grouping braces {}
    text = text.replace(r"\{", "\x01").replace(r"\}", "\x02")
    for latex, plain in _LATEX_ESCAPES.items():
        if latex not in (r"\{", r"\}"):
            text = text.replace(latex, plain)
    text = _COMMAND_RE.sub(" ", text)
    # Bóc ngoặc nhọn nhóm TeX mà KHÔNG chèn khoảng trắng (tránh biến {V}ariational thành "V ariational")
    text = text.replace("{", "").replace("}", "")
    text = text.replace("\x01", "{").replace("\x02", "}")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n,;." if strip_period else " \t\r\n,;")


def _as_optional(value: object) -> str | None:
    """Chuẩn hóa một giá trị bất kỳ thành chuỗi non-empty hoặc ``None``."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _deduplicate_entries(entries: list[dict]) -> list[dict]:
    """Loại bỏ các entry trùng citation_key (không phân biệt hoa/thường), giữ lần đầu."""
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

# ---------------------------------------------------------------------------
# Trích xuất từng trường
# ---------------------------------------------------------------------------
def _protect_spans(text: str) -> str:
    """Thay URL/DOI/arXiv ID bằng khoảng trắng để không nhặt năm sai từ chúng.

    Giữ nguyên độ dài chuỗi nên vị trí các match sau đó vẫn dùng được trên văn bản gốc.
    """
    chars = list(text)
    patterns = (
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
    for pattern in patterns:
        for match in pattern.finditer(text):
            for index in range(match.start(), match.end()):
                chars[index] = " "
    return "".join(chars)


def _find_year(raw: str) -> tuple[int | None, tuple[int, int] | None]:
    """Tìm năm xuất bản trong phần văn bản không phải URL/DOI/arXiv ID.

    Returns:
        (năm, span) hoặc (None, None). Ưu tiên năm trong ngoặc hoặc đứng trước dấu câu.
    """
    masked = _protect_spans(raw)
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


def _clean_doi(value: str) -> str | None:
    """Bỏ tiền tố URL/``doi:``/đuôi câu khỏi DOI, giữ dấu ngoặc cân bằng bên trong."""
    doi = _DOI_PREFIX.sub("", value.strip()).rstrip(".,;:")
    while doi.endswith(")") and doi.count("(") < doi.count(")"):
        doi = doi[:-1].rstrip(".,;:")
    return doi or None


def _find_doi(raw: str) -> str | None:
    """Tìm DOI ở các dạng ``doi:``, ``doi.org``, ``\\doi{}`` hoặc DOI trần."""
    match = _DOI_RE.search(raw)
    if match:
        return _clean_doi(match.group("doi"))
    match = _BARE_DOI_RE.search(raw)
    if match:
        return _clean_doi(match.group("doi"))
    return None


def _find_url(raw: str) -> str | None:
    """Tìm URL ở ``\\url{}``, ``\\href{}{}`` hoặc URL trần."""
    match = _URL_COMMAND_RE.search(raw)
    if match:
        return _as_optional(match.group(1))
    match = _HREF_START_RE.search(raw)
    if match:
        href = _read_href(raw, match)
        if href:
            return _as_optional(href[0])
    match = _BARE_URL_RE.search(raw)
    if match:
        return _as_optional(match.group(0).rstrip(".,;:)]}"))
    return None


def _read_href(raw: str, match: re.Match[str]) -> tuple[str, str, int] | None:
    """Đọc đối số URL và nội dung hiển thị của ``\\href`` có ngoặc nhọn lồng nhau."""
    url, end = _read_braced(raw, match.end())
    position = end
    while position < len(raw) and raw[position].isspace():
        position += 1
    if position >= len(raw) or raw[position] != "{":
        return None
    text, end = _read_braced(raw, position + 1)
    return url, text, end


def _replace_hrefs_with_text(raw: str) -> str:
    """Thay ``\\href{url}{text}`` bằng text hiển thị, kể cả khi text có braces lồng nhau."""
    pieces: list[str] = []
    position = 0
    search_position = 0
    while match := _HREF_START_RE.search(raw, search_position):
        href = _read_href(raw, match)
        if href is None:
            search_position = match.end()
            continue
        _, text, end = href
        pieces.extend((raw[position : match.start()], text))
        position = end
        search_position = end
    pieces.append(raw[position:])
    return "".join(pieces)


def _bibinfo_fields(raw: str) -> dict[str, str]:
    """Gom các cặp ``\\bibinfo{field}{value}`` thành dict."""
    fields: dict[str, str] = {}
    authors: list[str] = []
    for match in _BIBINFO_RE.finditer(raw):
        name = match.group(1).strip().lower()
        value, _ = _read_braced(raw, match.end())
        if name == "author":
            if value.strip():
                authors.append(value.strip())
        else:
            fields.setdefault(name, value)
    if authors:
        fields["author"] = " and ".join(authors)
    return fields


def _find_emphasis(raw: str) -> tuple[str, int, int] | None:
    """Tìm tiêu đề được đánh dấu ``\\emph{}`` / ``\\textit{}`` / ``{\\em ...}``.

    Returns:
        (nội dung, vị trí bắt đầu, vị trí kết thúc) hoặc ``None``.
    """
    match = _EMPHASIS_START_RE.search(raw)
    if match:
        inner, end = _read_braced(raw, match.end())
        return inner, match.start(), end

    match = _TEX_EM_START_RE.search(raw)
    if match:
        # {\em Title}: nội dung bắt đầu ngay sau "\em " và kết thúc ở "}" của nhóm.
        inner, end = _read_braced(raw, match.end())
        return inner, match.start(), end
    return None


def _is_escaped(text: str, index: int) -> bool:
    """True nếu ký tự tại ``index`` nằm ngay sau số lẻ dấu ``\\``."""
    backslashes = 0
    position = index - 1
    while position >= 0 and text[position] == "\\":
        backslashes += 1
        position -= 1
    return backslashes % 2 == 1


def _brace_depth_at(text: str, index: int) -> int:
    """Đếm độ sâu ngoặc nhọn (bỏ qua ký tự escape) tại vị trí ``index``."""
    depth = 0
    position = 0
    while position < index:
        char = text[position]
        if char == "\\":
            position += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        position += 1
    return depth


def _find_quoted_span(raw: str) -> tuple[str, int, int] | None:
    """Tìm span title trong cặp nháy, hỗ trợ macro LaTeX và ngoặc lồng.

    Khác với regex cũ, hàm này không cấm ``{}`` bên trong title (ví dụ ``{H}ough``)
    và nhận cả ``\\textquotedblleft ... \\textquotedblright``. Trả ``(nội_dung,
    bắt_đầu, kết_thúc)`` hoặc ``None``.

    Chỉ nhận dấu mở ở mức ngoặc 0 (tránh nhầm dấu nháy trong ``{\\"u}`` hay
    ``{\"Differentiation\"}``), và thử lần lượt từng ứng viên: nếu cặp đầu không
    có dấu đóng thì mới xét cặp kế tiếp.
    """
    candidates: list[tuple[int, str, str]] = []
    for opener, closer in _QUOTE_PAIRS:
        position = 0
        while True:
            found = raw.find(opener, position)
            if found < 0:
                break
            position = found + 1
            if opener != "\\enquote{" and _is_escaped(raw, found):
                continue
            if _brace_depth_at(raw, found) != 0:
                continue
            candidates.append((found, opener, closer))
    candidates.sort(key=lambda item: item[0])

    for start, opener, closer in candidates:
        inner_start = start + len(opener)
        if opener == "\\enquote{":
            inner, end = _read_braced(raw, inner_start)
            return inner, start, end

        # Quét tới closer, bỏ qua ký tự đã escape và không đóng khi còn trong {}.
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


def _author_key(name: str) -> str:
    """Lấy khóa so khớp tác giả: họ nếu có dạng ``Họ, Tên``, ngược lại token cuối."""
    cleaned = _latex_to_text(name)
    part = cleaned.split(",", 1)[0] if "," in cleaned else (cleaned.split()[-1] if cleaned.split() else "")
    return re.sub(r"[^\w]+", "", part.casefold(), flags=re.UNICODE)


_INITIALS_RE = re.compile(r"^(?:[A-Z]\.?(?:\s*[-]?\s*[A-Z]\.?)*)$")
_AUTHOR_INVALID_RE = re.compile(
    r"(?:``|''|https?://|www\.|10\.\d{4,9}/|\barxiv\b|\bpreprint\b)",
    re.IGNORECASE,
)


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
    """True nếu token chỉ gồm chữ viết tắt như ``J.``, ``A.~M.``, ``J.-P.``."""
    cleaned = _latex_to_text(token, strip_period=False).strip()
    return bool(_INITIALS_RE.fullmatch(cleaned))


def _valid_author(name: str) -> bool:
    """Loại tác giả rác sinh ra từ title/venue bị dính vào author segment."""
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
    return name[:-1] if re.search(r"[A-Za-z]{3,}\.$", name) else name  # "Lee." -> "Lee", giữ "J."


def _authors_from_text(text: str) -> list[str]:
    """Tách danh sách tác giả theo ``and``/``&``/``;`` rồi xử lý dạng ``Họ, Tên``."""
    if not text:
        return []
    text = re.sub(r",?\s*\bet\s+al\.?", "", text, flags=re.IGNORECASE)

    out: list[str] = []
    for segment in _split_author_segments(text):
        segment = re.sub(r"^\s*(?:\\?&|and)\s+", "", segment, flags=re.IGNORECASE)
        cleaned = _latex_to_text(segment, strip_period=False)
        cleaned = re.sub(r",?\s*\bet\s+al\.?", "", cleaned, flags=re.IGNORECASE).strip(" ,;&")
        if not cleaned:
            continue
        tokens = [token.strip(" ,;&") for token in cleaned.split(",") if token.strip(" ,;&")]
        if not tokens:
            continue

        pairs: list[str] = []
        if len(tokens) == 2 and not _is_initials(tokens[1]):
            # "Yuksekgonul, Mert" là một tác giả; "Wonjae Kim, Bokyung Son" là hai.
            pairs = tokens if all(" " in token for token in tokens) else [cleaned]
        elif (
            len(tokens) >= 4
            and len(tokens) % 2 == 0
            and all(len(token.split()) == 1 for token in tokens[1::2])
            and not any(_is_initials(token) for token in tokens[1::2])
        ):
            # "Smith, John, Doe, Jane" (tên đầy đủ, không viết tắt).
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
        signature = _author_signature(name)
        if signature in seen:
            continue
        seen.add(signature)
        authors.append(name)
    return authors


def _author_signature(name: str) -> tuple[str, str]:
    """Khóa dedupe tác giả, bỏ qua thứ tự ``J. Smith`` và ``Smith, J.``."""
    cleaned = _latex_to_text(name).casefold()
    cleaned = re.sub(r"[^\w\s,]", " ", cleaned)
    if "," in cleaned:
        surname, _, rest = cleaned.partition(",")
    else:
        tokens = cleaned.split()
        surname, rest = (tokens[-1], " ".join(tokens[:-1])) if tokens else ("", "")
    first = rest.split()[0][0] if rest.split() else ""
    return surname.strip(), first


def _expand_journal_macros(text: str) -> str:
    """Đổi các macro tạp chí AASTeX (``\\mnras``...) sang tên đọc được."""
    return _JOURNAL_MACRO_RE.sub(lambda match: _JOURNAL_MACROS[match.group(0)], text)


def _normalize_arxiv_in_journal(text: str, arxiv_id: str | None = None) -> str:
    """Bỏ category ``[cs]`` và thay ``arXiv preprint`` bằng ID cụ thể nếu có."""
    arxiv_match = _ARXIV_ID_RE.search(text)
    resolved_id = arxiv_match.group("id") if arxiv_match else arxiv_id
    if resolved_id and re.search(r"arxiv\s+preprint", text, re.IGNORECASE):
        return f"arXiv:{resolved_id}"
    text = re.sub(r"\s*\[[a-z\-]+(?:\.[A-Za-z\-]+)?\]\s*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _journal_from_suffix(suffix: str) -> str | None:
    """Lấy tên tạp chí/hội nghị từ phần sau tiêu đề, bỏ năm, trang và URL/DOI."""
    suffix = re.sub(r"\\(?:nolinebreak|linebreak|hspace|vspace)\s*(?:\{[^{}]*\})?", " ", suffix)
    suffix = re.sub(r"\(\s*\)", " ", suffix)
    suffix = _expand_journal_macros(suffix)
    arxiv_match = _ARXIV_ID_RE.search(suffix)
    arxiv_id = arxiv_match.group("id") if arxiv_match else None
    masked = _protect_spans(suffix)
    masked = _YEAR_RE.sub(" ", masked)

    candidates: list[str] = []
    for part in _split_top_level(masked, ","):
        text = _latex_to_text(part).strip(" ,;:.")
        if not text or not re.search(r"[A-Za-z0-9]", text):
            continue
        # Bỏ volume/pages gắn sau tên venue, ví dụ "... processing 44(1)".
        if len(text.split()) > 1:
            text = re.sub(r"\s+\d+\s*(?:\(\d+\))?$", "", text).strip(" ,;:.")
        if not text or not re.search(r"[A-Za-z]", text):
            continue
        if re.fullmatch(r"(?:pp?\.?\s*)?\d+(?:\s*[-–]\s*\d+)?", text, re.IGNORECASE):
            continue
        if re.fullmatch(r"[A-Z]?\d{2,6}[A-Z]?", text):  # page kiểu A33, L18, 018002
            continue
        if re.fullmatch(r"\d+\s*\([^)]*\)", text):  # volume(issue), ví dụ "44(1)"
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
    journal = _normalize_arxiv_in_journal(journal, arxiv_id)
    return journal.strip(" ,;:.") or None


def _split_plain(raw: str) -> tuple[str, str, str]:
    """Tách ``(authors, title, suffix)`` cho ``\\bibitem`` không có ``\\emph``.

    Nhận diện dạng APA (``Lee, B. (2019). Title. Venue.``) và dạng
    ``A. Author. Title. Journal, 2020.``; trả authors rỗng khi không nhận ra.
    """
    raw = raw.strip()
    match = _apa_match(raw)
    if match:
        parts = re.split(r"(?<=[a-z0-9\)])\.\s+", match["rest"], maxsplit=1)
        return match["authors"], parts[0], parts[1] if len(parts) > 1 else ""

    parts = re.split(r"(?<![\s.][A-Z])(?<=[a-z0-9\)])\.\s+", raw)
    if len(parts) >= 3:  # "A. Author. Title. Journal, 2020."
        return parts[0], parts[1], " ".join(parts[2:])
    
    if len(parts) == 2:  # cắt tại chữ viết tắt cuối cùng của danh sách tác giả
        m = re.match(r"^(.*\b[A-Z]\.)\s+(\S.*)$", parts[0], re.DOTALL)
        if m:
            return m[1], m[2], parts[1]
    return "", raw, ""


def _is_valid_title(
    title: str | None,
    authors: list[str] | None = None,
    journal: str | None = None,
) -> bool:
    """Kiểm tra xem chuỗi có thực sự là tiêu đề hợp lệ hay không.

    Loại bỏ các trường hợp trích nhầm số volume/trang (ví dụ "123", "595"),
    năm xuất bản ("2023"), URL, tên tác giả, hoặc tên tạp chí/venue.
    """
    if not title:
        return False
    t = title.strip()
    if len(t) < 2:
        return False
    # Nhãn xuất bản chung, không phải tiêu đề (arXiv preprint, Preprint, arXiv.org:...).
    t_normalized = re.sub(r"[^\w]+", " ", t.casefold(), flags=re.UNICODE).strip()
    if t_normalized in _GENERIC_TITLE_VALUES or _GENERIC_TITLE_RE.match(t):
        return False
    # Chuỗi quá dài thường là title + tác giả + venue bị dồn vào một field.
    if len(t) > 600:
        return False
    # Bài kiểu REVTeX/AAS \bibitem không có title; parser plain-text có thể
    # nhầm họ tên viết tắt (ví dụ "A. A", "M. J") thành title.
    if re.fullmatch(r"(?:[A-Za-z]\.?)(?:\s+[A-Za-z]\.?)+", t):
        return False
    # Thuần chữ số hoặc số kèm dấu ngắt (volume, pages, issue)
    if re.fullmatch(r"[\d\s\(\)\-\–\:\,\.]+", t):
        return False
    # Năm 4 chữ số (ví dụ "2023", "2023a")
    if re.fullmatch(r"(?:18|19|20|21)\d{2}[a-z]?", t, re.IGNORECASE):
        return False
    # URL hoặc DOI
    if re.match(r"^(?:https?://|www\.|doi\s*:|10\.\d{4,9}/)", t, re.IGNORECASE):
        return False
    # Từ viết tắt tập san/trang/thể loại
    if t.lower() in {"pp", "p", "page", "pages", "vol", "volume", "no", "number", "ibid", "al", "et al", "others"}:
        return False
    # Trùng lặp với tác giả
    if authors:
        t_folded = re.sub(r"[^\w]+", "", t.casefold(), flags=re.UNICODE)
        for a in authors:
            a_folded = re.sub(r"[^\w]+", "", a.casefold(), flags=re.UNICODE)
            if t_folded and t_folded == a_folded:
                return False
    # Trùng lặp hoặc chứa tên tạp chí (ví dụ REVTeX "Physical review letters 123")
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


# ---------------------------------------------------------------------------
# Nguồn 1a: .bbl kiểu BibTeX/unsrt với các \newblock
# ---------------------------------------------------------------------------
def _strip_bbl_year_tail(block: str) -> str:
    """Bỏ năm đứng cuối block ( ``Title, 2021.`` → ``Title`` ), giữ năm ở giữa tiêu đề."""
    text = block.strip()
    _, span = _find_year(text)
    if span is None:
        return text
    if text[span[1] :].strip(" \t\r\n,;:.)"):
        return text
    return text[: span[0]].strip(" \t\r\n,;:.")


def _parse_bbl_bibitem(citation_key: str, raw_text: str) -> dict | None:
    r"""Parse riêng ``\bibitem`` có ``\newblock``; trả ``None`` nếu không phải dạng này.

    Với file ``.bbl`` do BibTeX sinh ra, cấu trúc thường là::

        \bibitem{key}
        Authors.
        \newblock Title.
        \newblock {\em Journal}, year.

    Parser chung ``_parse_entry()`` sẽ nhầm ``{\em Journal}`` thành title và tách sai
    tác giả qua dấu phẩy. Ở đây tách theo ``\newblock``: block đầu là tác giả, block
    hợp lệ đầu tiên sau đó là title, các block còn lại là venue/journal.
    """
    source = raw_text.strip()
    blocks = [block.strip() for block in _BBL_NEW_BLOCK_RE.split(source) if block.strip()]
    if len(blocks) < 2:
        return None

    authors = _authors_from_text(_strip_bbl_year_tail(blocks[0]))
    if not authors:
        return None

    year, _ = _find_year(source)
    chosen_index: int | None = None
    title: str | None = None
    for index, block in enumerate(blocks[1:], start=1):
        text = _latex_to_text(_strip_bbl_year_tail(block))
        if text and _is_valid_title(text, authors=authors):
            chosen_index, title = index, text
            break

    # Vẫn là layout \newblock dù không có title thật (một số .bbl chỉ có venue).
    # Trả entry với title=None thay vì rơi về _parse_entry và đoán field bằng dấu phẩy.
    suffix_blocks = [
        block for index, block in enumerate(blocks[1:], start=1) if index != chosen_index
    ]
    suffix = _BBL_PAGES_RE.sub(" ", ", ".join(suffix_blocks))
    journal = _journal_from_suffix(suffix)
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
        "doi": _find_doi(source),
        "journal": journal or None,
        "url": _find_url(source),
    }


def _looks_like_aas(raw_text: str) -> bool:
    """Nhận diện layout AASTeX: tác giả trước năm, journal macro ngay sau năm."""
    if _BIBINFO_RE.search(raw_text):
        return False
    if _find_emphasis(raw_text) is not None or _find_quoted_span(raw_text) is not None:
        return False
    return bool(_AAS_MARKER_RE.search(raw_text))


def _parse_aas_entry(citation_key: str, raw_text: str, entry_type: str = "misc") -> dict | None:
    """Parse layout AASTeX: ``Authors 2015, \\mnras, 449, 65, \\dodoi{...}``.

    AASTeX cố ý bỏ title khỏi ``.bbl``; title để ``None`` thay vì đoán bừa.
    """
    year, span = _find_year(raw_text)
    if year is None or span is None:
        return None
    before = raw_text[: span[0]].strip(" ,;.")
    after = raw_text[span[1] :].strip(" ,;.")
    authors = _authors_from_text(before)
    if not authors:
        return None
    journal = _journal_from_suffix(after)
    return {
        "citation_key": citation_key.strip(),
        "entry_type": entry_type or "misc",
        "title": None,
        "authors": authors,
        "year": year,
        "doi": _find_doi(raw_text),
        "journal": journal,
        "url": _find_url(raw_text),
    }


def _parse_entry(citation_key: str, raw_text: str, entry_type: str = "misc") -> dict:
    """Phân tích một entry từ thân ``\\bibitem`` hoặc một entry ``.bib`` đã tách field."""
    raw_text = _strip_comments(raw_text).strip()
    bibinfo = _bibinfo_fields(raw_text)
    year, year_span = _find_year(raw_text)

    doi = _find_doi(raw_text) or _clean_doi(bibinfo.get("doi", ""))
    url = _find_url(raw_text) or _as_optional(bibinfo.get("url"))
    journal = _latex_to_text(bibinfo.get("journal", "")) or None

    emphasis = _find_emphasis(raw_text)
    quoted = _find_quoted_span(raw_text)

    if bibinfo.get("title"):
        title = _latex_to_text(bibinfo["title"]) or None
        authors_prefix = ""
        suffix = raw_text
    elif quoted is not None:
        quoted_title, quoted_start, quoted_end = quoted
        title = _latex_to_text(quoted_title) or None
        authors_prefix = raw_text[:quoted_start]
        suffix = raw_text[quoted_end:]
    elif not bibinfo.get("title") and (bibinfo.get("journal") or bibinfo.get("volume") or bibinfo.get("pages")):
        # REVTeX / APS style: có \bibinfo journal/volume/pages nhưng cố ý không có title
        title = None
        authors_prefix = bibinfo.get("author", "")
        suffix = raw_text
    elif _looks_like_aas(raw_text):
        aas = _parse_aas_entry(citation_key, raw_text, entry_type)
        if aas is not None:
            return aas
        authors_prefix, title_text, suffix = _split_plain(raw_text)
        title = _latex_to_text(title_text) or None
    elif _apa_match(raw_text):  # APA: chữ nghiêng là venue, không phải title
        authors_prefix, plain_title, suffix = _split_plain(raw_text)
        title = _latex_to_text(plain_title) or None
    elif emphasis is not None:
        inner, start, end = emphasis
        candidate_title = _latex_to_text(inner) or None
        if candidate_title and _is_valid_title(candidate_title, journal=journal):
            title = candidate_title
            authors_prefix = raw_text[:start]
            suffix = raw_text[end:]
        else:
            authors_prefix, title_text, suffix = _split_plain(raw_text)
            title = _latex_to_text(title_text) or None
    else:
        authors_prefix, title_text, suffix = _split_plain(raw_text)
        if not authors_prefix and not suffix:
            # Dạng phẩy "A. Author, Title, Venue, 2020." chưa nhận diện ở trên.
            before_year = raw_text[: year_span[0]] if year_span else raw_text
            segments = _split_top_level(before_year, ",")
            if len(segments) >= 2:
                authors_prefix = segments[0]
                title_text = segments[1]
                suffix = ",".join(segments[2:]) + (raw_text[year_span[1] :] if year_span else "")
        title = _latex_to_text(title_text) or None

    authors = _authors_from_text(bibinfo.get("author") or authors_prefix)
    if journal is None:
        journal = _journal_from_suffix(suffix)
        if journal and not _apa_match(raw_text):
            journal = re.sub(r"^in\s+", "", journal, flags=re.IGNORECASE).strip(" ,;:.")

    # Chuẩn hóa eprint / arXiv trong \bibitem nếu có (giống logic .bib)
    eprint_val = bibinfo.get("eprint")
    if not eprint_val:
        eprint_match = re.search(
            r"(?:\\eprint(?:\s*\[[^\]]*\])?\s*\{([^{}]+)\}|\barXiv:\s*([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?|[a-z\-]+(?:\.[a-z]{2})?/[0-9]{7}(?:v[0-9]+)?))",
            raw_text,
            re.IGNORECASE,
        )
        if eprint_match:
            eprint_val = eprint_match.group(1) or eprint_match.group(2)

    if eprint_val:
        eprint_clean = re.sub(
            r"^(?:arXiv:\s*|https?://arxiv\.org/abs/)", "", eprint_val.strip(), flags=re.IGNORECASE
        )
        if not url:
            url = f"https://arxiv.org/abs/{eprint_clean}"
        if not journal:
            journal = f"arXiv:{eprint_clean}"
        elif "arxiv" not in journal.lower():
            journal = f"{journal}, arXiv:{eprint_clean}"

    if title and not _is_valid_title(title, authors, journal):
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


# ---------------------------------------------------------------------------
# Nguồn 1: \bibitem trong chuỗi LaTeX
# ---------------------------------------------------------------------------
def extract_bibitems(latex: str) -> list[dict]:
    """Trích xuất toàn bộ ``\\bibitem`` từ chuỗi LaTeX đã gộp.

    Args:
        latex: Chuỗi LaTeX (còn nguyên phần References).

    Returns:
        Danh sách entry phẳng theo thứ tự xuất hiện. Mỗi dict có các khóa
        ``citation_key``, ``entry_type``, ``title``, ``authors``, ``year``, ``doi``,
        ``journal``, ``url`` (đúng ``src.schemas.Bibtex`` trừ ``arxiv_id``).
    """
    if not latex:
        return []

    source = _strip_comments(latex.replace("\r\n", "\n").replace("\r", "\n"))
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
                _parse_bbl_bibitem(citation_key, body)
                or _parse_entry(citation_key, body)
            )
    return entries


# ---------------------------------------------------------------------------
# Nguồn 2: file .bib đi kèm
# ---------------------------------------------------------------------------
def _parse_bib_fields(body: str) -> dict[str, str]:
    """Tách các cặp ``field = value`` trong thân một entry ``.bib``."""
    fields: dict[str, str] = {}
    position = 0
    while match := _FIELD_RE.search(body, position):
        name = match.group("name").lower()
        value_start = match.end()
        opener = body[value_start : value_start + 1]
        if opener == "{":
            value, end = _read_braced(body, value_start + 1)
        elif opener == '"':
            value, end = _read_quoted(body, value_start + 1)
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
    authors = _authors_from_text(fields.get("author") or fields.get("editor") or "")
    title = _latex_to_text(fields.get("title", "")) or None
    if title and not _is_valid_title(title):
        title = None
    journal = _latex_to_text(fields.get("journal") or fields.get("booktitle") or "") or None
    if journal:
        journal = _normalize_arxiv_in_journal(journal) or None
    year_text = fields.get("year") or fields.get("date") or ""
    year_match = _YEAR_RE.search(year_text) if year_text else None
    year = int(year_match.group(1)) if year_match else None
    doi = _clean_doi(fields.get("doi", "")) or _find_doi(fields.get("url", ""))
    url = _as_optional(fields.get("url"))

    eprint_val = fields.get("eprint")
    if eprint_val:
        eprint_clean = re.sub(
            r"^(?:arXiv:\s*|https?://arxiv\.org/abs/)", "", eprint_val.strip(), flags=re.IGNORECASE
        )
        if not url:
            url = f"https://arxiv.org/abs/{eprint_clean}"
        if not journal:
            journal = f"arXiv:{eprint_clean}"
        elif "arxiv" not in journal.lower():
            journal = f"{journal}, arXiv:{eprint_clean}"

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


def _read_file(path: Path) -> str:
    """Đọc file văn bản với fallback latin-1 và chuẩn hóa ngắt dòng."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def extract_cited_keys(latex: str) -> set[str]:
    """Trích xuất tất cả các citation keys được sử dụng trong văn bản LaTeX.

    Tìm trong các macro \\cite, \\citep, \\citet, \\nocite, \\autocite, v.v.
    """
    if not latex:
        return set()
    source = _strip_comments(latex)
    keys: set[str] = set()
    for match in _CITE_RE.finditer(source):
        raw_keys = match.group(1)
        for k in raw_keys.split(","):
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
    """Đọc một file ``.bib`` và trả về danh sách entry đã chuẩn hóa.

    Args:
        path: Đường dẫn file ``.bib``.
        filter_keys: Tập các citation_key cần lấy (bỏ qua các entry khác để tối ưu tốc độ).

    Returns:
        Danh sách entry theo thứ tự trong file. Entry ``@comment``/``@string``/
        ``@preamble`` bị bỏ qua.
    """
    text = _strip_bib_comments(_read_file(Path(path)))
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
        body, _ = _read_delimited(text, match.end("open"), open_char, close_char)
        fields = _parse_bib_fields(body)
        entries.append(_entry_from_bib_fields(key, fields, entry_type))
    return entries


def _extract_amsrefs_bibitems(text: str) -> list[dict]:
    """Fallback cho file .bbl sinh bởi gói ``amsrefs`` (``\\bib{key}{type}{...}``)."""
    entries: list[dict] = []
    position = 0
    while match := _AMSREFS_BIB_RE.search(text, position):
        body, end = _read_braced(text, match.end())
        position = max(end, match.end())
        citation_key = match.group("key").strip()
        entry_type = match.group("type").strip().lower() or "misc"
        if citation_key:
            fields = _parse_bib_fields(body)
            entries.append(_entry_from_bib_fields(citation_key, fields, entry_type))
    return entries


def _find_bbl_files(version_dir: Path) -> list[Path]:
    """Tìm các file ``.bbl`` trong thư mục nguồn của version."""
    if not version_dir.is_dir():
        return []
    return sorted(path.resolve() for path in version_dir.rglob("*.bbl") if path.is_file())


def parse_bbl_file(path: str | Path) -> list[dict]:
    """Đọc một file ``.bbl`` và convert ngược về danh sách entry chuẩn hóa.

    Thử trích xuất theo cú pháp ``\\bibitem`` chuẩn trước; nếu không có thì thử
    cú pháp ``amsrefs`` (``\\bib{key}{type}{...}``). Nếu vẫn không tách được thì
    ghi log cảnh báo và trả list rỗng để caller giữ nguyên file ``.bbl`` gốc.
    """
    bbl_path = Path(path)
    raw = bbl_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    entries = extract_bibitems(text)
    if not entries:
        cleaned = _strip_comments(text.replace("\r\n", "\n").replace("\r", "\n"))
        entries = _extract_amsrefs_bibitems(cleaned)

    if not entries:
        logger.warning(
            "%s: không convert được entry nào từ file .bbl, giữ nguyên file .bbl gốc.",
            bbl_path,
        )
    return entries


def _find_bib_files(latex: str, version_dir: Path) -> list[Path]:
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
        # Một số bài không ghi \bibliography nhưng vẫn có refs.bib trong thư mục nguồn.
        paths = sorted(path.resolve() for path in version_dir.rglob("*.bib") if path.is_file())
    return paths


def extract_bibtex(latex: str, version_dir: str | Path | None = None) -> list[dict]:
    """Trích xuất BibTeX từ ``\\bibitem`` trong ``.tex``, file ``.bib``, hoặc fallback sang ``.bbl``.

    Args:
        latex: Chuỗi LaTeX đã gộp.
        version_dir: Thư mục nguồn của version (chứa ``main.tex``, ``refs.bib`` hoặc ``*.bbl``).
            ``None`` thì chỉ đọc ``\\bibitem`` trong ``latex``.

    Returns:
        Danh sách entry đã chuẩn hóa theo schema ``src.schemas.Bibtex`` (trừ ``arxiv_id``).
    """
    entries = extract_bibitems(latex)
    if version_dir is None:
        return _deduplicate_entries(entries)

    vdir = Path(version_dir)
    # 1. Đọc các file .bib
    cited_keys = extract_cited_keys(latex) if latex else None
    filter_keys = cited_keys if (cited_keys and "*" not in cited_keys) else None
    for bib_path in _find_bib_files(latex, vdir):
        entries.extend(parse_bib_file(bib_path, filter_keys=filter_keys))

    # 2. Fallback: thử parse toàn bộ *.bbl (kể cả amsrefs), sau đó mới quét *.tex
    if not entries and vdir.is_dir():
        for bbl_path in _find_bbl_files(vdir):
            entries.extend(parse_bbl_file(bbl_path))

    if not entries and vdir.is_dir():
        for tex_path in sorted(vdir.rglob("*.tex")):
            if not tex_path.is_file():
                continue
            try:
                content = _read_file(tex_path)
                if r"\bibitem" in content:
                    found = extract_bibitems(content)
                    if found:
                        entries.extend(found)
                        break
            except (OSError, UnicodeDecodeError) as exc:
                logger.debug("%s: lỗi đọc file fallback %s: %s", vdir, tex_path, exc)

    return _deduplicate_entries(entries)


def convert_bbl_to_bib(
    version_dir: str | Path,
    out_bib_path: str | Path | None = None,
) -> list[dict]:
    """Convert toàn bộ file ``.bbl`` trong ``version_dir`` sang danh sách entry (và ghi ra ``out_bib_path`` nếu có).

    File ``.bbl`` gốc luôn được giữ nguyên và không ghi đè vào thư mục nguồn ``version_dir``.

    Args:
        version_dir: Thư mục nguồn của một version (ví dụ ``<raw>/2506-00788/v1``).
        out_bib_path: Đường dẫn file ``.bib`` đầu ra (thường nằm ở thư mục ``processed``).
            Nếu ``None``, chỉ trả về danh sách entry đã parse mà không ghi file ra đĩa.

    Returns:
        Danh sách entry đã convert và khử trùng theo ``citation_key``.
    """
    vdir = Path(version_dir)
    entries: list[dict] = []
    for bbl_path in _find_bbl_files(vdir):
        entries.extend(parse_bbl_file(bbl_path))

    entries = _deduplicate_entries(entries)
    if not entries:
        return []

    if out_bib_path is not None:
        target = Path(out_bib_path)
        write_bibtex(entries, target)

    return entries


# ---------------------------------------------------------------------------
# Ghi refs.bib chuẩn hóa
# ---------------------------------------------------------------------------
def _escape_bib_value(value: object) -> str:
    """Escape tối thiểu cho giá trị đã là văn bản thuần sau ``_latex_to_text``."""
    return re.sub(r"(?<!\\)%", r"\\%", str(value)).replace("{", "").replace("}", "")


def format_bibtex_entry(entry: dict, fallback_key: str = "cite1") -> str:
    """Dựng chuỗi một entry BibTeX từ dict đã chuẩn hóa."""
    key = _as_optional(entry.get("citation_key")) or fallback_key
    entry_type = _as_optional(entry.get("entry_type")) or "misc"
    authors = entry.get("authors") or []
    if isinstance(authors, str):
        authors = [authors]
    author_text = " and ".join(str(author) for author in authors if _as_optional(author))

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
    """Ghi danh sách entry ra file ``refs.bib`` (UTF-8, ghi tạm rồi đổi tên).

    Args:
        entries: Các dict entry đã chuẩn hóa (cùng dạng ``extract_bibitems`` trả về).
        path: File đích, thường là ``<version_dir>/refs.bib`` hoặc ``refs.bib`` cấp bài.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        format_bibtex_entry(entry, fallback_key=f"cite{index + 1}") for index, entry in enumerate(entries)
    )

    descriptor, temp_name = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_name, 0o644)
        os.replace(temp_name, target)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


__all__ = [
    "convert_bbl_to_bib",
    "extract_bibitems",
    "extract_bibtex",
    "extract_cited_keys",
    "format_bibtex_entry",
    "parse_bbl_file",
    "parse_bib_file",
    "write_bibtex",
]
