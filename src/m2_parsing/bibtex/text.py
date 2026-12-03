"""Chuyển đổi macro LaTeX, dấu phụ Unicode, ``\\href`` và macro tạp chí sang văn bản thuần."""

from __future__ import annotations

import re
import unicodedata

from src.m2_parsing.tex.syntax import read_braced

_BIBINFO_RE = re.compile(r"\\(?:bibinfo|bibfield)\s*\{([^{}]+)\}\s*\{", re.IGNORECASE)
_HREF_START_RE = re.compile(r"\\href\s*\{", re.IGNORECASE)
_FORMAT_START_RE = re.compile(
    r"\\(?:emph|textit|textbf|textsc|texttt|textrm|textsf|textnormal|textup|textsl|text|underline|mbox|url|enquote)\s*\{",
    re.IGNORECASE,
)
_COMMAND_RE = re.compile(r"\\[A-Za-z@]+\*?")
_LINEBREAK_RE = re.compile(r"\\\\(?:\[[^\]]*\])?")
_WHITESPACE_RE = re.compile(r"\s+")

_LATEX_ESCAPES = {
    r"\&": "&",
    r"\%": "%",
    r"\$": "$",
    r"\#": "#",
    r"\_": "_",
    r"\ ": " ",
    "~": " ",
    "---": "—",
    "--": "–",
}

_ACCENT_MAP = {
    '"': "\u0308",
    "'": "\u0301",
    "^": "\u0302",
    "`": "\u0300",
    "~": "\u0303",
    "=": "\u0304",
    ".": "\u0307",
    "c": "\u0327",
    "v": "\u030c",
    "H": "\u030b",
    "u": "\u0306",
    "r": "\u030a",
    "k": "\u0328",
    "d": "\u0323",
    "b": "\u0331",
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
_SPECIAL_LATEX_RE = re.compile(
    "("
    + "|".join(re.escape(k) for k in sorted(_SPECIAL_LATEX_MACROS, key=len, reverse=True))
    + r")(?![a-zA-Z])\s*"
)
_DOTLESS_IJ_RE = re.compile(r"\\([ij])\b")
_ACCENT_RE = re.compile(
    r"""\\(?:(["'^`~=.])\s*\{?\s*([a-zA-Z]|\\[ij]\b)\s*\}?|([cvHurkdb])\s*\{\s*([a-zA-Z]|\\[ij]\b)\s*\}|([cvHurkdb])\s+([a-zA-Z]))"""
)

# Macro tạp chí AASTeX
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


def read_href(raw: str, match: re.Match[str]) -> tuple[str, str, int] | None:
    """Đọc đối số URL và nội dung hiển thị của ``\\href`` có ngoặc nhọn lồng nhau."""
    url, end = read_braced(raw, match.end())
    position = end
    while position < len(raw) and raw[position].isspace():
        position += 1
    if position >= len(raw) or raw[position] != "{":
        return None
    text, end = read_braced(raw, position + 1)
    return url, text, end


def replace_hrefs_with_text(raw: str) -> str:
    """Thay ``\\href{url}{text}`` bằng text hiển thị, kể cả khi text có braces lồng nhau."""
    pieces: list[str] = []
    position = 0
    search_position = 0
    while match := _HREF_START_RE.search(raw, search_position):
        href = read_href(raw, match)
        if href is None:
            search_position = match.end()
            continue
        _, text, end = href
        pieces.extend((raw[position : match.start()], text))
        position = end
        search_position = end
    pieces.append(raw[position:])
    return "".join(pieces)


def replace_latex_accents(text: str) -> str:
    """Chuyển các macro dấu TeX và ký tự đặc biệt sang ký tự Unicode tương ứng."""
    text = _SPECIAL_LATEX_RE.sub(lambda m: _SPECIAL_LATEX_MACROS[m.group(1)], text)
    text = _DOTLESS_IJ_RE.sub(r"\1", text)

    def sub_accent(m: re.Match) -> str:
        accent_char = m.group(1) or m.group(3) or m.group(5)
        base_char = m.group(2) or m.group(4) or m.group(6)
        base_char = base_char.removeprefix("\\")
        combining = _ACCENT_MAP.get(accent_char)
        if combining:
            return unicodedata.normalize("NFC", base_char + combining)
        return base_char

    return unicodedata.normalize("NFC", _ACCENT_RE.sub(sub_accent, text))


def latex_to_text(text: str, *, strip_period: bool = True) -> str:
    """Chuyển các macro định dạng thường gặp và escape TeX thành văn bản đọc được."""
    text = replace_latex_accents(text)

    while match := _BIBINFO_RE.search(text):
        value, end = read_braced(text, match.end())
        text = text[: match.start()] + value + text[end:]

    text = replace_hrefs_with_text(text)

    while match := _FORMAT_START_RE.search(text):
        inner, end = read_braced(text, match.end())
        text = text[: match.start()] + inner + text[end:]

    text = _LINEBREAK_RE.sub(" ", text)
    text = text.replace(r"\textquotedblleft", "“").replace(r"\textquotedblright", "”")
    text = text.replace(r"\textquoteleft", "‘").replace(r"\textquoteright", "’")
    text = text.replace(r"\{", "\x01").replace(r"\}", "\x02")
    for latex, plain in _LATEX_ESCAPES.items():
        text = text.replace(latex, plain)
    text = _COMMAND_RE.sub(" ", text)
    text = text.replace("{", "").replace("}", "")
    text = text.replace("\x01", "{").replace("\x02", "}")
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip(" \t\r\n,;." if strip_period else " \t\r\n,;")


def expand_journal_macros(text: str) -> str:
    """Đổi các macro tạp chí AASTeX (``\\mnras``...) sang tên đọc được."""
    return _JOURNAL_MACRO_RE.sub(lambda match: _JOURNAL_MACROS[match.group(0)], text)
