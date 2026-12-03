"""Tiền xử lý LaTeX trước khi quét block: macro an toàn, pseudo-heading và cắt preamble."""

from __future__ import annotations

import re

from src.m2_parsing.tex.syntax import read_braced, strip_comments
from src.m2_parsing.tree.blocks import REFERENCE_TITLES

_METADATA_CMDS = (
    "title",
    "author",
    "date",
    "thanks",
    "affiliation",
    "email",
    "address",
    "institute",
    "keywords",
    "pacs",
)

_COMMAND_DEF = re.compile(
    r"\\(?:new|re)command\s*\{\s*\\(?P<name>[A-Za-z@]+)\s*\}(?:\s*\[(?P<n>\d+)\])?\s*\{"
)
_HEADING_WRAPPER = re.compile(
    r"\\(?P<kind>section|subsection|subsubsection|paragraph|subparagraph)(?![A-Za-z])\*?\s*\{\s*#1\s*\}"
)
_BOLD_PSEUDO_HEADING = re.compile(
    r"(?m)^[ \t]*(?:\\noindent[ \t]*)?\\textbf[ \t]*\{[ \t]*(?P<title>[^{}]{3,120}?)[ \t]*\}[ \t]*$"
)
_REVTEX_HEADING = re.compile(
    r"(?m)^[ \t]*\\(?:textit|emph)[ \t]*\{[ \t]*(?P<title>[^{}]{3,120}?\.---)[ \t]*\}"
)

_IF_FALSE_REMOVE = re.compile(r"\\iffalse.*?\\fi(?![A-Za-z])", re.DOTALL)
_BEGIN_DOCUMENT_RE = re.compile(r"\\begin\{document\}")
_END_DOCUMENT_RE = re.compile(r"\\end\{document\}")
_MAKETITLE_REMOVE = re.compile(r"\\maketitle(?![A-Za-z])")
_DOT_DASH_END = re.compile(r"\.---$")

_MACRO_TEXTCOLOR_RE = re.compile(r"\\textcolor\s*\{[^{}]*\}\s*\{([^{}]*)\}")
_MACRO_TEXT_WRAPPER_RE = re.compile(
    r"\\(?:textbf|textit|emph|textsc|texttt|textrm|textsf|textnormal|textup|textsl|text)\s*\{([^{}]*)\}"
)
_MACRO_SPACING_REMOVE = re.compile(r"\\(?:vspace|hspace)\s*\{[^{}]*\}")
_MACRO_LAYOUT_REMOVE = re.compile(r"\\(?:noindent|quad|qquad|centering)\b")

_REMOVE_CMD_CACHE: dict[str, re.Pattern[str]] = {}
_MACRO_CALL_CACHE: dict[str, re.Pattern[str]] = {}


def _remove_command_pattern(command: str) -> re.Pattern[str]:
    pattern = _REMOVE_CMD_CACHE.get(command)
    if pattern is None:
        pattern = re.compile(rf"\\{command}(?![A-Za-z])\s*(?:\[[^\]]*\])?\s*\{{")
        _REMOVE_CMD_CACHE[command] = pattern
    return pattern


def _macro_call_pattern(name: str) -> re.Pattern[str]:
    pattern = _MACRO_CALL_CACHE.get(name)
    if pattern is None:
        pattern = re.compile(rf"\\{re.escape(name)}(?![A-Za-z@])\s*\{{")
        _MACRO_CALL_CACHE[name] = pattern
    return pattern


def _remove_command(text: str, command: str) -> str:
    """Xóa mọi lệnh ``\\command[...]{...}`` cùng đối số (có ngoặc lồng nhau)."""
    pattern = _remove_command_pattern(command)
    while match := pattern.search(text):
        _, end = read_braced(text, match.end())
        text = text[: match.start()] + text[end:]
    return text


def _safe_macro_defs(text: str) -> tuple[dict[str, str], set[str]]:
    """Tìm macro một đối số an toàn: wrapper heading và wrapper trong suốt."""
    headings: dict[str, str] = {}
    identities: set[str] = set()
    for match in _COMMAND_DEF.finditer(text):
        if int(match.group("n") or 0) != 1:
            continue
        body, _ = read_braced(text, match.end())
        stripped = _MACRO_TEXTCOLOR_RE.sub(r"\1", body)
        stripped = _MACRO_TEXT_WRAPPER_RE.sub(r"\1", stripped)
        stripped = _MACRO_SPACING_REMOVE.sub("", stripped)
        stripped = _MACRO_LAYOUT_REMOVE.sub("", stripped)
        flat = " ".join(stripped.split())
        if "#1" not in flat:
            continue
        heading = _HEADING_WRAPPER.fullmatch(flat) if flat.count("#1") == 1 else None
        if heading:
            headings[match.group("name")] = heading.group("kind")
        elif flat == "#1":
            if re.search(r"paragraph|section|heading|subhead", match.group("name"), re.IGNORECASE):
                headings[match.group("name")] = "paragraph"
            else:
                identities.add(match.group("name"))
        elif re.fullmatch(r"\\if[A-Za-z@]+\s*#1\s*\\else\s*#1\s*\\fi", flat):
            identities.add(match.group("name"))
    return headings, identities


def expand_safe_macros(text: str) -> str:
    """Expand có chừng mực các macro định nghĩa trong preamble trước khi dựng cây."""
    headings, identities = _safe_macro_defs(text)
    names = sorted(headings.keys() | identities, key=len, reverse=True)
    if not names:
        return text
    for _ in range(5):
        current = text
        changed = False
        for name in names:
            pattern = _macro_call_pattern(name)
            pieces: list[str] = []
            pos = 0
            hit = False
            while match := pattern.search(current, pos):
                inner, end = read_braced(current, match.end())
                pieces.append(current[pos : match.start()])
                if name in headings:
                    pieces.append(f"\\{headings[name]}{{{inner}}}")
                else:
                    pieces.append(inner)
                pos = end
                hit = True
            if hit:
                pieces.append(current[pos:])
                current = "".join(pieces)
                changed = True
        if not changed:
            break
        text = current
    return text


def convert_bold_pseudo_headings(text: str) -> str:
    """Chuyển dòng ``\\noindent\\textbf{1.2 Title.}`` độc lập thành heading."""
    return _BOLD_PSEUDO_HEADING.sub(lambda m: f"\\subsubsection{{{m.group('title').strip()}}}", text)


def convert_revtex_headings(text: str) -> str:
    """Chuyển heading kiểu REVTeX ``\\textit{Introduction.---}`` sang ``\\section``."""

    def repl(match: re.Match[str]) -> str:
        title = _DOT_DASH_END.sub("", match.group("title").strip())
        if title.casefold().startswith("acknowledg") or title.casefold() in REFERENCE_TITLES:
            return match.group(0)
        return f"\\section{{{title}}}"

    return _REVTEX_HEADING.sub(repl, text)


def prepare_body(latex: str, *, already_stripped: bool = False) -> str:
    """Lấy phần thân văn bản: bỏ comment, preamble, phần sau ``\\end{document}``, metadata tác giả."""
    text = latex if already_stripped else strip_comments(latex)
    text = _IF_FALSE_REMOVE.sub(" ", text)
    begin = _BEGIN_DOCUMENT_RE.search(text)
    if begin:
        text = text[begin.end() :]
    end = _END_DOCUMENT_RE.search(text)
    if end:
        text = text[: end.start()]
    for command in _METADATA_CMDS:
        text = _remove_command(text, command)
    text = _remove_command(text, "bibliographystyle")
    return _MAKETITLE_REMOVE.sub(" ", text)
