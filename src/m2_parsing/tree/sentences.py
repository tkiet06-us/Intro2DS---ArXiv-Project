"""Tách câu văn xuôi LaTeX (spec mục 5.1), bảo vệ toán nội dòng, trích dẫn và viết tắt."""

from __future__ import annotations

import re

_PROTECT = re.compile(
    r"\$(?:\\.|[^$\\])+\$"
    r"|\\\(.*?\\\)"
    r"|\\href\s*\{[^{}]*\}\s*\{[^{}]*\}"
    r"|\\(?:cite[a-zA-Z]*|ref|eqref|autoref|cref|Cref|url|footnote)\*?(?:\[[^\]]*\])*\{[^{}]*\}",
    re.DOTALL,
)
_ABBREV = re.compile(
    r"\b(?:i\.e|e\.g|et al|cf|vs|Figs?|Eqns?|Eqs?|Sec|Secs|Sect|Refs?|Thms?|Lems?|Props?|Defs?|Cors?|Tab|Tabs|Alg|Nos?|Vols?|pp|Chaps?|etc|resp|approx)\."
)
_INITIAL = re.compile(r"(?<![A-Za-z$])[A-Z]\.(?=\s[A-Z])")
_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)|(?<![\w)])\.(?=\d)")
_BOUNDARY = re.compile(r"(?<=[.?!])((?:''|[)\]}\"'])*)\s+(?=[A-Z\x00\x01\\$])")
_DOT = "\x01"

_TOKEN_RESTORE = re.compile(r"\x00(\d+)\x00")
_ROW_BREAK_REMOVE = re.compile(r"\\\\(?:\[[^\]]*\])?")
_COMMAND_ONLY = re.compile(r"\\[A-Za-z@]+\*?")
_HAS_TEXT = re.compile(r"[A-Za-z0-9\\$]")
_LABEL_REMOVE = re.compile(r"\\label\s*\{[^{}]*\}")
_LAYOUT_WORDS_REMOVE = re.compile(
    r"\\(?:noindent|medskip|bigskip|smallskip|newpage|clearpage|tableofcontents)(?![A-Za-z])"
)
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n|\\par(?![A-Za-z])")


def _split_paragraph(paragraph: str) -> list[str]:
    """Tách một đoạn (đã gộp dòng) thành các câu, không cắt trong toán, ``\\cite``, viết tắt, số thập phân."""
    tokens: list[str] = []

    def protect(match: re.Match) -> str:
        tokens.append(match.group(0))
        return f"\x00{len(tokens) - 1}\x00"

    masked = _PROTECT.sub(protect, paragraph)
    masked = _ABBREV.sub(lambda m: m.group(0).replace(".", _DOT), masked)
    masked = _INITIAL.sub(lambda m: m.group(0).replace(".", _DOT), masked)
    masked = _DECIMAL.sub(_DOT, masked)

    pieces, last = [], 0
    for match in _BOUNDARY.finditer(masked):
        pieces.append(masked[last : match.end(1)])
        last = match.end()
    pieces.append(masked[last:])

    sentences = []
    for piece in pieces:
        piece = _TOKEN_RESTORE.sub(
            lambda m: tokens[int(m.group(1))], piece.replace(_DOT, ".")
        )
        piece = _ROW_BREAK_REMOVE.sub(" ", piece).strip()
        if _COMMAND_ONLY.fullmatch(piece):
            continue
        if _HAS_TEXT.search(piece):
            sentences.append(piece)
    return sentences


def split_sentences(chunk: str) -> list[str]:
    """Tách một khối văn xuôi thành các câu; ngắt đoạn (dòng trống, ``\\par``) luôn ngắt câu."""
    chunk = _LABEL_REMOVE.sub("", chunk)
    chunk = _LAYOUT_WORDS_REMOVE.sub(" ", chunk)
    chunk = chunk.replace("~", " ")
    sentences: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(chunk):
        paragraph = " ".join(paragraph.split())
        if paragraph:
            sentences.extend(_split_paragraph(paragraph))
    return sentences


__all__ = ["split_sentences"]
