"""Tiện ích cú pháp TeX/BibTeX mức thấp dùng chung cho resolver, tree, bibtex và cleanup."""

from __future__ import annotations

import re
from pathlib import Path

from src.common.utils_io import read_text_fallback

# Mỗi dòng: gom phần trước dấu % chưa bị escape.
_COMMENT_LINE = re.compile(r"^((?:[^%\\\n]|\\.)*)%.*$", re.MULTILINE)


def strip_comments(text: str) -> str:
    """Xóa comment ``%...`` đến hết dòng, giữ nguyên ``\\%``.

    Args:
        text: Mã nguồn LaTeX thô.

    Returns:
        Văn bản không còn comment (ký tự xuống dòng được giữ lại).
    """
    return _COMMENT_LINE.sub(r"\1", text)


def read_tex_file(path: Path | str) -> str:
    """Đọc file ``.tex``/``.bib``/``.bbl`` chịu lỗi mã hóa (UTF-8, fallback latin-1) và chuẩn hóa ``\\n``."""
    return read_text_fallback(path)


def read_delimited(
    text: str, start: int, open_char: str = "{", close_char: str = "}"
) -> tuple[str, int]:
    """Đọc nội dung giữa cặp ngoặc, tính cả ngoặc lồng nhau.

    Args:
        text: Chuỗi nguồn.
        start: Vị trí ngay sau ngoặc mở.
        open_char: Ký tự mở (mặc định ``{``).
        close_char: Ký tự đóng (mặc định ``}``).

    Returns:
        ``(nội dung bên trong, vị trí ngay sau ngoặc đóng)``. Thiếu ngoặc đóng thì lấy đến hết.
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


def read_braced(text: str, start: int) -> tuple[str, int]:
    """Đọc đối số ``{...}`` có lồng nhau; ``start`` là vị trí ngay sau ``{``."""
    return read_delimited(text, start, "{", "}")


def read_quoted(text: str, start: int) -> tuple[str, int]:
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


def split_top_level(text: str, separator: str = ",") -> list[str]:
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


def is_escaped(text: str, index: int) -> bool:
    """True nếu ký tự tại ``index`` nằm ngay sau số lẻ dấu ``\\``."""
    backslashes = 0
    position = index - 1
    while position >= 0 and text[position] == "\\":
        backslashes += 1
        position -= 1
    return backslashes % 2 == 1


def brace_depth_at(text: str, index: int) -> int:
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


__all__ = [
    "brace_depth_at",
    "is_escaped",
    "read_braced",
    "read_delimited",
    "read_quoted",
    "read_tex_file",
    "split_top_level",
    "strip_comments",
]
