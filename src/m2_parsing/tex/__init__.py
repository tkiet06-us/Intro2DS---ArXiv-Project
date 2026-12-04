"""Tiện ích TeX dùng chung, gộp include và làm sạch LaTeX."""

from src.m2_parsing.tex.cleanup import cleanup_latex, normalize_math
from src.m2_parsing.tex.resolver import (
    extract_title,
    find_main_tex,
    resolve_includes,
    resolve_paper,
)
from src.m2_parsing.tex.syntax import (
    brace_depth_at,
    is_escaped,
    read_braced,
    read_delimited,
    read_quoted,
    read_tex_file,
    split_top_level,
    strip_comments,
)

__all__ = [
    "brace_depth_at",
    "cleanup_latex",
    "extract_title",
    "find_main_tex",
    "is_escaped",
    "normalize_math",
    "read_braced",
    "read_delimited",
    "read_quoted",
    "read_tex_file",
    "resolve_includes",
    "resolve_paper",
    "split_top_level",
    "strip_comments",
]
