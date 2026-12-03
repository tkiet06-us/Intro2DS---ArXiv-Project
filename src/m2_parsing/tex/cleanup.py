"""Module LaTeX Cleanup & Math Normalization (task P2-05).

Chạy SAU resolver (đã gộp ``\\input``) và TRƯỚC tree / dedup:
1. Xóa lệnh định dạng hiển thị thừa (``\\centering``, ``\\bf``, ``\\vspace{..}``,
   đường kẻ booktabs, tùy chọn float ``[htbp]``...).
2. Chuẩn hóa toán: ``$$..$$`` và ``\\[..\\]`` -> ``\\begin{equation}..\\end{equation}``;
   ``\\(..\\)`` và ``\\begin{math}..\\end{math}`` -> ``$..$``.
3. Xóa comment ``%`` và dọn khoảng trắng thừa; bảo vệ verbatim, vùng toán và escape.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

logger = logging.getLogger(__name__)

_FONT_SWITCHES = (
    "bf", "it", "tt", "sf", "rm", "sc", "sl",
    "bfseries", "itshape", "ttfamily", "sffamily", "rmfamily",
    "scshape", "slshape", "mdseries", "upshape", "normalfont",
)  # fmt: skip
_SIZE_SWITCHES = (
    "tiny", "scriptsize", "footnotesize", "small", "normalsize",
    "large", "Large", "LARGE", "huge", "Huge",
)  # fmt: skip
_LAYOUT_SWITCHES = (
    "centering", "raggedright", "raggedleft", "noindent",
    "newpage", "clearpage", "cleardoublepage", "bigskip", "medskip", "smallskip",
)  # fmt: skip
_FLOAT_ENVS = r"(?:figure|table|sidewaysfigure|sidewaystable)\*?"

_NAME_END = r"(?![A-Za-z@])"
_SP = r"[ \t]*"


def _names(names: tuple[str, ...]) -> str:
    return "|".join(names)


_R_SWITCH = rf"\\(?:{_names(_FONT_SWITCHES + _SIZE_SWITCHES + _LAYOUT_SWITCHES)}){_NAME_END}{_SP}"
_R_SPACING = rf"\\(?:[vh]space\*?{_SP}\{{[^{{}}\n]*\}}|[vh]fill{_NAME_END}){_SP}"
_R_RULE = (
    rf"\\(?:(?:top|mid|bottom)rule{_NAME_END}(?:{_SP}\[[^\]\n]*\])?"
    rf"|cmidrule{_SP}(?:\([^)\n]*\))?{_SP}\{{[^{{}}\n]*\}}){_SP}"
)
_R_ANY = rf"(?:{_R_SWITCH}|{_R_SPACING}|{_R_RULE})"

_ENV_VERBATIM = r"verbatim\*?|lstlisting|minted|rawhtml|comment"
_ENV_MATH = r"equation|align|gather|multline|flalign|eqnarray|displaymath"

_P_VERBATIM = rf"(?P<verbatim>\\begin\{{(?P<vb_name>{_ENV_VERBATIM})\}}.*?\\end\{{(?P=vb_name)\}})"
_P_IFFALSE = r"(?P<iffalse>\\iffalse\b.*?\\fi\b)"
_P_MATHENV = rf"(?P<mathenv>\\begin\{{(?P<me_name>(?:{_ENV_MATH})\*?)\}}.*?\\end\{{(?P=me_name)\}})"
_P_VERB = r"(?P<verb>\\verb\*?(?P<vdelim>[^a-zA-Z0-9]).*?(?P=vdelim))"
_P_URL = r"(?P<url>\\(?:url|path)\{[^{}\n]*\})"
_P_HREF = r"(?P<href>\\href\{[^{}\n]*\}\{[^{}\n]*\})"
_P_INLINECODE = (
    r"(?P<inlinecode>"
    r"\\lstinline(?:\[[^\]\n]*\])?(?:\{[^{}\n]*\}|(?P<cdelim1>[^a-zA-Z0-9{]).*?(?P=cdelim1))"
    r"|\\mintinline(?:\[[^\]\n]*\])?\{[^{}\n]*\}(?:\{[^{}\n]*\}|(?P<cdelim2>[^a-zA-Z0-9{]).*?(?P=cdelim2))"
    r")"
)
_P_LINEBREAK = r"(?P<linebreak>\\\\\*?(?:\[[^\]\n]*\])?)"
_P_ESCAPE = r"(?P<escape>\\[%$&#_{}])"
_P_COMMENT = r"(?P<comment>%[^\n]*(?:\n[ \t]*)?)"
_P_INLINE = r"(?P<inline>\$(?:[^$\\\n]|\\.|\n(?![ \t]*\n))+\$)"

_P_FLOAT = rf"(?P<float>(?P<fl_begin>\\begin\{{{_FLOAT_ENVS}\}}){_SP}\[[!htbpHT]*\])"
_P_FMTLINE = rf"(?P<fmtline>^[ \t]*{_R_ANY}+(?:\n|\Z))"
_P_SPACING = rf"(?P<spacing>{_R_SPACING})"
_P_FMT = rf"(?P<fmt>{_R_SWITCH}|{_R_RULE})"

_S_TRAILING = r"(?P<trailing>[ \t]+(?=\n|\Z))"
_S_BLANK = r"(?P<blank>\n(?:[ \t]*\n){2,})"
_S_MULTISPACE = r"(?P<multispace>(?<=[^ \t\n])[ \t]{2,})"

_TOKEN_RE = re.compile(
    "|".join(
        [
            _P_VERBATIM,
            _P_IFFALSE,
            _P_MATHENV,
            _P_VERB,
            _P_URL,
            _P_HREF,
            _P_INLINECODE,
            r"(?P<dollars>\$\$(?P<dd_body>.*?)\$\$)",
            r"(?P<bracket>\\\[(?P<br_body>.*?)\\\])",
            r"(?P<paren>\\\((?P<pa_body>.*?)\\\))",
            r"(?P<mathbegin>\\begin\{math\}(?P<mb_body>.*?)\\end\{math\})",
            _P_LINEBREAK,
            _P_ESCAPE,
            _P_COMMENT,
            _P_INLINE,
            _P_FLOAT,
            _P_FMTLINE,
            _P_SPACING,
            _P_FMT,
            _S_TRAILING,
            _S_BLANK,
            _S_MULTISPACE,
        ]
    ),
    re.DOTALL | re.MULTILINE,
)

_BALANCE_ENVS = ("figure", "table", "tabular", "equation", "align", "itemize", "thebibliography")
_KEEP = frozenset(
    {
        "verbatim", "iffalse", "mathenv", "linebreak", "escape", "inline",
        "verb", "url", "href", "inlinecode",
    }
)


def _display_to_equation(body: str) -> str | None:
    """Gói thân công thức khối vào môi trường ``equation`` trên một dòng."""
    body = body.strip()
    if not body:
        return None
    return f"\\begin{{equation}} {body} \\end{{equation}}"


def _make_replacer(strip_comments: bool, math_only: bool = False) -> Callable[[re.Match[str]], str]:
    """Tạo hàm thay thế cho ``_TOKEN_RE.sub``, quyết định số phận từng loại token."""

    def replace(match: re.Match[str]) -> str:
        kind = match.lastgroup
        text = match.group(0)

        if kind in _KEEP:
            return text
        if kind == "comment":
            return "" if (strip_comments and not math_only) else text
        if kind == "dollars":
            return _display_to_equation(match.group("dd_body")) or text
        if kind == "bracket":
            return _display_to_equation(match.group("br_body")) or text
        if kind in ("paren", "mathbegin"):
            body = match.group("pa_body" if kind == "paren" else "mb_body").strip()
            return f"${body}$" if body else text
        if math_only:
            return text
        if kind == "float":
            return match.group("fl_begin")
        if kind in ("fmtline", "fmt", "trailing"):
            return ""
        if kind in ("spacing", "multispace"):
            return " "
        if kind == "blank":
            return "\n\n"
        return text

    return replace


def _warn_unbalanced(text: str) -> None:
    """Ghi cảnh báo khi số ``\\begin`` và ``\\end`` của một môi trường không khớp."""
    for env in _BALANCE_ENVS:
        n_begin = len(re.findall(rf"\\begin\{{{env}\*?\}}", text))
        n_end = len(re.findall(rf"\\end\{{{env}\*?\}}", text))
        if n_begin != n_end:
            logger.warning("Môi trường %s lệch thẻ: %d \\begin vs %d \\end", env, n_begin, n_end)
    if text.count("$$") % 2:
        logger.warning("Số lượng '$$' lẻ: có thể có công thức khối thiếu thẻ đóng")


def normalize_math(text: str) -> str:
    """Chuẩn hóa riêng các công thức toán khối và nội dòng."""
    if not text:
        return text
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    return _TOKEN_RE.sub(_make_replacer(strip_comments=False, math_only=True), cleaned)


def cleanup_latex(text: str, *, strip_comments: bool = True) -> str:
    """Làm sạch chuỗi LaTeX đã gộp: xóa định dạng thừa, chuẩn hóa toán, dọn khoảng trắng."""
    if not text:
        return text
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    replacer = _make_replacer(strip_comments)
    for _ in range(5):
        new = _TOKEN_RE.sub(replacer, cleaned)
        if new == cleaned:
            break
        cleaned = new
    _warn_unbalanced(cleaned)
    return cleaned


__all__ = ["cleanup_latex", "normalize_math"]
