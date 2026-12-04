"""Quét chuỗi LaTeX thành các khối trung gian và làm sạch tiêu đề heading."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from src.m2_parsing.tex.syntax import read_braced

logger = logging.getLogger(__name__)

# Hạng chuẩn của các lệnh heading. Level thật của từng bài được tính động (spec mục 4.1).
HEADING_RANK = {
    "part": 0,
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
    "paragraph": 5,
    "subparagraph": 6,
}
REFERENCE_TITLES = {"references", "reference", "bibliography", "literature cited", "references and notes"}

MATH_ENVS = {"equation", "align", "gather", "multline", "flalign", "eqnarray", "displaymath"}
FLOAT_ENVS = {
    "figure",
    "table",
    "wrapfigure",
    "wraptable",
    "tabular",
    "sidewaysfigure",
    "sidewaystable",
    "longtable",
}
LIST_ENVS = {"itemize", "enumerate", "description"}
SPECIAL_ENVS = {
    "abstract": "Abstract",
    "acknowledgments": "Acknowledgments",
    "acknowledgements": "Acknowledgments",
    "acknowledgment": "Acknowledgments",
    "acknowledgement": "Acknowledgments",
}
# Vùng nguyên văn / không phải văn xuôi: bỏ hẳn, không phân tích bên trong.
DROP_ENVS = {
    "verbatim",
    "lstlisting",
    "minted",
    "rawhtml",
    "comment",
    "thebibliography",
    "tikzpicture",
    "algorithm",
    "algorithmic",
    "filecontents",
}  # fmt: skip

_HEADING_CMD = "|".join(sorted(HEADING_RANK, key=len, reverse=True))
_HEADING = re.compile(rf"\\(?:{_HEADING_CMD})(?![A-Za-z])")
_TOKEN = re.compile(
    rf"""
    (?P<heading>\\(?P<hcmd>{_HEADING_CMD})(?![A-Za-z])\*?\s*(?:\[[^\]]*\])?\s*\{{)
  | (?P<begin>\\begin\{{(?P<env>[A-Za-z]+\*?)\}})
  | (?P<end>\\end\{{[A-Za-z]+\*?\}})
  | (?P<dd>\$\$)
  | (?P<ob>\\\[)
  | (?P<appendix>\\appendix(?![A-Za-z]))
  | (?P<bibcmd>\\(?:bibliography|printbibliography)(?![A-Za-z]))
    """,
    re.VERBOSE,
)
_ITEM_TOKEN = re.compile(
    r"\\begin\{(?:itemize|enumerate|description)\}|\\end\{(?:itemize|enumerate|description)\}|\\item(?![A-Za-z])"
)
_ITEM_LABEL_REMOVE = re.compile(r"^\s*\[[^\]]*\]")

_LABEL_REMOVE = re.compile(r"\\label\s*\{[^{}]*\}")
_TEXORPDFSTRING_RE = re.compile(r"\\texorpdfstring\s*\{")
_TITLE_LINEBREAK_REMOVE = re.compile(r"\\\\|\\newline(?![A-Za-z])")
_TITLE_TEXTCOLOR_RE = re.compile(r"\\(?:textcolor|color)\s*\{[^{}]*\}\s*\{([^{}]*)\}")
_TITLE_TEXT_WRAPPER_RE = re.compile(
    r"\\(?:textbf|textit|emph|textsc|texttt|textrm|textsf|textnormal|textup|textsl|text|underline|mbox)\s*\{([^{}]*)\}"
)

_MINIPAGE_TAIL = re.compile(r"\s*(?:\[[^\]]*\])?(?:\s*\{[^{}]*\})?")
_GENERIC_TAIL = re.compile(r"\s*(?:\[[^\]]*\])?")
_BIB_TAIL = re.compile(r"\s*\{[^{}]*\}")

_ENV_END_CACHE: dict[str, re.Pattern[str]] = {}


@dataclass
class _Block:
    """Khối trung gian sau bước quét: text | heading | formula | figure | list | special | appendix."""

    type: str
    text: str = ""
    rank: int = -1
    children: list = field(default_factory=list)


def _env_end_pattern(name: str) -> re.Pattern[str]:
    """Regex ``\\begin{name}``/``\\end{name}`` được cache theo tên môi trường."""
    pattern = _ENV_END_CACHE.get(name)
    if pattern is None:
        pattern = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
        _ENV_END_CACHE[name] = pattern
    return pattern


def _find_env_end(text: str, pos: int, name: str) -> tuple[int, int, bool]:
    """Tìm ``\\end{name}`` tương ứng, tính cả môi trường cùng tên lồng nhau."""
    pattern = _env_end_pattern(name)
    depth = 1
    for match in pattern.finditer(text, pos):
        depth += 1 if match.group(1) == "begin" else -1
        if depth == 0:
            return match.start(), match.end(), True
    logger.warning("môi trường %s thiếu \\end, tự đóng", name)
    heading = _HEADING.search(text, pos)
    end = heading.start() if heading else len(text)
    return end, end, False


def _normalize_display_math(inner: str) -> str:
    """Chuẩn hóa khối toán ``$$...$$`` hoặc ``\\[...\\]`` về môi trường equation chuẩn."""
    return rf"\begin{{equation}} {inner.strip()} \end{{equation}}"


def _split_items(inner: str) -> list[str]:
    """Cắt phần thân một danh sách thành các mục theo ``\\item`` ở độ sâu 0."""
    depth, cuts = 0, []
    for match in _ITEM_TOKEN.finditer(inner):
        token = match.group(0)
        if token.startswith("\\begin"):
            depth += 1
        elif token.startswith("\\end"):
            depth -= 1
        elif depth == 0:
            cuts.append(match)
    items = []
    for i, match in enumerate(cuts):
        stop = cuts[i + 1].start() if i + 1 < len(cuts) else len(inner)
        body = inner[match.end() : stop]
        items.append(_ITEM_LABEL_REMOVE.sub("", body))
    return items


def parse_blocks(text: str) -> list[_Block]:
    """Quét tuần tự văn bản thành chuỗi khối theo đúng thứ tự xuất hiện."""
    blocks: list[_Block] = []
    pending: list[str] = []
    start = pos = 0

    def take(upto: int) -> None:
        pending.append(text[start:upto])

    def flush() -> None:
        chunk = "".join(pending)
        pending.clear()
        if chunk.strip():
            blocks.append(_Block("text", text=chunk))

    while match := _TOKEN.search(text, pos):
        if match["heading"]:
            take(match.start())
            flush()
            title, end = read_braced(text, match.end())
            blocks.append(_Block("heading", text=title, rank=HEADING_RANK[match["hcmd"]]))
            start = pos = end
        elif match["begin"]:
            env = match["env"]
            base = env.rstrip("*")
            inner_end, after, closed = _find_env_end(text, match.end(), env)
            inner = text[match.end() : inner_end]
            raw = text[match.start() : after]
            if not closed:
                raw = f"{raw.rstrip()}\n\\end{{{env}}}"
            if base in DROP_ENVS:
                take(match.start())
                pending.append("\n\n")
                start = pos = after
            elif base in MATH_ENVS or base in FLOAT_ENVS or base in LIST_ENVS or base in SPECIAL_ENVS:
                take(match.start())
                flush()
                if base in MATH_ENVS:
                    blocks.append(_Block("formula", text=raw))
                elif base in FLOAT_ENVS:
                    blocks.append(_Block("figure", text=raw))
                elif base in LIST_ENVS:
                    blocks.append(_Block("list", children=[parse_blocks(item) for item in _split_items(inner)]))
                else:
                    blocks.append(_Block("special", text=SPECIAL_ENVS[base], children=parse_blocks(inner)))
                start = pos = after
            elif base == "appendices":
                take(match.start())
                flush()
                blocks.append(_Block("appendix"))
                start = pos = match.end()
            else:
                take(match.start())
                tail = (_MINIPAGE_TAIL if base == "minipage" else _GENERIC_TAIL).match(
                    text[match.end() :]
                )
                start = pos = match.end() + (tail.end() if tail else 0)
        elif match["end"]:
            take(match.start())
            start = pos = match.end()
        elif match["dd"] or match["ob"]:
            closer = "$$" if match["dd"] else r"\]"
            close = text.find(closer, match.end())
            if close < 0:
                pos = match.end()
                continue
            take(match.start())
            flush()
            blocks.append(_Block("formula", text=_normalize_display_math(text[match.end() : close])))
            start = pos = close + len(closer)
        elif match["appendix"]:
            take(match.start())
            flush()
            blocks.append(_Block("appendix"))
            start = pos = match.end()
        else:
            take(match.start())
            tail = _BIB_TAIL.match(text[match.end() :])
            start = pos = match.end() + (tail.end() if tail else 0)
    take(len(text))
    flush()
    return blocks


def clean_title(raw: str) -> str:
    """Chuẩn hóa tiêu đề heading (spec mục 4.3), giữ nguyên toán nội dòng."""
    text = _LABEL_REMOVE.sub("", raw)
    while match := _TEXORPDFSTRING_RE.search(text):
        _, after_first = read_braced(text, match.end())
        second_start = text.find("{", after_first)
        if second_start < 0:
            break
        plain, after_second = read_braced(text, second_start + 1)
        text = text[: match.start()] + plain + text[after_second:]
    text = _TITLE_LINEBREAK_REMOVE.sub(" ", text)
    previous = None
    while previous != text:
        previous = text
        text = _TITLE_TEXTCOLOR_RE.sub(r"\1", text)
        text = _TITLE_TEXT_WRAPPER_RE.sub(r"\1", text)
    return " ".join(text.replace("~", " ").split())


def collect_ranks(blocks: list[_Block]) -> set[int]:
    """Gom hạng của mọi lệnh heading thực sự xuất hiện (kể cả trong mục danh sách)."""
    ranks: set[int] = set()
    for block in blocks:
        if block.type == "heading":
            ranks.add(block.rank)
        elif block.type == "special":
            ranks |= collect_ranks(block.children)
        elif block.type == "list":
            for item in block.children:
                ranks |= collect_ranks(item)
    return ranks
