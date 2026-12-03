"""Ngữ cảnh trích dẫn của một mục BibTeX: các câu trong cây M2 có ``\\cite{key}`` trỏ tới mục đó.

:func:`build_cite_sources` lấy element ``sentence``/``figure`` của một bài kèm ngày version sớm nhất chứa
nó (chỉ ``hierarchy`` biết element thuộc version nào); :func:`build_entry_contexts` gom chúng theo key.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from src.m3_matching.modeling.features.text import parse_date_bounds

# \cite, \citep, \citet, \citealp, \Citep, \textcite, \parencite, \cite*, kèm tối đa hai [tùy chọn].
CITE_RE = re.compile(r"\\[A-Za-z]*cite[A-Za-z]*\*?(?:\s*\[[^\]]*\]){0,2}\s*\{(?P<keys>[^}]*)\}")

#: Loại element M2 có thể chứa ``\\cite`` (bảng được M2 xếp chung loại figure).
DEFAULT_CITE_KINDS: tuple[str, ...] = ("sentence", "figure")

#: Giới hạn kích thước ngữ cảnh một entry (vài câu đầu là đủ).
MAX_CONTEXT_SENTENCES = 12
MAX_CONTEXT_CHARS = 2000

_LATEX_ACCENT = re.compile(r"""\\["'`^~=.]\s*\{?\s*([A-Za-z])\s*\}?""")
_CAPITALIZED_WORD = re.compile(r"[A-Z][A-Za-z\-]+")
_MULTI_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class EntryContext:
    """Ngữ cảnh trích dẫn của một entry; ``repr`` ổn định nên dùng được trong khóa cache tensor.

    ``text``: các câu cite entry, đã bỏ lệnh ``\\cite`` (rỗng nếu không có câu nào).
    ``cite_date``: ngày ISO của version đầu tiên cite entry (hoặc ngày v1 của bài khi không có câu cite).
    """

    text: str = ""
    cite_date: str | None = None


@dataclass(frozen=True)
class CiteSource:
    """Một element ``sentence``/``figure`` của cây M2 và ngày của version chứa nó."""

    content: str
    date: str | None = None


def capitalized_names(text: str) -> frozenset[str]:
    """Các từ viết hoa trong ``text`` (bỏ dấu, đưa về chữ thường): ứng viên tên riêng như "Vaswani".

    Chỉ lấy từ viết hoa để họ trùng đại từ ("He") không khớp với "he" trong câu thường.
    """
    text = _LATEX_ACCENT.sub(r"\1", text).replace("{", "").replace("}", "")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return frozenset(m.group(0).lower().strip("-") for m in _CAPITALIZED_WORD.finditer(text))


def _date_key(raw: str | None):
    """Khóa sắp xếp theo đầu muộn nhất của khoảng ngày; ngày không đọc được xếp sau cùng."""
    bounds = parse_date_bounds(raw)
    return (1, None) if bounds is None else (0, bounds[1])


def _natural_key(element_id: str) -> list:
    """Khóa sắp xếp tự nhiên: "p#s2" < "p#s10" (phần chữ số so sánh như số)."""
    return [int(tok) if i % 2 else tok for i, tok in enumerate(re.split(r"(\d+)", element_id))]


def _first_known_date(versions: Sequence[int], version_dates: Mapping[int, str | None]) -> str | None:
    """Ngày của version sớm nhất có ngày; thiếu thì lùi sang version sau (ràng buộc lỏng hơn, không loại nhầm)."""
    for v in versions:
        if version_dates.get(v):
            return version_dates[v]
    return None


def build_cite_sources(
    elements: Mapping[str, tuple[str, str | None]],
    edges: Iterable[tuple[int, str, str]],
    version_dates: Mapping[int, str | None],
    *,
    kinds: Sequence[str] = DEFAULT_CITE_KINDS,
) -> list[CiteSource]:
    """Nguồn ngữ cảnh của MỘT bài: ``elements`` (``id -> (kind, content)``), ``edges`` ``(version, id, parent)``.

    Chỉ lấy element có trong ``edges``; element dùng chung nhiều version trả một lần với ngày version sớm
    nhất. Thứ tự theo ``element_id`` (sắp tự nhiên), xấp xỉ thứ tự trong bài.
    """
    versions_of: dict[str, set[int]] = defaultdict(set)
    for version, element_id, _parent_id in edges:
        versions_of[element_id].add(int(version))
    out: list[CiteSource] = []
    for element_id in sorted(versions_of, key=_natural_key):
        item = elements.get(element_id)
        if item is None:
            continue
        kind, content = item
        if kind in kinds and content:
            out.append(CiteSource(content, _first_known_date(sorted(versions_of[element_id]), version_dates)))
    return out


def build_entry_contexts(
    keys: Sequence[str],
    sources: Iterable[CiteSource],
    *,
    default_date: str | None = None,
    cite_re: re.Pattern[str] = CITE_RE,
    max_sentences: int = MAX_CONTEXT_SENTENCES,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> list[EntryContext | None]:
    """Ngữ cảnh theo ``keys`` (cùng thứ tự ``entries``); ``None`` khi không có câu cite lẫn ngày.

    Câu bỏ lệnh cite, gộp khoảng trắng, bỏ trùng. ``cite_date`` = ngày sớm nhất trong các câu cite key;
    key không có câu nào dùng ``default_date`` (ngày v1 của bài).
    """
    wanted = set(keys)
    sentences: dict[str, list[str]] = {}
    first_date: dict[str, str | None] = {}
    for src in sources:
        cited = {k.strip() for m in cite_re.finditer(src.content) for k in m["keys"].split(",")} & wanted
        if not cited:
            continue
        text = _MULTI_SPACE.sub(" ", cite_re.sub(" ", src.content)).strip()
        for key in cited:
            bucket = sentences.setdefault(key, [])
            if text and text not in bucket:
                bucket.append(text)
            if key not in first_date or _date_key(src.date) < _date_key(first_date[key]):
                first_date[key] = src.date
    out: list[EntryContext | None] = []
    for key in keys:
        text = " ".join(sentences.get(key, [])[:max_sentences])[:max_chars]
        cite_date = first_date.get(key) or default_date
        out.append(EntryContext(text, cite_date) if text or cite_date else None)
    return out