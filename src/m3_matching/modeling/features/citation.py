"""Ngữ cảnh trích dẫn của một mục BibTeX, lấy từ cây phân cấp M2 (nơi bài báo nhắc tới mục đó).

Cầu nối là ``citation_key``: ``\\cite{key}`` nằm trong ``content`` của element ``sentence``/``figure``.
Hai bước, đều thuần Python (không phụ thuộc pandas):

1. :func:`build_cite_sources` đọc cây M2 của *một* bài (``elements`` + các cạnh ``hierarchy``) và đổi thành
   danh sách :class:`CiteSource`: chỉ giữ element thật sự nằm trong một version nào đó của cây, kèm ngày của
   version *sớm nhất* chứa nó. Bảng ``elements`` đã dedup giữa các version và không có cột version, nên
   chỉ ``hierarchy`` mới cho biết element xuất hiện từ version nào.
2. :func:`build_entry_contexts` gom các nguồn đó theo key của từng entry.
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

#: Loại element M2 mang prose/chú thích có thể chứa ``\\cite`` (bảng được coi là một loại figure ở M2).
#: Kiểm tra lại với cột ``elements.kind`` thực tế nếu tên loại khác.
DEFAULT_CITE_KINDS: tuple[str, ...] = ("sentence", "figure")

#: Giới hạn kích thước ngữ cảnh một entry (entry cite hàng chục lần chỉ cần vài câu đầu).
MAX_CONTEXT_SENTENCES = 12
MAX_CONTEXT_CHARS = 2000

_LATEX_ACCENT = re.compile(r"""\\["'`^~=.]\s*\{?\s*([A-Za-z])\s*\}?""")
_CAPITALIZED_WORD = re.compile(r"[A-Z][A-Za-z\-]+")
_MULTI_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class EntryContext:
    """Ngữ cảnh trích dẫn của một entry; ``repr`` ổn định nên dùng được trong khóa cache tensor.

    ``text``: các câu cite entry, đã bỏ lệnh ``\\cite`` (rỗng nếu entry không được cite trong thân bài).
    ``cite_date``: ngày của version *đầu tiên* cite entry, dạng ISO ("2023-06-01"; "2023-06" hay "2023"
    cũng được). Có thể đặt ngày v1 của bài cho entry không có câu cite: khi đó ``text`` rỗng nhưng
    ``temporal_feasible`` vẫn tính được.
    """

    text: str = ""
    cite_date: str | None = None


@dataclass(frozen=True)
class CiteSource:
    """Một element ``sentence``/``figure`` của cây M2 và ngày của version chứa nó."""

    content: str
    date: str | None = None


def capitalized_names(text: str) -> frozenset[str]:
    """Các từ viết hoa trong ``text`` (bỏ dấu, chữ thường): ứng viên tên riêng như "Vaswani", "He".

    Chỉ lấy từ viết hoa để họ ngắn trùng đại từ ("He", "Li") không khớp với "he" trong câu thường.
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
    """Ngày của version sớm nhất (theo số version) mà có ngày đọc được.

    Version đầu thiếu ngày thì lùi sang version sau gần nhất có ngày: ngày muộn hơn chỉ làm ràng buộc
    thời gian *lỏng* hơn, còn lấy ngày sớm hơn sự thật sẽ loại nhầm ref đúng.
    """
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
    """Dựng nguồn ngữ cảnh cho MỘT bài từ cây phân cấp M2.

    ``elements``: ``element_id -> (kind, content)`` của bài (bảng ``elements``).
    ``edges``: các bộ ``(version, element_id, parent_id)`` của bài (bảng ``hierarchy``).
    ``version_dates``: ``version -> ngày ISO`` (thường từ bảng papers của M1).

    Chỉ element có mặt trong ``edges`` được lấy (element mồ côi, tức version parse lỗi hay mục References bị
    loại, bị bỏ). Element dùng chung nhiều version chỉ trả một lần, mang ngày version sớm nhất chứa nó.
    Thứ tự trả về là thứ tự tự nhiên của ``element_id``: hierarchy không có cột vị trí, nên đây chỉ là xấp xỉ
    thứ tự tài liệu nếu phần phân biệt của id được đánh số tăng dần khi parse.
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
    """Gom ngữ cảnh theo ``keys`` (cùng thứ tự ``entries`` của bài); ``None`` nếu không có gì để nói.

    Mỗi element nhắc tới key nào thì được thêm vào ngữ cảnh của key đó (lệnh cite bị bỏ, khoảng trắng gộp,
    câu trùng chỉ giữ một). ``cite_date`` là ngày sớm nhất trong các element cite key. ``default_date``
    (thường là ngày v1 của bài) dùng cho key không có element nào, để ràng buộc thời gian vẫn tính được.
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