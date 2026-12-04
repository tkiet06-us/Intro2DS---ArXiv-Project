"""Tree Builder: dựng cây phân cấp của một version từ chuỗi LaTeX đã gộp."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import ClassVar, NamedTuple

from src.m2_parsing.tex.resolver import extract_title, resolve_paper
from src.m2_parsing.tex.syntax import strip_comments
from src.m2_parsing.tree.blocks import (
    HEADING_RANK,
    REFERENCE_TITLES,
    _Block,
    clean_title,
    collect_ranks,
    parse_blocks,
)
from src.m2_parsing.tree.macros import (
    convert_bold_pseudo_headings,
    convert_revtex_headings,
    expand_safe_macros,
    prepare_body,
)
from src.m2_parsing.tree.sentences import split_sentences
from src.schemas import Element, Hierarchy, Kind, make_element_id


class ParsedNode(NamedTuple):
    """Một nút của cây một version (chưa gắn element_id toàn cục)."""

    local_id: str
    kind: Kind
    content: str
    parent: str | None


class _Builder:
    """Dựng danh sách ParsedNode từ chuỗi khối bằng ngăn xếp (spec mục 4.2)."""

    _PREFIX: ClassVar[dict[Kind, str]] = {
        Kind.HEADING: "h",
        Kind.SENTENCE: "s",
        Kind.FORMULA: "f",
        Kind.FIGURE: "fig",
        Kind.ITEMIZE: "list",
        Kind.ITEM: "it",
    }

    def __init__(self, version: int, levels: dict[int, int], title: str | None = None):
        self.version = version
        self.levels = levels
        self.counts: dict[Kind, int] = defaultdict(int)
        self.skipping = False
        self.skip_level = 0
        self.root = f"root{version}"
        root_content = title or f"Version {version} root"
        self.nodes = [ParsedNode(self.root, Kind.DOCUMENT, root_content, None)]

    def add(self, kind: Kind, content: str, parent: str) -> str:
        """Thêm nút mới với id có tiền tố version."""
        self.counts[kind] += 1
        local_id = f"v{self.version}-{self._PREFIX[kind]}{self.counts[kind]}"
        self.nodes.append(ParsedNode(local_id, kind, content, parent))
        return local_id

    def emit(self, blocks: list[_Block], stack: list[tuple[int, str]]) -> None:
        """Đưa các khối vào cây. ``stack`` là các ``(level, id)`` của section đang mở."""
        for block in blocks:
            if block.type == "appendix":
                self.skipping = False
            elif block.type == "heading":
                self._heading(block, stack)
            elif block.type == "special":
                del stack[1:]
                node = self.add(Kind.HEADING, block.text, stack[0][1])
                self.emit(block.children, [(0, node)])
            elif self.skipping:
                continue
            elif block.type == "text":
                for sentence in split_sentences(block.text):
                    self.add(Kind.SENTENCE, sentence, stack[-1][1])
            elif block.type in ("formula", "figure"):
                kind = Kind.FORMULA if block.type == "formula" else Kind.FIGURE
                self.add(kind, block.text, stack[-1][1])
            elif block.type == "list":
                list_id = self.add(Kind.ITEMIZE, "", stack[-1][1])
                for item_blocks in block.children:
                    item_id = self.add(Kind.ITEM, "", list_id)
                    self.emit(item_blocks, [(0, item_id)])

    def _heading(self, block: _Block, stack: list[tuple[int, str]]) -> None:
        title = clean_title(block.text)
        if not title:
            return
        level = self.levels[block.rank]
        if self.skipping and level > self.skip_level:
            return
        self.skipping = False
        if title.lower().strip(" .:") in REFERENCE_TITLES:
            self.skipping, self.skip_level = True, level
            return
        while len(stack) > 1 and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, self.add(Kind.HEADING, title, stack[-1][1])))


def build_tree(latex: str, version: int = 1, title: str | None = None) -> list[ParsedNode]:
    """Dựng cây phân cấp của một version."""
    stripped = strip_comments(latex) if latex.strip() else ""
    if stripped:
        expanded = expand_safe_macros(stripped)
        prepared = convert_revtex_headings(
            convert_bold_pseudo_headings(prepare_body(expanded, already_stripped=True))
        )
        blocks = parse_blocks(prepared)
    else:
        blocks = []
    levels = {rank: i + 1 for i, rank in enumerate(sorted(collect_ranks(blocks)))}
    document_title = clean_title(title or extract_title(stripped) or "") or None
    builder = _Builder(version, levels, document_title)
    builder.emit(blocks, [(0, builder.root)])
    return builder.nodes


def to_rows(arxiv_id: str, version: int, nodes: list[ParsedNode]) -> tuple[list[Element], list[Hierarchy]]:
    """Chuyển cây một version thành dòng bảng elements và hierarchy."""
    elements = [
        Element(element_id=make_element_id(arxiv_id, n.local_id), arxiv_id=arxiv_id, kind=n.kind, content=n.content)
        for n in nodes
    ]
    hierarchy = [
        Hierarchy(
            arxiv_id=arxiv_id,
            version=version,
            element_id=make_element_id(arxiv_id, n.local_id),
            parent_id=make_element_id(arxiv_id, n.parent),
        )
        for n in nodes
        if n.parent is not None
    ]
    return elements, hierarchy


def to_nested(nodes: list[ParsedNode]) -> dict:
    """Dựng dạng JSON lồng nhau (hierarchy.json trung gian) để đọc/kiểm tra bằng mắt."""
    by_id = {n.local_id: {"id": n.local_id, "kind": str(n.kind), "content": n.content, "children": []} for n in nodes}
    for node in nodes:
        if node.parent is not None:
            by_id[node.parent]["children"].append(by_id[node.local_id])
    return by_id[nodes[0].local_id]


def parse_version_dir(version_dir: Path, version: int, title: str | None = None) -> list[ParsedNode]:
    """Tiện ích đầu-cuối: thư mục nguồn của một version -> cây (resolve rồi build)."""
    latex = resolve_paper(version_dir, title_hint=title)
    return build_tree(latex, version, title=title)


__all__ = [
    "HEADING_RANK",
    "ParsedNode",
    "build_tree",
    "parse_version_dir",
    "split_sentences",
    "to_nested",
    "to_rows",
]
