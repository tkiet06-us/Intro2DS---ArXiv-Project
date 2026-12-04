"""Khử trùng lặp full-text trên ``hierarchy.json`` giữa các version."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from src.m2_parsing.dedup.bibtex import rewrite_citations
from src.m2_parsing.tex.cleanup import cleanup_latex
from src.schemas import Kind

_VERSION_PREFIX = re.compile(r"^v(\d+)-(.+)$", re.IGNORECASE)
_ROOT_ID = re.compile(r"^root(\d+)$", re.IGNORECASE)
_PREFIX_KINDS: tuple[tuple[str, Kind], ...] = (
    ("root", Kind.DOCUMENT),
    ("doc", Kind.DOCUMENT),
    ("sentence", Kind.SENTENCE),
    ("sent", Kind.SENTENCE),
    ("heading", Kind.HEADING),
    ("sec", Kind.HEADING),
    ("figure", Kind.FIGURE),
    ("fig", Kind.FIGURE),
    ("formula", Kind.FORMULA),
    ("eq", Kind.FORMULA),
    ("itemize", Kind.ITEMIZE),
    ("list", Kind.ITEMIZE),
    ("item", Kind.ITEM),
    ("it", Kind.ITEM),
    ("h", Kind.HEADING),
    ("f", Kind.FORMULA),
    ("s", Kind.SENTENCE),
)


def _anchor_of(element_id: str) -> str:
    return element_id.rsplit("#", 1)[-1]


def _strip_version_prefix(element_id: str) -> str:
    prefix, separator, anchor = element_id.rpartition("#")
    match = _VERSION_PREFIX.match(anchor)
    if separator and match:
        return f"{prefix}#{match.group(2)}"
    return element_id


def _id_version(element_id: str) -> int | None:
    anchor = _anchor_of(element_id)
    match = _VERSION_PREFIX.match(anchor)
    if match:
        return int(match.group(1))
    root = _ROOT_ID.match(anchor)
    return int(root.group(1)) if root else None


def _kind_from_content(content: str) -> Kind:
    if re.search(r"\\begin\{(?:figure|table|tabular|wrapfigure|wraptable)\*?\}", content):
        return Kind.FIGURE
    if content.lstrip().startswith(("$$", r"\[", r"\begin{equation", r"\begin{align")):
        return Kind.FORMULA
    return Kind.SENTENCE


def _infer_kind(element_id: str, content: str) -> Kind:
    anchor = _VERSION_PREFIX.sub(r"\2", _anchor_of(element_id)).casefold()
    for prefix, kind in _PREFIX_KINDS:
        if anchor.startswith(prefix):
            return kind
    return _kind_from_content(content)


def _normalize_content(content: str) -> str:
    content = re.sub(r"\s*(\\(?:begin|end)\{[^{}]*\})\s*", r" \1 ", content)
    return " ".join(content.split())


def _dedup_texts(versions: Iterable[str]) -> list[str]:
    """Fallback tương thích API cũ: nhận list văn bản version, trả list duy nhất."""
    unique: list[str] = []
    seen: set[str] = set()
    for version in versions:
        cleaned = cleanup_latex(version)
        key = cleaned.strip()
        if key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique


def _normalize_hierarchy(data: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Kiểm tra và chuẩn hóa đầu vào ``{"elements": ..., "hierarchy": ...}``."""
    elements = data.get("elements")
    if not isinstance(elements, Mapping):
        raise ValueError(  # noqa: TRY004
            "hierarchy.json phải có 'elements' là mapping element_id -> content"
        )
    hierarchy = data.get("hierarchy") or {}
    if not isinstance(hierarchy, Mapping):
        raise ValueError(  # noqa: TRY004
            "hierarchy.json phải có 'hierarchy' là mapping version -> cạnh cha-con"
        )

    normalized_elements = {str(key): str(value) for key, value in elements.items()}
    normalized_hierarchy: dict[str, dict[str, str]] = {}
    for version, edges in hierarchy.items():
        if not isinstance(edges, Mapping):
            raise ValueError(  # noqa: TRY004
                f"hierarchy['{version}'] phải là mapping element_id -> parent_id"
            )
        normalized_hierarchy[str(version)] = {
            str(child): str(parent) for child, parent in edges.items()
        }
    return normalized_elements, normalized_hierarchy


def dedup_fulltext(
    data: Mapping[str, Any] | list[str],
    citation_key_map: Mapping[str, str] | None = None,
    *,
    assume_clean: bool = False,
) -> dict | list[str]:
    """Khử trùng lặp nội dung giữa các version từ ``hierarchy.json``."""
    if isinstance(data, (list, tuple)):
        return _dedup_texts(data)

    elements, hierarchy = _normalize_hierarchy(data)
    if not elements:
        return {"elements": {}, "hierarchy": hierarchy}

    id_versions: dict[str, set[str]] = defaultdict(set)
    for version, edges in hierarchy.items():
        for child, parent in edges.items():
            id_versions[child].add(version)
            id_versions[parent].add(version)

    def version_of(element_id: str) -> str | None:
        number = _id_version(element_id)
        if number is not None:
            return str(number)
        known = id_versions.get(element_id, set())
        return next(iter(known)) if len(known) == 1 else None

    def sort_key(item: tuple[int, str]) -> tuple[int, int]:
        index, element_id = item
        number = _id_version(element_id)
        if number is None:
            known = id_versions.get(element_id, set())
            if len(known) == 1:
                value = next(iter(known))
                number = int(value) if value.isdigit() else None
        return (number if number is not None else 10**9, index)

    content_by_old = {
        element_id: (
            rewrite_citations(content, citation_key_map) if citation_key_map else content
        )
        for element_id, content in elements.items()
    }

    old_to_new: dict[str, str] = {}
    identity_of_new: dict[str, tuple[str, str] | None] = {}
    ids_by_identity: dict[tuple[str, str], list[str]] = defaultdict(list)
    used_in_version: dict[str, dict[str, str]] = defaultdict(dict)

    for _, old_id in sorted(enumerate(elements), key=sort_key):
        content = content_by_old[old_id]
        kind = _infer_kind(old_id, content)
        normalized = _normalize_content(content if assume_clean else cleanup_latex(content))
        identity = None if kind is Kind.DOCUMENT or not normalized else (str(kind), normalized)
        version = version_of(old_id)
        used = used_in_version[version] if version is not None else None

        canonical: str | None = None
        if identity is not None:
            for candidate in ids_by_identity[identity]:
                if used is None or candidate not in used:
                    canonical = candidate
                    break

        if canonical is None:
            base = _strip_version_prefix(old_id)
            canonical = base
            suffix = 2
            while canonical in identity_of_new or (used is not None and canonical in used):
                canonical = f"{base}-{suffix}"
                suffix += 1
            identity_of_new[canonical] = identity
            if identity is not None:
                ids_by_identity[identity].append(canonical)

        old_to_new[old_id] = canonical
        if used is not None:
            used[canonical] = old_id

    def map_reference(element_id: str, version: str) -> str:
        if element_id in old_to_new:
            return old_to_new[element_id]

        used = used_in_version[version]
        base = _strip_version_prefix(element_id)
        canonical = base
        suffix = 2
        while canonical in identity_of_new or canonical in used:
            canonical = f"{base}-{suffix}"
            suffix += 1
        identity_of_new[canonical] = None
        used[canonical] = element_id
        old_to_new[element_id] = canonical
        content_by_old.setdefault(element_id, "")
        return canonical

    new_hierarchy: dict[str, dict[str, str]] = {}
    for version, edges in hierarchy.items():
        new_hierarchy[version] = {
            map_reference(child, version): map_reference(parent, version)
            for child, parent in edges.items()
        }

    new_elements: dict[str, str] = {}
    for old_id, content in content_by_old.items():
        canonical = old_to_new.get(old_id)
        if canonical is not None and canonical not in new_elements:
            new_elements[canonical] = content

    return {"elements": new_elements, "hierarchy": new_hierarchy}


__all__ = ["dedup_fulltext"]
