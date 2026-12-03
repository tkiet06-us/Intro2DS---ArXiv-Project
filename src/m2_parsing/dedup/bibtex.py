"""Khử trùng lặp BibTeX theo Field Union và chuẩn hóa lệnh ``\\cite{}``."""

from __future__ import annotations

import copy
import re
from collections import defaultdict
from collections.abc import Mapping

from src.m2_parsing.dedup.normalize import (
    as_text,
    author_key,
    clean_authors,
    clean_doi,
    dedup_title,
    journal_quality,
    normalize_doi,
    normalize_title,
    title_quality,
)

_BIBTEX_FIELDS = (
    "citation_key",
    "entry_type",
    "title",
    "authors",
    "year",
    "doi",
    "journal",
    "url",
)

_CITE_RE = re.compile(
    r"\\(?P<command>[A-Za-z]*cite[A-Za-z]*|nocite)(?P<star>\*?)"
    r"(?P<options>(?:\s*\[[^\]]*\]){0,2})(?P<open>\{)(?P<keys>[^{}]*)(?P<close>\})",
    re.IGNORECASE,
)


class _UnionFind:
    """Union-Find tối giản, nén đường đi + gộp theo rank."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, node: int) -> int:
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != node:
            self.parent[node], node = root, self.parent[node]
        return root

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def _normalize_entry(entry: Mapping[str, object], index: int) -> dict:
    """Chuẩn hóa một entry thô về đúng 8 trường của bảng ``bibtex``."""
    normalized = {field: entry.get(field) for field in _BIBTEX_FIELDS}
    normalized["citation_key"] = as_text(normalized["citation_key"]) or f"cite{index + 1}"
    normalized["entry_type"] = (as_text(normalized["entry_type"]) or "misc").lower()
    for field in ("title", "journal", "url"):
        normalized[field] = as_text(normalized[field])
    normalized["doi"] = clean_doi(normalized["doi"])

    raw_authors = normalized["authors"]
    if raw_authors is None:
        normalized["authors"] = []
    elif isinstance(raw_authors, str):
        normalized["authors"] = clean_authors([raw_authors])
    else:
        normalized["authors"] = clean_authors(raw_authors)

    raw_year = normalized["year"]
    try:
        normalized["year"] = (
            int(raw_year) if raw_year is not None and str(raw_year).strip() else None
        )
    except (TypeError, ValueError):
        normalized["year"] = None
    return normalized


def _compatible(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Kiểm tra hai entry cùng title có thực sự là cùng một công trình không."""
    left_year, right_year = left.get("year"), right.get("year")
    if isinstance(left_year, int) and isinstance(right_year, int) and abs(left_year - right_year) > 1:
        return False

    left_authors = {author_key(a) for a in (left.get("authors") or []) if author_key(a)}
    right_authors = {author_key(a) for a in (right.get("authors") or []) if author_key(a)}
    return not (left_authors and right_authors) or bool(left_authors & right_authors)


def _merge_text(current: object, incoming: object) -> object:
    """Chọn bản text đầy đủ hơn mà không lấy bản bị đính thêm tác giả/venue."""
    if not as_text(current):
        return incoming
    if not as_text(incoming):
        return current
    left = normalize_title(current) or ""
    right = normalize_title(incoming) or ""
    if left == right or left.startswith(right):
        return current
    if right.startswith(left):
        return incoming
    if left in right:
        return current
    if right in left:
        return incoming
    return current


def _pick_quality(current: object, incoming: object, score) -> object:
    """Chọn giá trị có điểm chất lượng cao hơn; hòa thì giữ bản hiện tại."""
    return incoming if score(incoming) > score(current) else current


def _merge_entry(target: dict, incoming: Mapping[str, object]) -> None:
    """Field Union: điền chỗ thiếu và chọn giá trị đầy đủ hơn cho ``target``."""
    target["title"] = _pick_quality(target.get("title"), incoming.get("title"), title_quality)
    target["journal"] = _pick_quality(target.get("journal"), incoming.get("journal"), journal_quality)
    target["url"] = _merge_text(target.get("url"), incoming.get("url"))
    target["doi"] = target.get("doi") or incoming.get("doi")
    if target.get("year") is None:
        target["year"] = incoming.get("year")

    current_type = str(target.get("entry_type") or "misc").lower()
    incoming_type = str(incoming.get("entry_type") or "misc").lower()
    if current_type == "misc" and incoming_type != "misc":
        target["entry_type"] = incoming.get("entry_type")

    target["authors"] = clean_authors(
        list(target.get("authors") or []) + list(incoming.get("authors") or [])
    )


def _unused_key(base: str, used_lower: set[str]) -> str:
    """Sinh key duy nhất từ ``base`` bằng hậu tố ``_2``, ``_3``,..."""
    candidate, suffix = base, 2
    while candidate.casefold() in used_lower:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    return candidate


def _cluster_and_merge(
    normalized: list[dict],
) -> tuple[list[dict], list[list[int]], list[str]]:
    """Lõi chung: gom nhóm bằng Union-Find (DOI + title), Field Union và cấp key canonical."""
    forest = _UnionFind(len(normalized))
    doi_index: dict[str, int] = {}
    title_buckets: dict[str, list[int]] = defaultdict(list)

    for index, entry in enumerate(normalized):
        doi = normalize_doi(entry.get("doi"))
        if doi:
            if doi in doi_index:
                forest.union(index, doi_index[doi])
            else:
                doi_index[doi] = index

        title = dedup_title(entry.get("title"))
        if title:
            for other_index in title_buckets[title]:
                if _compatible(entry, normalized[other_index]):
                    forest.union(index, other_index)
            title_buckets[title].append(index)

    groups: dict[int, list[int]] = defaultdict(list)
    group_order: list[int] = []
    for index in range(len(normalized)):
        root = forest.find(index)
        if root not in groups:
            group_order.append(root)
        groups[root].append(index)

    deduplicated: list[dict] = []
    group_indices: list[list[int]] = []
    canonical_keys: list[str] = []
    used_lower: set[str] = set()

    for root in group_order:
        indices = groups[root]
        merged = copy.deepcopy(normalized[indices[0]])
        for index in indices[1:]:
            _merge_entry(merged, normalized[index])

        key = str(merged["citation_key"])
        if key.casefold() in used_lower:
            key = _unused_key(key, used_lower)
        merged["citation_key"] = key
        used_lower.add(key.casefold())

        deduplicated.append(merged)
        group_indices.append(indices)
        canonical_keys.append(key)

    return deduplicated, group_indices, canonical_keys


def dedup_bibtex(entries: list[dict]) -> tuple[list[dict], dict]:
    """Gộp các entry BibTeX trùng nhau và trả về map để sửa ``\\cite{}``."""
    normalized = [_normalize_entry(entry, index) for index, entry in enumerate(entries)]
    if not normalized:
        return [], {}

    deduplicated, group_indices, canonical_keys = _cluster_and_merge(normalized)
    occupied_by_group: dict[str, tuple[int, str]] = {}
    source_occurrences: list[tuple[str, int, str]] = []

    for group_index, (indices, canonical_key) in enumerate(zip(group_indices, canonical_keys)):
        occupied_by_group.setdefault(canonical_key.casefold(), (group_index, canonical_key))
        for index in indices:
            source_occurrences.append(
                (str(normalized[index]["citation_key"]), group_index, canonical_key)
            )

    citation_key_map: dict[str, str] = {}
    ambiguous: set[str] = set()
    occurrence_counts: dict[str, int] = defaultdict(int)

    for source_key, group_index, canonical_key in source_occurrences:
        occurrence_counts[source_key.casefold()] += 1
        count = occurrence_counts[source_key.casefold()]
        if count > 1:
            citation_key_map[f"{source_key}#duplicate-{count}"] = canonical_key

        if source_key.casefold() == canonical_key.casefold():
            continue

        owner = occupied_by_group.get(source_key.casefold())
        if owner is not None:
            owner_group, owner_key = owner
            if owner_group == group_index:
                citation_key_map.setdefault(source_key, owner_key)
            else:
                ambiguous.add(source_key.casefold())
            continue

        if source_key.casefold() in ambiguous:
            continue
        previous = citation_key_map.get(source_key)
        if previous is not None and previous.casefold() != canonical_key.casefold():
            ambiguous.add(source_key.casefold())
            citation_key_map.pop(source_key, None)
        else:
            citation_key_map[source_key] = canonical_key

    return deduplicated, citation_key_map


def dedup_bibtex_versions(
    by_version: Mapping[int, list[dict]],
) -> tuple[list[dict], dict[int, dict[str, str]]]:
    """Gộp BibTeX qua nhiều version và trả map key riêng cho từng version."""
    flat = [(version, entry) for version in sorted(by_version) for entry in by_version[version]]
    normalized = [_normalize_entry(entry, index) for index, (_, entry) in enumerate(flat)]
    if not normalized:
        return [], {}

    deduplicated, group_indices, canonical_keys = _cluster_and_merge(normalized)
    canonical_of: dict[int, str] = {}
    for indices, canonical_key in zip(group_indices, canonical_keys):
        for index in indices:
            canonical_of[index] = canonical_key

    version_maps: dict[int, dict[str, str]] = defaultdict(dict)
    clashes: dict[int, set[str]] = defaultdict(set)
    for index, (version, _) in enumerate(flat):
        old_key = str(normalized[index]["citation_key"])
        canonical = canonical_of[index]
        previous = version_maps[version].get(old_key)
        if previous is not None and previous.casefold() != canonical.casefold():
            clashes[version].add(old_key.casefold())
        version_maps[version][old_key] = canonical

    return deduplicated, {
        version: {
            old_key: canonical
            for old_key, canonical in mapping.items()
            if old_key.casefold() not in clashes[version]
            and old_key.casefold() != canonical.casefold()
        }
        for version, mapping in version_maps.items()
    }


def rewrite_citations(latex: str, citation_key_map: Mapping[str, str]) -> str:
    """Đổi key trong mọi lệnh ``\\cite{}`` / ``\\citep{}`` / ... theo map."""
    if not citation_key_map:
        return latex

    casefold_map: dict[str, str] = {}
    for old_key, new_key in citation_key_map.items():
        casefold_map.setdefault(old_key.casefold(), new_key)

    def replacement(match: re.Match[str]) -> str:
        raw_keys = match.group("keys")
        if not raw_keys.strip():
            return match.group(0)

        kept: list[str] = []
        seen: set[str] = set()
        for part in raw_keys.split(","):
            stripped = part.strip()
            if not stripped:
                continue
            new_key = citation_key_map.get(stripped) or casefold_map.get(stripped.casefold()) or stripped
            if new_key.casefold() in seen:
                continue
            seen.add(new_key.casefold())
            leading = part[: len(part) - len(part.lstrip())]
            trailing = part[len(part.rstrip()) :]
            kept.append(f"{leading}{new_key}{trailing}")

        command = match.group("command")
        star = match.group("star") or ""
        options = match.group("options") or ""
        return f"\\{command}{star}{options}{{{','.join(kept)}}}"

    return _CITE_RE.sub(replacement, latex)


__all__ = ["dedup_bibtex", "dedup_bibtex_versions", "rewrite_citations"]
