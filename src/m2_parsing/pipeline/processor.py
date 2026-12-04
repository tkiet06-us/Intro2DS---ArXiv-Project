"""Xử lý một bài ở M2: Resolver -> BibTeX -> Cleanup -> Tree -> Dedup -> Ghi file."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from pathlib import Path

from src.common.ids import to_folder_name
from src.common.utils_io import write_json
from src.m2_parsing.bibtex import writer as bibtex_writer
from src.m2_parsing.dedup import bibtex as bibtex_dedup
from src.m2_parsing.dedup import fulltext as fulltext_dedup
from src.m2_parsing.pipeline.ranges import list_version_dirs
from src.m2_parsing.pipeline.settings import (
    BIB_NAME,
    HIERARCHY_NAME,
    STATUS_EMPTY,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED_LARGE,
    M2Settings,
    PaperResult,
)
from src.m2_parsing.tex import cleanup as tex_cleanup
from src.m2_parsing.tex import resolver as tex_resolver
from src.m2_parsing.tree import builder as tree_builder
from src.m2_parsing.tree.builder import ParsedNode
from src.schemas import make_element_id

logger = logging.getLogger(__name__)


def _output_folder(out_dir: Path, arxiv_id: str) -> Path:
    return Path(out_dir) / to_folder_name(arxiv_id)


def _discard_outputs(folder: Path) -> None:
    """Xóa ``hierarchy.json``/``refs.bib`` cũ của bài để lần lỗi không để lại output giả."""
    for name in (HIERARCHY_NAME, BIB_NAME):
        try:
            (folder / name).unlink(missing_ok=True)
        except OSError:
            logger.warning("Khong xoa duoc output cu: %s", Path(folder) / name)


def _paper_title(paper_dir: Path) -> str | None:
    """Đọc title từ metadata.json để chọn file gốc và đặt nội dung nút document."""
    try:
        payload = json.loads((Path(paper_dir) / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    title = payload.get("title")
    return str(title).strip() or None


def tree_max_depth(nodes: list[ParsedNode]) -> int:
    """Tính độ sâu lớn nhất của cây (nút gốc sâu 0)."""
    depths: dict[str, int] = {}
    best = 0
    for node in nodes:
        depth = 0 if node.parent is None else depths.get(node.parent, 0) + 1
        depths[node.local_id] = depth
        best = max(best, depth)
    return best


def _resolve_versions(
    versions: list[tuple[int, Path]],
    arxiv_id: str,
    paper_title: str | None,
    settings: M2Settings,
    result: PaperResult,
) -> dict[int, str]:
    texts: dict[int, str] = {}
    for version, version_dir in versions:
        try:
            text = tex_resolver.resolve_paper(
                version_dir, max_depth=settings.max_include_depth, title_hint=paper_title
            )
        except Exception as exc:
            logger.exception("%s v%d: resolver loi", arxiv_id, version)
            result.stage = result.stage or "resolver"
            result.reason = result.reason or f"v{version}: {exc}"
            continue
        if text.strip():
            texts[version] = text
    return texts


def _extract_and_dedup_bib(
    texts: dict[int, str],
    version_map: dict[int, Path],
    arxiv_id: str,
    result: PaperResult,
) -> tuple[dict[int, list[dict]], list[dict], dict[int, dict[str, str]]]:
    bib_by_version: dict[int, list[dict]] = {}
    for version in sorted(texts):
        try:
            bib_by_version[version] = bibtex_writer.extract_bibtex(
                texts[version], version_map[version]
            )
        except Exception as exc:
            logger.exception("%s v%d: bibtex loi", arxiv_id, version)
            result.stage = result.stage or "bibtex"
            result.reason = result.reason or f"v{version}: {exc}"
            bib_by_version[version] = []

    deduped_bib, version_key_maps = bibtex_dedup.dedup_bibtex_versions(bib_by_version)
    return bib_by_version, deduped_bib, version_key_maps


def _build_and_rewrite_trees(
    texts: dict[int, str],
    version_key_maps: dict[int, dict[str, str]],
    arxiv_id: str,
    paper_title: str | None,
    settings: M2Settings,
    result: PaperResult,
) -> tuple[dict[str, str], dict[str, dict[str, str]], Counter[str]]:
    elements: dict[str, str] = {}
    hierarchy: dict[str, dict[str, str]] = {}
    kinds: Counter[str] = Counter()

    for version in sorted(texts):
        text = texts[version]
        try:
            cleaned = tex_cleanup.cleanup_latex(text)
            nodes = tree_builder.build_tree(cleaned, version, title=paper_title)
        except Exception as exc:
            logger.exception("%s v%d: cleanup/tree loi", arxiv_id, version)
            result.stage = result.stage or "tree"
            result.reason = result.reason or f"v{version}: {exc}"
            continue
        if len(nodes) > settings.max_nodes:
            nodes = nodes[: settings.max_nodes]
            result.truncated = True
        result.n_versions_done += 1
        result.max_depth = max(result.max_depth, tree_max_depth(nodes))
        v_key_map = version_key_maps.get(version)
        for node in nodes:
            element_id = make_element_id(arxiv_id, node.local_id)
            elements[element_id] = (
                bibtex_dedup.rewrite_citations(node.content, v_key_map) if v_key_map else node.content
            )
            kinds[str(node.kind)] += 1
            if node.parent is not None:
                parent_id = make_element_id(arxiv_id, node.parent)
                hierarchy.setdefault(str(version), {})[element_id] = parent_id

    return elements, hierarchy, kinds


def process_paper_m2(
    paper_dir: Path, arxiv_id: str, settings: M2Settings, out_dir: Path
) -> PaperResult:
    """Xử lý một bài ở M2 và ghi ``hierarchy.json`` + ``refs.bib`` vào ``out_dir``."""
    started = time.perf_counter()
    result = PaperResult(arxiv_id=arxiv_id, status=STATUS_OK)
    versions = list_version_dirs(Path(paper_dir))
    if not versions:
        result.status = STATUS_EMPTY
        result.reason = "khong co thu muc version"
        _discard_outputs(_output_folder(out_dir, arxiv_id))
        result.seconds = time.perf_counter() - started
        return result

    result.n_versions = len(versions)
    version_map = dict(versions)
    paper_title = _paper_title(Path(paper_dir))

    texts = _resolve_versions(versions, arxiv_id, paper_title, settings, result)
    if not texts:
        result.status = STATUS_FAILED if result.stage else STATUS_EMPTY
        if not result.stage:
            result.reason = "khong co .tex trong moi version"
        _discard_outputs(_output_folder(out_dir, arxiv_id))
        result.seconds = time.perf_counter() - started
        return result

    total_bytes = sum(len(text.encode("utf-8")) for text in texts.values())
    if total_bytes > settings.max_tex_bytes_skip:
        result.status = STATUS_SKIPPED_LARGE
        result.reason = f"tong {total_bytes} byte > {settings.max_tex_bytes_skip}"
        _discard_outputs(_output_folder(out_dir, arxiv_id))
        result.seconds = time.perf_counter() - started
        return result

    degraded = total_bytes > settings.max_tex_bytes
    result.degraded = degraded

    bib_by_version, deduped_bib, version_key_maps = _extract_and_dedup_bib(
        texts, version_map, arxiv_id, result
    )
    elements, hierarchy, kinds = _build_and_rewrite_trees(
        texts, version_key_maps, arxiv_id, paper_title, settings, result
    )

    result.partial = result.stage is not None or result.n_versions_done < len(versions)
    if result.n_versions_done == 0:
        result.status = STATUS_FAILED if result.stage else STATUS_EMPTY
        if not result.stage:
            result.reason = result.reason or "khong version nao dung duoc cay"
        _discard_outputs(_output_folder(out_dir, arxiv_id))
        result.seconds = time.perf_counter() - started
        return result

    result.n_bib_before = sum(len(entries) for entries in bib_by_version.values())
    result.n_bib_after = len(deduped_bib)

    payload = {"elements": elements, "hierarchy": hierarchy}
    if degraded:
        output = payload
    else:
        output = fulltext_dedup.dedup_fulltext(payload, None, assume_clean=True)
        result.n_duplicate_nodes_merged = max(len(elements) - len(output["elements"]), 0)
    result.nodes_by_kind = dict(kinds)

    folder = _output_folder(out_dir, arxiv_id)
    write_json(folder / HIERARCHY_NAME, output)
    bibtex_writer.write_bibtex(deduped_bib, folder / BIB_NAME)

    result.seconds = time.perf_counter() - started
    return result
