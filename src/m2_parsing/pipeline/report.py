"""Tổng hợp chỉ số báo cáo ``summary_stats_m2_<name>.json`` cho stage M2."""

from __future__ import annotations

import argparse
from collections import Counter

from src.m2_parsing.pipeline.settings import (
    NODE_KINDS,
    STATUS_EMPTY,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED_LARGE,
    STATUS_TIMEOUT,
    M2Settings,
    PaperResult,
)


def _ratio(num: float, den: float) -> float | None:
    """Tỉ số làm tròn 4 chữ số, hoặc ``None`` khi mẫu số bằng 0."""
    return round(num / den, 4) if den else None


def build_summary(
    args: argparse.Namespace,
    settings: M2Settings,
    results: list[PaperResult],
    resumed: int,
    profile: dict,
) -> dict:
    """Gộp số đo ``Profiler`` (chỉ lần chạy này) với số liệu M2 (gộp cả bài đã xong trước đó)."""
    base = {
        key: value
        for key, value in profile.items()
        if key not in ("n_refs_total", "n_refs_co_arxiv_id_total")
    }
    statuses = Counter(result.status for result in results)
    n_total = len(results)
    n_ok = statuses.get(STATUS_OK, 0)
    n_empty = statuses.get(STATUS_EMPTY, 0)
    n_failed = statuses.get(STATUS_FAILED, 0)
    n_skipped = statuses.get(STATUS_SKIPPED_LARGE, 0)
    n_timeout = statuses.get(STATUS_TIMEOUT, 0)
    n_partial = sum(1 for result in results if result.partial)
    n_truncated = sum(1 for result in results if result.truncated)
    with_tree = [result for result in results if result.n_versions_done > 0]
    n_with_tree = len(with_tree)
    kinds: Counter[str] = Counter()
    for result in results:
        kinds.update(result.nodes_by_kind)
    n_bib_before = sum(result.n_bib_before for result in results)
    n_bib_after = sum(result.n_bib_after for result in results)
    failures = [
        {"arxiv_id": result.arxiv_id, "stage": result.stage, "reason": result.reason}
        for result in results
        if result.status == STATUS_FAILED
    ][: settings.failures_max]
    m2_block = {
        "id_start": args.id_start,
        "id_end": args.id_end,
        "n_papers_total": n_total,
        "n_ok": n_ok,
        "n_empty_record": n_empty,
        "n_failed": n_failed,
        "n_skipped_large": n_skipped,
        "n_timeout": n_timeout,
        "n_degraded": sum(1 for result in results if result.degraded),
        "n_partial": n_partial,
        "n_truncated": n_truncated,
        "n_papers_with_tree": n_with_tree,
        "success_rate": _ratio(n_ok + n_empty, n_total),
        "avg_versions_per_paper": _ratio(
            sum(result.n_versions for result in with_tree), n_with_tree
        ),
        "nodes_by_kind": {kind: kinds.get(kind, 0) for kind in NODE_KINDS},
        "avg_tree_depth": _ratio(sum(result.max_depth for result in with_tree), n_with_tree),
        "max_tree_depth": max((result.max_depth for result in results), default=0),
        "n_bib_entries_before_dedup": n_bib_before,
        "n_bib_entries_after_dedup": n_bib_after,
        "bib_dedup_ratio": _ratio(n_bib_before - n_bib_after, n_bib_before),
        "n_duplicate_nodes_merged": sum(result.n_duplicate_nodes_merged for result in results),
        "n_papers_resumed_skipped": resumed,
        "is_resumed_run": resumed > 0,
        "failures": failures,
    }
    return {**base, **m2_block}
