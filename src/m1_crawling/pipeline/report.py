"""Số liệu tổng hợp và báo cáo lỗi của M1 (``summary_stats``, danh sách bài lỗi).
"""
import argparse
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from src.common.utils_io import write_json
from src.m1_crawling.crawl.log import load_log_state
from src.m1_crawling.crawl.settings import (
    LOG_NAME,
    METADATA_ERRORS_NAME,
    STATUS_BLOCKED,
)
from src.m1_crawling.extract.extractor import STATUS_ERROR, STATUS_OK
from src.m1_crawling.pipeline.common import Paths, Stage
from src.m1_crawling.s2.api import count_saved_references
from src.m1_crawling.s2.fetch import load_not_found
from src.m1_crawling.s2.models import CrawlResult

logger = logging.getLogger(__name__)


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def _read_discovery_peak_ram(paths: Paths, name: str) -> float | None:
    """Đọc RAM đỉnh do discovery.py tự đo (ru_maxrss/peak_wset) để đối chiếu với Profiler.

    Returns:
        RAM đỉnh (MB), hoặc None nếu không có báo cáo (ví dụ khi --skip_discovery).
    """
    report = paths.report("discovery_full", name)
    if not report.exists():
        return None
    try:
        data = json.loads(report.read_text(encoding="utf-8"))
        return data["ram_mb"]["peak_final_mb"]
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("Khong doc duoc RAM dinh tu %s", report)
        return None


def build_stats(
    args: argparse.Namespace,
    paths: Paths,
    papers: list[dict],
    crawl_summary: dict | None,
    s2_results: list[Any],
    profile: dict,
    stages: dict[str, Stage],
    discovery_seconds: float | None,
    wall_seconds: float,
    interrupted: bool,
) -> dict:
    """Gom mọi số liệu M1 vào một dict phẳng sẵn sàng cho ``summary_stats.json``."""
    n_papers = len(papers)
    s2_papers, n_refs, n_arxiv = count_saved_references(paths.out_dir)
    crawl_rates: dict[str, float | None] = {}
    if crawl_summary:
        ok = crawl_summary["by_status"].get(STATUS_OK, 0)
        crawl_rates = {
            "version_ok_rate": _ratio(ok, crawl_summary["versions_expected"]),
            "paper_with_tex_rate": _ratio(
                n_papers - crawl_summary["papers_with_no_tex_at_all"], n_papers
            ),
            "avg_size_before_bytes_per_paper": _ratio(crawl_summary["size_before_bytes"], n_papers),
            "avg_size_after_bytes_per_paper": _ratio(crawl_summary["size_after_bytes"], n_papers),
        }
    # wall_seconds đã gồm discovery; phần crawl (arXiv || S2) là phần còn lại.
    crawl_wall = max(wall_seconds - (discovery_seconds or 0.0), 0.0)
    sequential = sum(stage.seconds for stage in stages.values())
    discovery_peak_ram = _read_discovery_peak_ram(paths, args.name)
    return {
        "name": args.name,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
        "interrupted": interrupted,
        "n_papers": n_papers,
        "discovery_seconds": discovery_seconds,
        "crawl": crawl_summary,
        "crawl_rates": crawl_rates,
        "s2": {
            "statuses": dict(Counter(result.status for result in s2_results)),
            "papers_with_references": s2_papers,
            "n_refs_total": n_refs,
            "n_refs_with_arxiv_id": n_arxiv,
            "avg_refs_per_paper": _ratio(n_refs, s2_papers),
            "arxiv_id_rate": _ratio(n_arxiv, n_refs),
            "paper_success_rate": _ratio(s2_papers, n_papers),
        },
        "profile": profile,
        "pipeline": {
            "wall_seconds": round(wall_seconds, 1),
            "wall_seconds_excl_discovery": round(crawl_wall, 1),
            "avg_wall_seconds_per_paper_excl_discovery": _ratio(crawl_wall, n_papers),
            "stage_seconds": {name: round(stage.seconds, 1) for name, stage in stages.items()},
            # Nếu hai luồng chạy nối đuôi thì mất tổng thời gian của chúng; phần chênh là phần được giấu.
            "seconds_saved_by_overlap": round(max(sequential - crawl_wall, 0.0), 1),
            # Profiler nay đã gồm discovery; số tự đo của discovery.py dùng để đối chiếu chéo.
            "discovery_peak_ram_mb": discovery_peak_ram,
            "peak_ram_mb_system": max(profile["peak_ram_mb"], discovery_peak_ram or 0.0),
            "errors": {name: repr(stage.error) for name, stage in stages.items() if stage.error},
        },
    }


def print_report(stats: dict, paths: Paths, name: str) -> None:
    prof, pipe, s2 = stats["profile"], stats["pipeline"], stats["s2"]
    logger.info("\n=== TONG KET M1 ===")
    logger.info(
        "Bai: %s | wall end-to-end: %ss (tiet kiem nho chay song song: %ss)",
        stats["n_papers"],
        pipe["wall_seconds"],
        pipe["seconds_saved_by_overlap"],
    )
    if stats["crawl"]:
        logger.info(
            "arXiv: %s | ti le version ok: %s",
            stats["crawl"]["by_status"],
            stats["crawl_rates"].get("version_ok_rate"),
        )
    logger.info(
        "S2: %s | ref TB/bai: %s | ti le ref co arXiv ID: %s",
        s2["statuses"],
        s2["avg_refs_per_paper"],
        s2["arxiv_id_rate"],
    )
    logger.info(
        "RAM dinh/TB: %.0f/%.0f MB (dinh toan he thong gom discovery.py tu do: %.0f MB) | dia max/cuoi: %s/%s MB",
        prof["peak_ram_mb"],
        prof["avg_ram_mb"],
        pipe["peak_ram_mb_system"],
        prof["max_disk_mb"],
        prof["final_disk_mb"],
    )
    for name_, error in pipe["errors"].items():
        logger.info("LOI luong %s: %s", name_, error)
    logger.info("Bao cao: %s", paths.report("summary_stats", name))


def write_failure_reports(
    paths: Paths,
    name: str,
    s2_results: list[CrawlResult],
) -> None:
    """Ghi 2 file JSON chi tiết bài/version fail để debug sau full run.

    - ``crawl_failures_<name>.json``: mọi version có status ``error`` hoặc ``blocked``
      (đọc từ ``crawl_log.jsonl``, lấy trạng thái MỚI NHẤT cho mỗi (arxiv_id, version)).
    - ``s2_failures_<name>.json``: mọi bài S2 có status ``failed`` hoặc ``not_found``.

    Args:
        paths: Đường dẫn của lần chạy.
        name: Tên người chạy.
        s2_results: Kết quả từ ``run_s2_stage``.
    """
    # --- Crawl failures ---
    crawl_failures: list[dict] = []
    log_path = paths.out_dir / LOG_NAME
    if log_path.exists():
        state = load_log_state(log_path)
        for (aid, v), r in sorted(state.items()):
            if r.get("status") in (STATUS_ERROR, STATUS_BLOCKED):
                crawl_failures.append(
                    {
                        "arxiv_id": aid,
                        "version": v,
                        "status": r["status"],
                        "reason": r.get("reason"),
                        "url": r.get("url"),
                        "attempts": r.get("attempts"),
                        "seconds": r.get("seconds"),
                    }
                )

    # --- S2 failures ---
    # failed: lấy từ lần chạy này; not_found: đọc từ file đánh dấu để vẫn đủ sau Resume/auto-skip.
    s2_failures = [
        {"arxiv_id": r.arxiv_id, "status": r.status} for r in s2_results if r.status == "failed"
    ] + [
        {"arxiv_id": aid, "status": "not_found"}
        for aid in sorted(load_not_found(paths.out_dir))
    ]

    # --- Metadata errors ---
    metadata_errors: list[dict] = []
    meta_err_path = paths.out_dir / METADATA_ERRORS_NAME
    if meta_err_path.exists():
        try:
            metadata_errors = json.loads(meta_err_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Khong doc duoc %s", meta_err_path)

    # Ghi 3 file
    write_json(
        paths.report("crawl_failures", name),
        {"n_failures": len(crawl_failures), "failures": crawl_failures},
    )
    write_json(
        paths.report("s2_failures", name),
        {"n_failures": len(s2_failures), "failures": s2_failures},
    )
    if metadata_errors:
        write_json(
            paths.report("metadata_errors", name),
            {"n_errors": len(metadata_errors), "errors": metadata_errors},
        )

    # Log tóm tắt
    if crawl_failures:
        logger.warning(
            "%d version crawl fail -> xem %s",
            len(crawl_failures),
            paths.report("crawl_failures", name),
        )
    if s2_failures:
        n_not_found = sum(1 for f in s2_failures if f["status"] == "not_found")
        n_failed = len(s2_failures) - n_not_found
        logger.warning(
            "%d bai S2 thieu refs (%d not_found + %d failed) -> xem %s",
            len(s2_failures),
            n_not_found,
            n_failed,
            paths.report("s2_failures", name),
        )
