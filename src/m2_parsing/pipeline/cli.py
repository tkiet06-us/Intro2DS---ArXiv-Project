"""CLI và vòng lặp điều phối chạy dải bài cho stage M2."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.common.utils_io import write_json
from src.m1_crawling.profiler import Profiler
from src.m2_parsing.pipeline import checkpoint as ckpt
from src.m2_parsing.pipeline import processor, worker
from src.m2_parsing.pipeline.ranges import list_papers_in_range, validate_id_range
from src.m2_parsing.pipeline.report import build_summary
from src.m2_parsing.pipeline.settings import (
    DEFAULT_CONFIG_PATH,
    EXIT_BAD_INPUT,
    EXIT_INTERRUPTED,
    EXIT_OK,
    STATUS_FAILED,
    STATUS_TIMEOUT,
    M2Paths,
    M2Settings,
    PaperResult,
)

logger = logging.getLogger(__name__)


@dataclass
class RangeContext:
    """Tham số cố định dùng chung cho cả vòng lặp xử lý một dải bài M2."""

    paths: M2Paths
    settings: M2Settings
    id_start: str
    id_end: str
    checkpoint_every: int
    profiler: Profiler | None
    retry_failed: bool = False


def process_one(
    active_worker: worker.PaperWorker | None,
    paper_dir: Path,
    arxiv_id: str,
    settings: M2Settings,
    out_dir: Path,
) -> PaperResult:
    """Xử lý một bài với lưới an toàn cuối: lỗi bất ngờ -> ``failed``, không làm sập dải."""
    started = time.perf_counter()
    try:
        if active_worker is None:
            return processor.process_paper_m2(paper_dir, arxiv_id, settings, out_dir)
        data = active_worker.run(paper_dir, arxiv_id, out_dir, settings.paper_timeout_s)
        if data is None:
            return PaperResult(
                arxiv_id=arxiv_id,
                status=STATUS_TIMEOUT,
                stage="timeout",
                reason=f"vuot {settings.paper_timeout_s}s",
                seconds=time.perf_counter() - started,
            )
        return ckpt.paper_result_from_dict(data, arxiv_id)
    except Exception as exc:
        logger.exception("Loi bat ngo khi xu ly %s", arxiv_id)
        return PaperResult(
            arxiv_id=arxiv_id,
            status=STATUS_FAILED,
            stage="process",
            reason=f"{type(exc).__name__}: {str(exc)[:300]}",
            seconds=time.perf_counter() - started,
        )


def _record_result(
    context: RangeContext,
    results: list[PaperResult],
    buffer: list[dict],
    index: int,
    total: int,
    arxiv_id: str,
    result: PaperResult,
    *,
    resumed: bool = False,
) -> None:
    results.append(result)
    if resumed:
        logger.info("[%d/%d] %s -> bo qua (da xong tu truoc)", index, total, arxiv_id)
        return
    if context.profiler is not None:
        context.profiler.record_paper(arxiv_id, result.seconds)
    buffer.append(ckpt.checkpoint_record(context.id_start, context.id_end, result))
    logger.info("[%d/%d] %s -> %s (%.1fs)", index, total, arxiv_id, result.status, result.seconds)
    if len(buffer) >= context.checkpoint_every:
        ckpt.flush_checkpoint(context.paths.checkpoint, buffer)
        buffer.clear()


def _result_from_worker(
    data: dict | None, arxiv_id: str, settings: M2Settings, started: float
) -> PaperResult:
    if data is None:
        return PaperResult(
            arxiv_id=arxiv_id,
            status=STATUS_TIMEOUT,
            stage="timeout",
            reason=f"vuot {settings.paper_timeout_s}s",
            seconds=time.perf_counter() - started,
        )
    try:
        return ckpt.paper_result_from_dict(data, arxiv_id)
    except Exception as exc:
        logger.exception("Payload worker khong hop le cho %s", arxiv_id)
        return PaperResult(
            arxiv_id=arxiv_id,
            status=STATUS_FAILED,
            stage="process",
            reason=f"{type(exc).__name__}: {str(exc)[:300]}",
            seconds=time.perf_counter() - started,
        )


def _drain_pool(
    context: RangeContext,
    pool: worker.PaperWorkerPool,
    pending: list[tuple[int, str, float]],
    results: list[PaperResult],
    buffer: list[dict],
    total: int,
) -> None:
    for slot, (index, arxiv_id, started) in enumerate(pending):
        data = pool.collect(slot, context.settings.paper_timeout_s)
        result = _result_from_worker(data, arxiv_id, context.settings, started)
        _record_result(context, results, buffer, index, total, arxiv_id, result)
    pending.clear()


def process_range(
    context: RangeContext, papers: list[tuple[str, Path]], done: dict[str, dict]
) -> tuple[list[PaperResult], int, bool]:
    """Xử lý các bài (tuần tự hoặc theo lô worker CPU), ghi checkpoint theo thứ tự đầu vào."""
    results: list[PaperResult] = []
    resumed = 0
    buffer: list[dict] = []
    interrupted = False
    n_workers = worker.pool_size(context.settings, len(papers))
    single_worker = worker.PaperWorker(context.settings) if n_workers == 1 else None
    pool = worker.PaperWorkerPool(context.settings, n_workers) if n_workers > 1 else None
    pending: list[tuple[int, str, float]] = []
    try:
        for index, (arxiv_id, paper_dir) in enumerate(papers, start=1):
            previous = done.get(arxiv_id)
            if previous and ckpt.resume_skip(previous, context.retry_failed):
                if pending and pool is not None:
                    _drain_pool(context, pool, pending, results, buffer, len(papers))
                resumed += 1
                _record_result(
                    context,
                    results,
                    buffer,
                    index,
                    len(papers),
                    arxiv_id,
                    ckpt.result_from_record(previous, arxiv_id),
                    resumed=True,
                )
                continue

            if pool is None:
                result = process_one(
                    single_worker, paper_dir, arxiv_id, context.settings, context.paths.papers_out
                )
                _record_result(context, results, buffer, index, len(papers), arxiv_id, result)
                continue

            pool.submit(len(pending), paper_dir, arxiv_id, context.paths.papers_out)
            pending.append((index, arxiv_id, time.monotonic()))
            if len(pending) >= pool.size:
                _drain_pool(context, pool, pending, results, buffer, len(papers))

        if pending and pool is not None:
            _drain_pool(context, pool, pending, results, buffer, len(papers))
    except KeyboardInterrupt:
        interrupted = True
        logger.warning("Da dung theo yeu cau; checkpoint da duoc ghi.")
    finally:
        if buffer:
            ckpt.flush_checkpoint(context.paths.checkpoint, buffer)
        if single_worker is not None:
            single_worker.close()
        if pool is not None:
            pool.close()
    return results, resumed, interrupted


def _checkpoint_every(args: argparse.Namespace) -> int:
    if args.checkpoint_every is not None:
        return max(int(args.checkpoint_every), 1)
    try:
        with Path(args.config).open(encoding="utf-8") as handle:
            value = (yaml.safe_load(handle) or {}).get("pipeline", {}).get("checkpoint_every", 1)
    except FileNotFoundError:
        return 1
    try:
        return max(int(value), 1)
    except (TypeError, ValueError):
        return 1


def run_stage(args: argparse.Namespace) -> int:
    """Chạy M2 trên dải bài M1 đã tải, có checkpoint/resume, và xuất ``summary_stats_m2``."""
    settings = M2Settings.from_config(args.config)
    if getattr(args, "workers", None) is not None:
        settings = settings.model_copy(update={"n_workers": int(args.workers)})
    if getattr(args, "no_worker", False):
        settings = settings.model_copy(update={"use_worker": False})
    paths = M2Paths.build(args.name, args.data_root, args.processed_root, args.reports)
    if not paths.papers_in.is_dir():
        logger.error("Khong thay thu muc bai M1: %s", paths.papers_in)
        return EXIT_BAD_INPUT
    paths.papers_out.mkdir(parents=True, exist_ok=True)
    paths.reports.mkdir(parents=True, exist_ok=True)
    papers = list_papers_in_range(paths.papers_in, args.id_start, args.id_end, args.limit)
    if not papers:
        logger.error(
            "Khong co bai nao trong dai %s..%s tai %s", args.id_start, args.id_end, paths.papers_in
        )
        return EXIT_BAD_INPUT
    if args.no_resume:
        paths.checkpoint.unlink(missing_ok=True)
    done = ckpt.load_checkpoint(paths.checkpoint, args.id_start, args.id_end)
    logger.info("M2: %d bai trong dai, %d da xong tu truoc", len(papers), len(done))
    with Profiler(
        watch_dir=paths.papers_out,
        interval=settings.profiler_interval_s,
        disk_every=settings.profiler_disk_every,
    ) as profiler:
        context = RangeContext(
            paths=paths,
            settings=settings,
            id_start=args.id_start,
            id_end=args.id_end,
            checkpoint_every=max(_checkpoint_every(args), 1),
            profiler=profiler,
            retry_failed=getattr(args, "retry_failed", False),
        )
        results, resumed, interrupted = process_range(context, papers, done)
    profile = profiler.summary().model_dump(mode="json")
    summary = build_summary(args, settings, results, resumed, profile)
    write_json(paths.summary, summary)
    logger.info("M2 xong %d bai (bo qua %d nho checkpoint) -> %s", len(results), resumed, paths.summary)
    return EXIT_INTERRUPTED if interrupted else EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Bộ phân tích tham số M2 (``--id_start`` và ``--id-start`` đều dùng được)."""
    parser = argparse.ArgumentParser(description="Chay stage M2 (parse) cho mot dai bai da tai.")

    def add(name: str, **kwargs: Any) -> None:
        parser.add_argument(*dict.fromkeys([name, name.replace("_", "-")]), **kwargs)

    add("--name", default="default", help="Ten bo du lieu (khop --name cua M1)")
    add("--id_start", required=True, help="ID day du dau dai, VD 2506.00788")
    add("--id_end", required=True, help="ID day du cuoi dai, VD 2506.05787")
    add("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    add("--data_root", type=Path, default=Path("data/raw"), help="Thu muc M1 da tai bai ve")
    add("--processed_root", type=Path, default=Path("data/processed"), help="Thu muc xuat cua M2")
    add("--reports", type=Path, default=Path("reports"))
    add("--limit", type=int, default=None, help="Chi xu ly N bai dau (chay thu)")
    add("--checkpoint_every", type=int, default=None, help="Ghi checkpoint sau moi K bai")
    add("--no_resume", action="store_true", help="Bo checkpoint, chay lai tu dau")
    add(
        "--retry_failed",
        action="store_true",
        help="Khi resume, thu lai cac bai status failed (mac dinh bo qua)",
    )
    add("--no_worker", action="store_true", help="Xu ly bai ngay trong tien trinh chinh (bo timeout)")
    add(
        "--workers",
        type=int,
        default=None,
        help="So worker CPU song song (mac dinh 4, toi da cpu_count-1)",
    )
    return parser


def validate_args(args: argparse.Namespace) -> str | None:
    """Trả thông báo lỗi tham số, hoặc None nếu hợp lệ."""
    try:
        validate_id_range(args.id_start, args.id_end)
    except ValueError as exc:
        return str(exc)
    if args.limit is not None and args.limit <= 0:
        return "--limit phai > 0"
    workers = getattr(args, "workers", None)
    if workers is not None and workers <= 0:
        return "--workers phai > 0"
    return None


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI M2 (chạy độc lập). Trả mã thoát (xem ``run_stage``)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    problem = validate_args(args)
    if problem:
        logger.error("LOI: %s", problem)
        return EXIT_BAD_INPUT
    return run_stage(args)
