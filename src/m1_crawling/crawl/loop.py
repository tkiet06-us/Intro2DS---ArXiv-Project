"""Vòng lặp chính: crawl lần lượt từng bài, từng version, có Checkpoint/Resume.
"""

import contextlib
import logging
import math
import threading
import time
from pathlib import Path

from src.common.ids import to_folder_name
from src.common.utils_io import write_json
from src.m1_crawling.crawl.log import (
    SPOOL_SUFFIXES,
    dir_bytes,
    load_log_state,
    summarize,
)
from src.m1_crawling.crawl.metadata import row_n_versions
from src.m1_crawling.crawl.settings import (
    DEFAULT_EXTRACT_WORKERS,
    DEFAULT_MAX_SPOOL_GB,
    DISK_CHECK_EVERY,
    LOG_NAME,
    METADATA_ERRORS_NAME,
    SPOOL_DIRNAME,
    TERMINAL_STATUSES,
    CrawlAbortedError,
    DiskLimitError,
)
from src.m1_crawling.crawl.download_version import (
    crawl_version,
    recover_spool,
    write_metadata_once,
)
from src.m1_crawling.crawl.n_versions import resolve_n_versions
from src.m1_crawling.extract.extractor import (
    STATUS_ERROR,
)
from src.m1_crawling.extract.pipeline import ExtractPipeline, log_direct
from src.m1_crawling.fetch.downloader import PoliteFetcher
from src.m1_crawling.fetch.models import CrawlBlockedError

logger = logging.getLogger(__name__)


def run(
    papers: list[dict],
    out_dir: Path,
    fetcher: PoliteFetcher,
    *,
    write_metadata: bool = True,
    max_consecutive_errors: int = 10,
    resume: bool = True,
    api_fallback: bool = True,
    max_disk_gb: float | None = None,
    spool_dir: Path | None = None,
    extract_workers: int = DEFAULT_EXTRACT_WORKERS,
    max_spool_gb: float = DEFAULT_MAX_SPOOL_GB,
    stop_event: threading.Event | None = None,
) -> dict:
    """Crawl lần lượt từng bài, từng version; có Checkpoint/Resume.

    Tải vẫn TUẦN TỰ (một kết nối, hai lần gửi cách nhau >= 3 giây). Mỗi gói tải xong nằm trong
    ``spool_dir`` và được trích xuất ở luồng nền trong lúc luồng chính chờ/tải version kế tiếp.

    Args:
        papers: Dòng discovery của các bài cần crawl (đã sắp xếp).
        out_dir: Thư mục đầu ra.
        fetcher: Bộ tải lịch sự (MỘT kết nối, có delay).
        write_metadata: Ghi ``metadata.json`` cho mỗi bài.
        max_consecutive_errors: Dừng sau chừng này version lỗi LIÊN TIẾP.
        resume: True bỏ qua version đã xong theo log và dùng lại gói còn trong spool; False tải
            lại tất cả (ghi đè).
        api_fallback: True thì bài thiếu ``n_versions`` được tra bằng arXiv API trước khi crawl.
        max_disk_gb: Dừng (``DiskLimitError``) khi thư mục output CỘNG spool vượt mức này (GB);
            None là không giới hạn. Đo mỗi ``DISK_CHECK_EVERY`` version, nên có thể vượt nhẹ.
        spool_dir: Nơi chứa gói đã tải chờ trích xuất (mặc định ``out_dir/.spool``).
        extract_workers: Số luồng trích xuất chạy nền.
        max_spool_gb: Luồng tải chờ khi gói chưa trích xuất trong spool vượt mức này (GB).
        stop_event: Được đặt thì ngừng tải version mới, trích xuất nốt hàng đợi rồi trả kết quả
            (dùng khi ``run`` chạy trong luồng phụ và người dùng bấm Ctrl+C ở luồng chính).

    Returns:
        Dict tổng hợp (``summarize``), có thêm khóa ``exit_code``, ``n_versions_from_api``,
        ``metadata_errors``, ``revised_dates_incomplete`` và ``stopped``.

    Raises:
        ValueError: Khi còn bài thiếu/sai ``n_versions`` (kiểm tra TRƯỚC khi tải bất kỳ gì).
        CrawlBlockedError: Khi arXiv trả HTTP 403.
        CrawlAbortedError: Khi quá nhiều lỗi liên tiếp (hoặc ``DiskLimitError`` khi đầy đĩa).
    """
    if max_disk_gb is not None and max_disk_gb <= 0:
        raise ValueError(f"max_disk_gb phai > 0, nhan {max_disk_gb}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Kiểm tra (và nếu được, tự điền từ API) n_versions của TẤT CẢ bài trước khi crawl, để
    # không có bài nào âm thầm chỉ tải v1.
    from_api = resolve_n_versions(papers, fetcher, api_fallback=api_fallback)
    log_path = out_dir / LOG_NAME
    spool_dir = Path(spool_dir) if spool_dir is not None else out_dir / SPOOL_DIRNAME
    state = load_log_state(log_path) if resume else {}
    total = sum(row_n_versions(row) for row in papers)

    def is_done(row: dict, version: int) -> bool:
        previous = state.get((row["arxiv_id"], version), {})
        folder = out_dir / to_folder_name(row["arxiv_id"])
        return previous.get("status") in TERMINAL_STATUSES and (folder / f"v{version}").is_dir()

    done_before = sum(
        1 for row in papers for v in range(1, row_n_versions(row) + 1) if is_done(row, v)
    )
    logger.info(
        "Can crawl %d bai / %d version; da xong tu truoc: %d", len(papers), total, done_before
    )
    started = time.monotonic()
    paper_index = {row["arxiv_id"]: index for index, row in enumerate(papers, start=1)}
    counters = {"handled": 0, "consecutive_errors": 0}

    def disk_gb() -> float:
        used = dir_bytes(out_dir)
        if spool_dir.is_dir() and out_dir not in spool_dir.parents:
            used += dir_bytes(spool_dir)
        return used / 1024**3

    def handle(record: dict) -> None:
        """Nhận kết quả cuối của một version (từ luồng tải hoặc từ hàng đợi trích xuất)."""
        state[(record["arxiv_id"], int(record["version"]))] = record
        counters["handled"] += 1
        counters["consecutive_errors"] = (
            counters["consecutive_errors"] + 1 if record["status"] == STATUS_ERROR else 0
        )
        _log_progress(
            record,
            paper_index.get(record["arxiv_id"], 0),
            len(papers),
            counters["handled"],
            total - done_before,
            started,
        )
        if counters["consecutive_errors"] >= max_consecutive_errors:
            raise CrawlAbortedError(
                f"{counters['consecutive_errors']} loi lien tiep, dung de tranh dan dap"
            )
        if max_disk_gb is not None and counters["handled"] % DISK_CHECK_EVERY == 0:
            used = disk_gb()
            if used > max_disk_gb:
                raise DiskLimitError(
                    f"Dia output {used:.2f} GB vuot --max_disk_gb {max_disk_gb} GB "
                    f"(da xu ly {counters['handled']} version trong lan chay nay)"
                )

    def crawl_one(row: dict, version: int) -> None:
        """Tải một version (nếu chưa xong) và chuyển kết quả cho ``handle``/hàng đợi."""
        if is_done(row, version) or (row["arxiv_id"], version) in in_flight:
            return  # resume: version này đã xong, hoặc gói của nó vừa được lấy lại từ spool
        folder = out_dir / to_folder_name(row["arxiv_id"])
        previous = state.get((row["arxiv_id"], version), {})
        try:
            folder.mkdir(parents=True, exist_ok=True)
            record = crawl_version(
                fetcher,
                row,
                version,
                folder,
                log_path,
                # truyền bộ đếm "lỗi mềm" từ log để giới hạn số lần thử lại
                prev_soft_errors=int(previous.get("soft_errors") or 0),
                spool_dir=spool_dir,
                pipeline=pipeline,
            )
        except (CrawlBlockedError, CrawlAbortedError):
            raise  # phải dừng cả chương trình
        except Exception as exc:  # noqa: BLE001  lưới an toàn cuối cùng
            logger.exception("Loi bat ngo o %sv%d", row["arxiv_id"], version)
            record = {
                "arxiv_id": row["arxiv_id"],
                "version": version,
                "status": STATUS_ERROR,
                "reason": f"{type(exc).__name__}: {str(exc)[:300]}",
                "soft_errors": int(previous.get("soft_errors") or 0),
            }
            try:
                log_direct(log_path, record, pipeline)
            except OSError:
                logger.error("Khong ghi duoc log cho %sv%d", row["arxiv_id"], version)
        if record is not None:
            handle(record)
        pipeline.settle()

    metadata_errors: list[dict] = []
    revised_incomplete: list[dict] = []
    in_flight: set[tuple[str, int]] = set()
    stopped = False
    pipeline = ExtractPipeline(handle, extract_workers, max_spool_gb * 1024**3)
    try:
        if resume:
            # Gói đã tải xong từ lần chạy trước nhưng chưa kịp trích xuất: làm tiếp, KHÔNG tải lại.
            for job in recover_spool(spool_dir, papers, state, out_dir, log_path):
                logger.info("Lay lai tu spool: %sv%d", job.row["arxiv_id"], job.version)
                in_flight.add((job.row["arxiv_id"], job.version))
                pipeline.submit(job)
        elif spool_dir.is_dir():
            for path in spool_dir.iterdir():
                if path.is_file() and path.name.endswith(SPOOL_SUFFIXES):
                    path.unlink(missing_ok=True)
        for row in papers:
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break
            if write_metadata:
                # ghi TRƯỚC khi tải: ngắt giữa chừng vẫn có metadata
                issues = write_metadata_once(out_dir / to_folder_name(row["arxiv_id"]), row)
                if "error" in issues:
                    metadata_errors.append({"arxiv_id": row["arxiv_id"], "error": issues["error"]})
                if "revised_dates_missing" in issues:
                    revised_incomplete.append(
                        {
                            "arxiv_id": row["arxiv_id"],
                            "missing_versions": issues["revised_dates_missing"],
                        }
                    )
            for version in range(1, row_n_versions(row) + 1):
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    break
                crawl_one(row, version)
            if stopped:
                break
        if stopped:
            logger.warning("Nhan lenh dung: ngung tai, trich xuat not hang doi")
        pipeline.flush()
    finally:
        pipeline.close()  # Ctrl+C/lỗi: vẫn trích xuất nốt những gói đã tải rồi mới thoát
    with contextlib.suppress(OSError):
        spool_dir.rmdir()  # chỉ xóa được khi rỗng; còn file .part thì để lại cho lần sau
    summary = summarize(state, papers, out_dir, time.monotonic() - started)
    summary["exit_code"] = 1 if summary["by_status"].get(STATUS_ERROR) else 0
    summary["n_versions_from_api"] = from_api
    summary["stopped"] = stopped
    # Đưa vào summary (và file riêng) thay vì chỉ log ra console
    summary["metadata_errors"] = metadata_errors
    summary["revised_dates_incomplete"] = revised_incomplete
    if metadata_errors:
        write_json(out_dir / METADATA_ERRORS_NAME, metadata_errors)
    return summary


def _log_progress(
    record: dict, paper_index: int, n_papers: int, done: int, todo: int, started: float
) -> None:
    """In một dòng tiến độ có ước lượng thời gian còn lại (dựa trên tốc độ lần chạy này)."""
    elapsed = time.monotonic() - started
    eta_min = (elapsed / done) * max(todo - done, 0) / 60 if done else math.nan
    logger.info(
        "[bai %d/%d | %d/%d version | ETA %.0f phut] %sv%d %s%s %s -> %s byte",
        paper_index,
        n_papers,
        done,
        todo,
        eta_min,
        record["arxiv_id"],
        record["version"],
        record["status"],
        f" ({record['reason']})" if record.get("reason") else "",
        record.get("size_before", "-"),
        record.get("size_after", "-"),
    )
