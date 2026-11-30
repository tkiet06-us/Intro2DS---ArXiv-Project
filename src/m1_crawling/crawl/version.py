"""Tải và trích xuất MỘT version; khôi phục spool khi khởi động lại.
"""

import json
import logging
import time
from pathlib import Path

from src.common.ids import to_folder_name
from src.common.utils_io import write_json
from src.m1_crawling.crawl.log import SPOOL_SUFFIXES, current_rss_mb, spool_stem
from src.m1_crawling.crawl.metadata import build_metadata, revised_dates, row_n_versions
from src.m1_crawling.crawl.settings import (
    SPOOL_DIRNAME,
    SRC_URL,
    STATUS_BLOCKED,
    TERMINAL_STATUSES,
)
from src.m1_crawling.extract.extractor import (
    STATUS_EMPTY,
    STATUS_ERROR,
    Extracted,
)
from src.m1_crawling.extract.pipeline import (
    ExtractPipeline,
    Spooled,
    extract_version,
    log_direct,
)
from src.m1_crawling.fetch.downloader import PoliteFetcher
from src.m1_crawling.fetch.models import (
    CrawlBlockedError,
    FetchError,
    TooLargeError,
    meta_path,
)

logger = logging.getLogger(__name__)


def crawl_version(
    fetcher: PoliteFetcher,
    row: dict,
    version: int,
    folder: Path,
    log_path: Path,
    prev_soft_errors: int = 0,
    *,
    spool_dir: Path | None = None,
    pipeline: "ExtractPipeline | None" = None,
) -> dict | None:
    """Tải MỘT version xuống spool rồi trích xuất (ngay tại chỗ hoặc qua ``pipeline``).

    Args:
        fetcher: Bộ tải lịch sự.
        row: Dòng discovery của bài.
        version: Số version.
        folder: Thư mục của bài.
        log_path: File log checkpoint.
        prev_soft_errors: Số lần version này đã gặp ``RETRYABLE_REASONS`` ở các lần chạy trước
            (lấy từ ``soft_errors`` trong log; ``run`` truyền vào).
        spool_dir: Nơi chứa gói đã tải (mặc định ``<thư mục cha của folder>/.spool``).
        pipeline: Có thì việc trích xuất được nộp vào hàng đợi chạy nền và hàm trả None (bản ghi
            sẽ tới ``on_record`` của pipeline); không có thì trích xuất ngay và trả bản ghi.

    Returns:
        Bản ghi log vừa ghi, hoặc None nếu version đã được nộp cho ``pipeline``.

    Raises:
        CrawlBlockedError: Khi arXiv trả HTTP 403 (đã ghi log ``blocked`` trước khi raise).
    """
    arxiv_id = row["arxiv_id"]
    url = SRC_URL.format(arxiv_id=arxiv_id, version=version)
    spool_dir = Path(spool_dir) if spool_dir is not None else folder.parent / SPOOL_DIRNAME
    src: Path | None = spool_dir / f"{spool_stem(arxiv_id, version)}.src"
    record: dict = {"arxiv_id": arxiv_id, "version": version, "url": url}
    started = time.monotonic()
    preset: Extracted | None = None
    try:
        fetched = fetcher.download(url, src)
    except CrawlBlockedError as exc:
        record.update(status=STATUS_BLOCKED, reason=str(exc))
        log_direct(log_path, record, pipeline)
        raise
    except TooLargeError as exc:
        # Quá lớn thì thử lại cũng vô ích: chốt record rỗng với reason too_large.
        meta = {
            "url": url,
            "http_status": 200,
            "content_type": None,
            "attempts": exc.attempts or 1,
            "seconds": time.monotonic() - started,
            "wait_seconds": round(exc.wait_seconds, 2),
            "transfer_seconds": round(exc.transfer_seconds, 2),
            "attempt_log": exc.attempt_log,
        }
        src, preset = None, Extracted(STATUS_EMPTY, "too_large", size_before=exc.downloaded)
    except FetchError as exc:
        elapsed = round(time.monotonic() - started, 2)
        record.update(
            status=STATUS_ERROR,
            reason=str(exc),
            soft_errors=prev_soft_errors,  # giữ bộ đếm, lỗi mạng không làm nó về 0
            attempts=exc.attempts or None,
            seconds=elapsed,
            wait_seconds=round(exc.wait_seconds, 2),
            transfer_seconds=round(exc.transfer_seconds, 2),
            attempt_log=exc.attempt_log,
            wall_seconds=elapsed,
            rss_mb=current_rss_mb(),
        )
        log_direct(log_path, record, pipeline)
        return record
    else:
        meta = {"url": url, **fetched.to_meta()}
        if fetched.status_code in (404, 410):
            src, preset = None, Extracted(STATUS_EMPTY, f"http_{fetched.status_code}")
        elif fetched.body_skipped:
            # Version chỉ có PDF: không tải body. size_before lấy từ Content-Length (0 nếu thiếu).
            meta["body_skipped"] = True
            src = None
            preset = Extracted(
                STATUS_EMPTY,
                "pdf_only",
                size_before=fetched.content_length or 0,
                n_files_before=1,
            )
    job = Spooled(row, version, folder, log_path, meta, src, preset, prev_soft_errors)
    if pipeline is None:
        return extract_version(job)
    pipeline.submit(job)
    return None


def recover_spool(
    spool_dir: Path,
    papers: list[dict],
    state: dict[tuple[str, int], dict],
    out_dir: Path,
    log_path: Path,
) -> list[Spooled]:
    """Quét spool lúc khởi động để KHÔNG tải lại những gì đã có trên đĩa.

    - Có ``.src`` kèm meta mà version chưa xong: trả về để trích xuất thẳng.
    - Có ``.part``: để nguyên, ``PoliteFetcher.download`` sẽ tải tiếp bằng ``Range``.
    - File của version đã xong (mồ côi), ``.src`` thiếu meta, meta lẻ: xóa.
    File không thuộc các bài đang chạy thì không đụng tới.

    Returns:
        Các version sẵn sàng trích xuất, sắp theo tên.
    """
    if not spool_dir.is_dir():
        return []
    wanted = {
        spool_stem(row["arxiv_id"], v): (row, v)
        for row in papers
        for v in range(1, row_n_versions(row) + 1)
    }
    jobs: list[Spooled] = []
    for path in sorted(spool_dir.iterdir()):
        suffix = next((s for s in SPOOL_SUFFIXES if path.name.endswith(s)), None)
        if suffix is None or not path.is_file():
            continue
        stem = path.name[: -len(suffix)]
        if stem not in wanted:
            continue
        row, version = wanted[stem]
        folder = out_dir / to_folder_name(row["arxiv_id"])
        previous = state.get((row["arxiv_id"], version), {})
        finished = previous.get("status") in TERMINAL_STATUSES and (folder / f"v{version}").is_dir()
        src = spool_dir / f"{stem}.src"
        if finished:
            path.unlink(missing_ok=True)
        elif suffix == ".src":
            try:
                meta = json.loads(meta_path(src).read_text(encoding="utf-8"))
                meta["size"] = src.stat().st_size
            except (OSError, ValueError, TypeError, AttributeError):
                logger.warning("Spool %s thieu/hong meta: xoa de tai lai", path.name)
                path.unlink(missing_ok=True)
                continue
            jobs.append(
                Spooled(
                    row,
                    version,
                    folder,
                    log_path,
                    meta,
                    src,
                    prev_soft_errors=int(previous.get("soft_errors") or 0),
                )
            )
        elif suffix == ".meta.json" and not src.exists():
            path.unlink(missing_ok=True)  # meta lẻ (bị ngắt ngay trước khi đổi tên .part -> .src)
    return jobs


def write_metadata_once(folder: Path, row: dict) -> dict:
    """Ghi ``metadata.json`` của bài nếu chưa có (không cần mạng, nên làm trước khi tải).

    Args:
        folder: Thư mục của bài.
        row: Dòng discovery của bài.

    Returns:
        Dict các vấn đề phát hiện (rỗng nếu êm): ``error`` (str) khi không dựng được metadata
        hợp lệ, ``revised_dates_missing`` (list[int]) là các version thiếu ngày. ``run`` gom
        chúng vào summary để không chỉ nằm trên console.
    """
    issues: dict = {}
    _, missing = revised_dates(row)  # [Review #9] kiểm tra cả khi metadata.json đã có
    if missing:
        issues["revised_dates_missing"] = missing
    target = folder / "metadata.json"
    if target.exists():
        return issues
    try:
        metadata = build_metadata(row)
    # [Review #7] pydantic.ValidationError là con của ValueError; thêm TypeError cho dữ liệu sai
    # kiểu (authors không phải list...). Trả lỗi về cho run() ghi vào summary thay vì chỉ log.
    except (ValueError, TypeError) as exc:
        logger.error("metadata %s khong hop le: %s", row["arxiv_id"], exc)
        issues["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        return issues
    folder.mkdir(parents=True, exist_ok=True)
    write_json(target, metadata)
    return issues
