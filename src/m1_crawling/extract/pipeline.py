"""Hàng đợi nối luồng tải (tuần tự) với các luồng trích xuất ``.tex``/``.bib`` chạy nền.
"""

import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from src.m1_crawling.crawl.log import append_log, current_rss_mb
from src.m1_crawling.crawl.settings import (
    DEFAULT_EXTRACT_WORKERS,
    DEFAULT_MAX_SPOOL_GB,
    MAX_SOFT_RETRIES,
    RETRYABLE_REASONS,
)
from src.m1_crawling.extract.extractor import STATUS_ERROR, Extracted
from src.m1_crawling.extract.stream import extract_from_path
from src.m1_crawling.extract.writer import rmtree_with_retry, staging_dir, write_version
from src.m1_crawling.fetch.models import meta_path

logger = logging.getLogger(__name__)


@dataclass
class Spooled:
    """Một version đã qua bước tải, đang chờ trích xuất.

    Attributes:
        row: Dòng discovery của bài.
        version: Số version.
        folder: Thư mục của bài.
        log_path: File log checkpoint.
        meta: Mô tả lần tải (``url``, ``http_status``, ``attempts``, ``seconds``...), cùng nội
            dung với file ``.meta.json`` trong spool.
        src: Gói đã tải; None khi không có body (404/410, PDF bỏ body, quá lớn).
        preset: Kết quả đã biết mà không cần đọc gói (đi kèm ``src=None``).
        prev_soft_errors: Số lần version này đã gặp ``RETRYABLE_REASONS`` ở các lần trước.
    """

    row: dict
    version: int
    folder: Path
    log_path: Path
    meta: dict
    src: Path | None = None
    preset: Extracted | None = None
    prev_soft_errors: int = 0

    @property
    def spool_bytes(self) -> int:
        """Dung lượng gói đang nằm chờ trong spool."""
        return int(self.meta.get("size") or 0) if self.src is not None else 0


def extract_version(job: Spooled) -> dict:
    """Trích xuất và ghi MỘT version đã tải; luôn ghi một dòng log rồi dọn file spool.

    ``extract_from_path`` và ``write_version`` nằm TRONG try: một version lỗi (đĩa đầy, tên file
    lạ...) chỉ ghi log ``error`` kèm tên lỗi rồi đi tiếp. Gặp ``RETRYABLE_REASONS`` mà chưa hết
    ``MAX_SOFT_RETRIES`` lượt thì ``status`` là ``error`` và KHÔNG tạo thư mục ``v{n}``.

    Returns:
        Bản ghi log vừa ghi (đã có ``status``).
    """
    arxiv_id, version, meta = job.row["arxiv_id"], job.version, job.meta
    started = time.monotonic()
    record: dict = {"arxiv_id": arxiv_id, "version": version, "url": meta.get("url")}
    status: str = STATUS_ERROR
    reason: str | None = None
    soft_errors = job.prev_soft_errors
    extracted = job.preset
    tmp: Path | None = None
    wrote = False
    try:
        tmp = staging_dir(job.folder, version)
        if extracted is None:
            extracted = extract_from_path(job.src, tmp)
        retryable = extracted.reason in RETRYABLE_REASONS
        if retryable:
            soft_errors += 1
        if retryable and soft_errors < MAX_SOFT_RETRIES:
            # html_response / corrupt_archive: ghi error, KHÔNG tạo v{n} nên resume sẽ thử lại.
            # Lần thứ MAX_SOFT_RETRIES mà vẫn gặp thì rơi xuống nhánh dưới và chốt empty.
            status, reason = STATUS_ERROR, extracted.reason
        else:
            write_version(job.folder, version, tmp)
            wrote = True
            status, reason = extracted.status, extracted.reason
    except Exception as exc:  # noqa: BLE001  (cố ý bắt rộng: một version hỏng không giết pipeline)
        logger.exception("Loi khi xu ly %sv%d", arxiv_id, version)
        status, reason = STATUS_ERROR, f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        if tmp is not None and not wrote:
            rmtree_with_retry(tmp, ignore_errors=True)
    if extracted is None:  # lỗi xảy ra ngay lúc giải nén: không có số liệu phân tích
        extracted = Extracted(STATUS_ERROR)
    kept = extracted.kept if wrote else {}
    extract_seconds = time.monotonic() - started
    download_seconds = float(meta.get("seconds") or 0.0)
    record.update(
        status=status,
        reason=reason,
        soft_errors=soft_errors,
        http_status=meta.get("http_status"),
        content_type=meta.get("content_type"),
        attempts=meta.get("attempts"),
        archive_bytes=int(meta.get("size") or 0) or extracted.size_before,
        size_before=extracted.size_before,
        size_after=sum(kept.values()),
        n_files_before=extracted.n_files_before,
        n_files_after=len(kept),
        files=sorted(kept)[:50],
        skipped=extracted.skipped[:20],
        seconds=round(download_seconds, 2),  # chỉ phần tải (gồm chờ delay và thử lại)
        wait_seconds=meta.get("wait_seconds"),  # tổng thời gian ngủ: delay + backoff
        transfer_seconds=meta.get("transfer_seconds"),  # tổng thời gian có kết nối mở
        attempt_log=meta.get("attempt_log") or [],
        extract_seconds=round(extract_seconds, 3),  # giải nén + ghi đĩa
        # Toàn bộ version = tải + trích xuất; KHÔNG tính thời gian nằm chờ trong hàng đợi.
        wall_seconds=round(download_seconds + extract_seconds, 2),
        rss_mb=current_rss_mb(),
    )
    if meta.get("body_skipped"):
        record["body_skipped"] = True
    append_log(job.log_path, record)
    if (
        job.src is not None
    ):  # log đã ghi xong mới xóa gói: bị ngắt ở giữa thì lần sau trích xuất lại
        job.src.unlink(missing_ok=True)
        meta_path(job.src).unlink(missing_ok=True)
    return record


def _extract_job(job: Spooled) -> dict:
    """Bọc ``extract_version`` cho luồng nền: mọi lỗi còn sót thành bản ghi ``error``."""
    try:
        return extract_version(job)
    except Exception as exc:  # noqa: BLE001  (lưới an toàn: ví dụ không ghi được log)
        logger.exception("Loi bat ngo khi trich xuat %sv%d", job.row["arxiv_id"], job.version)
        return {
            "arxiv_id": job.row["arxiv_id"],
            "version": job.version,
            "status": STATUS_ERROR,
            "reason": f"{type(exc).__name__}: {str(exc)[:300]}",
            "soft_errors": job.prev_soft_errors,
        }


class ExtractPipeline:
    """Hàng đợi có giới hạn nối luồng tải (tuần tự) với các luồng trích xuất chạy nền.

    Luồng tải gọi ``submit`` rồi đi tải version kế tiếp ngay; việc giải nén/ghi đĩa diễn ra song
    song. Kết quả được trả về ``on_record`` THEO ĐÚNG THỨ TỰ nộp, nên bộ đếm lỗi liên tiếp giữ
    nguyên nghĩa như khi chạy tuần tự. Dòng ``crawl_log.jsonl`` do chính luồng trích xuất ghi khi
    xong: với 1 luồng (mặc định) thứ tự dòng trùng thứ tự nộp; với nhiều luồng thì có thể đảo
    giữa các version, điều này vô hại vì ``load_log_state`` đọc theo (bài, version).
    """

    def __init__(
        self,
        on_record: Callable[[dict], None],
        workers: int = DEFAULT_EXTRACT_WORKERS,
        max_spool_bytes: float = DEFAULT_MAX_SPOOL_GB * 1024**3,
    ) -> None:
        """Khởi tạo.

        Args:
            on_record: Hàm nhận bản ghi log của từng version đã trích xuất xong (gọi ở luồng tải).
            workers: Số luồng trích xuất (tối thiểu 1).
            max_spool_bytes: ``submit`` sẽ chờ khi tổng dung lượng gói chưa trích xuất vượt mức này.
        """
        self._on_record = on_record
        self._workers = max(int(workers), 1)
        self._max_pending = 2 * self._workers
        self._max_spool_bytes = max_spool_bytes
        self._pending: deque[tuple[Spooled, Future]] = deque()
        self._executor = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="extract")

    def submit(self, job: Spooled) -> None:
        """Đưa một version vào hàng đợi; chờ (backpressure) nếu hàng đợi hoặc spool đang đầy."""
        self._pending.append((job, self._executor.submit(_extract_job, job)))
        self.settle()

    def _over_limit(self) -> bool:
        if len(self._pending) > self._max_pending:
            return True
        return sum(job.spool_bytes for job, _ in self._pending) > self._max_spool_bytes

    def settle(self) -> None:
        """Nhận các kết quả đã xong ở đầu hàng; chỉ CHỜ khi đang vượt giới hạn."""
        while self._pending and (self._pending[0][1].done() or self._over_limit()):
            _, future = self._pending.popleft()
            self._on_record(future.result())

    def flush(self) -> None:
        """Chờ và nhận hết mọi kết quả đang treo (gọi trước khi ghi một dòng log trực tiếp)."""
        while self._pending:
            _, future = self._pending.popleft()
            self._on_record(future.result())

    def close(self) -> None:
        """Chờ các việc đã nộp chạy xong (kể cả khi đang dừng vì lỗi/Ctrl+C) rồi đóng luồng."""
        self._executor.shutdown(wait=True)


def log_direct(log_path: Path, record: dict, pipeline: "ExtractPipeline | None") -> None:
    """Ghi một dòng log từ luồng tải, SAU khi các version trước đó đã trích xuất và ghi log xong."""
    if pipeline is not None:
        pipeline.flush()
    append_log(log_path, record)
