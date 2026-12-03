"""Quản lý tiến trình con xử lý từng bài (cô lập crash & timeout)."""

from __future__ import annotations

import logging
import multiprocessing
import signal
import time
from pathlib import Path
from typing import Any

from src.m2_parsing.pipeline.processor import process_paper_m2
from src.m2_parsing.pipeline.settings import STATUS_FAILED, M2Settings

logger = logging.getLogger(__name__)


def effective_workers(settings: M2Settings) -> int:
    """Số worker CPU thực tế: 0 nếu tắt worker, else ``min(n_workers, cpu_count-1)``."""
    if not settings.use_worker:
        return 0
    return min(settings.n_workers, max(1, multiprocessing.cpu_count() - 1))


def pool_size(settings: M2Settings, n_papers: int) -> int:
    """Không dựng nhiều worker hơn số bài cần xử lý (tiết kiệm spawn khi chạy test)."""
    return min(effective_workers(settings), max(1, n_papers))


def _worker_loop(conn: Any, settings_dict: dict) -> None:
    """Tiến trình con: nhận từng bài qua ``conn``, trả ``PaperResult`` dạng dict."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = M2Settings(**settings_dict)
    try:
        while True:
            task = conn.recv()
            if task is None:
                break
            paper_dir, arxiv_id, out_dir = task
            try:
                result = process_paper_m2(Path(paper_dir), arxiv_id, settings, Path(out_dir))
                payload = result.to_dict()
            except Exception as exc:
                logger.exception("Loi bat ngo khi xu ly %s trong worker", arxiv_id)
                payload = {
                    "arxiv_id": arxiv_id,
                    "status": STATUS_FAILED,
                    "stage": "process",
                    "reason": f"{type(exc).__name__}: {str(exc)[:300]}",
                }
            conn.send(payload)
    except EOFError:
        logger.warning("Worker mat ket noi voi tien trinh cha, dung lai.")
    finally:
        conn.close()


class PaperWorker:
    """Một tiến trình con bền vững xử lý từng bài, bị hủy khi một bài vượt thời gian."""

    def __init__(self, settings: M2Settings, target: Any = _worker_loop) -> None:
        self._settings = settings
        self._target = target
        self._context = multiprocessing.get_context("spawn")
        self._process: Any = None
        self._conn: Any = None
        self._busy = False
        self._current_id = ""
        self._sent_at = 0.0
        self._pending_failure: dict | None = None
        self._start()

    def _start(self) -> None:
        parent_conn, child_conn = self._context.Pipe()
        self._process = self._context.Process(
            target=self._target, args=(child_conn, self._settings.model_dump()), daemon=True
        )
        self._process.start()
        child_conn.close()
        self._conn = parent_conn
        self._busy = False
        self._current_id = ""
        self._sent_at = 0.0
        self._pending_failure = None

    def submit(self, paper_dir: Path, arxiv_id: str, out_dir: Path) -> None:
        """Gửi bài cho worker mà không chờ kết quả."""
        if self._busy:
            raise RuntimeError("worker dang xu ly bai khac")
        if self._conn is None or self._process is None or not self._process.is_alive():
            self._kill()
            self._start()
        self._busy = True
        self._current_id = arxiv_id
        self._sent_at = time.monotonic()
        self._pending_failure = None
        try:
            self._conn.send((str(paper_dir), arxiv_id, str(out_dir)))
        except (EOFError, OSError):
            logger.error("%s: worker chet khi gui bai", arxiv_id)
            self._kill()
            self._busy = True
            self._current_id = arxiv_id
            self._sent_at = time.monotonic()
            self._pending_failure = {
                "arxiv_id": arxiv_id,
                "status": STATUS_FAILED,
                "stage": "worker",
                "reason": "worker crash",
            }

    def collect(self, timeout: float) -> dict | None:
        """Chờ bài đã gửi; ``None`` nếu vượt ``timeout`` (tính từ lúc ``submit``)."""
        if not self._busy:
            return None
        arxiv_id = self._current_id
        if self._pending_failure is not None:
            payload = self._pending_failure
            self._pending_failure = None
            self._busy = False
            self._current_id = ""
            return payload
        remaining = max(timeout - (time.monotonic() - self._sent_at), 0.0)
        try:
            if self._conn is not None and self._conn.poll(remaining):
                payload = self._conn.recv()
                self._busy = False
                self._current_id = ""
                return payload
        except (EOFError, OSError):
            logger.error("%s: worker chet giua chung", arxiv_id)
            self._kill()
            return {
                "arxiv_id": arxiv_id,
                "status": STATUS_FAILED,
                "stage": "worker",
                "reason": "worker crash",
            }
        logger.error("%s: vuot %.1fs, huy worker", arxiv_id, timeout)
        self._kill()
        return None

    def run(
        self, paper_dir: Path, arxiv_id: str, out_dir: Path, timeout: float
    ) -> dict | None:
        """Gửi một bài cho worker và chờ kết quả."""
        self.submit(paper_dir, arxiv_id, out_dir)
        return self.collect(timeout)

    def _kill(self) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.join(timeout=5)
            if self._process.is_alive():
                self._process.kill()
                self._process.join()
        if self._conn is not None:
            self._conn.close()
        self._process = None
        self._conn = None
        self._busy = False
        self._current_id = ""
        self._pending_failure = None

    def close(self) -> None:
        """Dừng worker êm ái; kill nếu không thoát kịp."""
        if self._process is None:
            return
        if self._busy:
            self._kill()
            return
        try:
            if self._conn is not None:
                self._conn.send(None)
                self._process.join(timeout=5)
        except (OSError, ValueError):
            logger.warning("Khong gui duoc lenh dung worker, se kill.")
        if self._process.is_alive():
            self._kill()
        else:
            if self._conn is not None:
                self._conn.close()
            self._process = None
            self._conn = None


class PaperWorkerPool:
    """Nhóm worker CPU độc lập: gửi một lô bài rồi thu kết quả theo đúng thứ tự đầu vào."""

    def __init__(self, settings: M2Settings, size: int, target: Any = _worker_loop) -> None:
        self.size = max(1, size)
        self.workers = [PaperWorker(settings, target=target) for _ in range(self.size)]

    def submit(self, slot: int, paper_dir: Path, arxiv_id: str, out_dir: Path) -> None:
        self.workers[slot].submit(paper_dir, arxiv_id, out_dir)

    def collect(self, slot: int, timeout: float) -> dict | None:
        return self.workers[slot].collect(timeout)

    def close(self) -> None:
        for worker in self.workers:
            worker.close()
