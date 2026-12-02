"""Nơi nhận body khi tải: bộ nhớ hoặc file ``.part`` (hỗ trợ tải tiếp bằng ``Range``).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from src.m1_crawling.fetch.models import (
    MAX_ATTEMPT_LOG,
    FetchError,
    FetchResult,
    TooLargeError,
)


@dataclass
class Telemetry:
    """Số đo cộng dồn qua các lần thử của MỘT URL."""

    attempts: int = 0
    wait_seconds: float = 0.0
    transfer_seconds: float = 0.0
    attempt_log: list[dict] = field(default_factory=list)

    def record(self, error: str | None, n_bytes: int, seconds: float) -> None:
        self.transfer_seconds += seconds
        if len(self.attempt_log) < MAX_ATTEMPT_LOG:
            self.attempt_log.append(
                {"error": error, "bytes": n_bytes, "seconds": round(seconds, 2)}
            )

    def attach(self, exc: FetchError) -> FetchError:
        exc.attempts = self.attempts
        exc.wait_seconds = self.wait_seconds
        exc.transfer_seconds = self.transfer_seconds
        exc.attempt_log = self.attempt_log
        return exc


class MemorySink:
    """Giữ body trong RAM (cho ``get``: chỉ dùng với response nhỏ như arXiv API)."""

    def __init__(self) -> None:
        self.buffer = bytearray()

    def size(self) -> int:
        return len(self.buffer)

    def reset(self) -> None:
        self.buffer.clear()

    def append(self, chunks: "Callable[[], object]", max_bytes: int) -> None:
        for chunk in chunks():
            self.buffer.extend(chunk)
            if len(self.buffer) > max_bytes:
                raise TooLargeError("file tai ve qua lon", downloaded=len(self.buffer))


class FileSink:
    """Ghi body thẳng xuống file ``.part`` (cho ``download``)."""

    def __init__(self, part: Path) -> None:
        self.part = part

    def size(self) -> int:
        try:
            return self.part.stat().st_size
        except OSError:
            return 0

    def reset(self) -> None:
        self.part.unlink(missing_ok=True)

    def append(self, chunks: "Callable[[], object]", max_bytes: int) -> None:
        total = self.size()
        self.part.parent.mkdir(parents=True, exist_ok=True)
        with self.part.open("ab") as handle:
            for chunk in chunks():
                handle.write(chunk)
                total += len(chunk)
                if total > max_bytes:
                    raise TooLargeError("file tai ve qua lon", downloaded=total)


@dataclass
class Attempt:
    """Kết quả MỘT lần gửi request (chưa quyết định có thử lại hay không)."""

    done: FetchResult | None = None  # có giá trị: xong, trả về luôn
    error: str = "khong ro"
    retry_after: float | None = None
    quiet: bool = False  # lỗi đứt kết nối thường gặp: không cần log ồn ào
