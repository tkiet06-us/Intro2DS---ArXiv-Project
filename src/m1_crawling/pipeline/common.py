"""Mã thoát, đường dẫn, trạng thái từng giai đoạn và hàm tiện ích dùng chung của runner M1.
"""
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.m1_crawling.crawl.metadata import row_n_versions
from src.m1_crawling.crawl.settings import CrawlAbortedError, DiskLimitError
from src.m1_crawling.fetch.models import CrawlBlockedError

logger = logging.getLogger(__name__)


EXIT_OK, EXIT_PARTIAL, EXIT_BAD_INPUT, EXIT_BLOCKED, EXIT_ABORTED, EXIT_DISK, EXIT_DISCOVERY = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
)
STOP_JOIN_S = 60.0  # sau Ctrl+C: chờ luồng arXiv dừng gọn (xong request đang chạy + trích xuất nốt)


class DiscoveryFailedError(RuntimeError):
    """Tiến trình con discovery.py thoát với mã lỗi."""


@dataclass
class Paths:
    """Các đường dẫn của một lần chạy, suy ra từ ``--name`` để nhiều người không đè dữ liệu nhau."""

    discovery: Path
    out_dir: Path
    reports: Path
    spool: Path  # gói đã tải chờ trích xuất

    @classmethod
    def build(
        cls, name: str, data_root: Path, reports: Path, sources_root: Path | None = None
    ) -> "Paths":
        # Mặc định data/raw -> data/sources/<name> (khớp paths.sources trong config.yaml).
        sources_root = sources_root or Path(data_root).parent / "sources"
        return cls(
            data_root / f"discovery_{name}.jsonl",
            data_root / f"papers_{name}",
            reports,
            Path(sources_root) / name,
        )

    def report(self, stem: str, name: str) -> Path:
        return self.reports / f"{stem}_{name}.json"


@dataclass
class Stage:
    """Kết quả của một luồng (giá trị trả về hoặc lỗi) cùng thời gian chạy."""

    name: str
    value: Any = None
    error: Exception | None = None
    seconds: float = 0.0


def start_stage(stage: Stage, func: Callable[[], Any]) -> threading.Thread:
    """Chạy ``func`` ở luồng nền; mọi lỗi được giữ lại trong ``stage.error`` thay vì mất im lặng."""

    def target() -> None:
        started = time.monotonic()
        try:
            stage.value = func()
        except Exception as exc:  # noqa: BLE001  (cố ý: một luồng lỗi không được giết luồng kia)
            logger.exception("Luong %s that bai", stage.name)
            stage.error = exc
        finally:
            stage.seconds = time.monotonic() - started

    thread = threading.Thread(target=target, name=stage.name, daemon=True)
    thread.start()
    return thread


def read_ranges(path: Path) -> list[tuple[str, str]]:
    """Đọc file dải ID (mỗi dòng ``ID_dau ID_cuoi``, ``#`` là comment) giống discovery.py."""
    ranges = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#")[0].strip()
        if line:
            parts = line.replace(",", " ").split()
            if len(parts) != 2:
                raise ValueError(f"{path}:{lineno}: can 2 ID, gap {line!r}")
            ranges.append((parts[0], parts[1]))
    if not ranges:
        raise ValueError(f"{path} khong co dai nao")
    return sorted(ranges)


def exit_code_for(
    stages: dict[str, Stage], crawl_summary: dict | None, s2_results: list[Any]
) -> int:
    """Chọn mã thoát theo mức nghiêm trọng của lỗi (chặn > đầy đĩa > dừng > lỗi thường)."""
    error = stages["arxiv"].error
    if isinstance(error, CrawlBlockedError):
        return EXIT_BLOCKED
    if isinstance(error, DiskLimitError):
        return EXIT_DISK
    if isinstance(error, CrawlAbortedError):
        return EXIT_ABORTED
    if isinstance(error, ValueError):
        return EXIT_BAD_INPUT
    if error is not None or stages["s2"].error is not None:
        return EXIT_PARTIAL
    if any(result.status == "failed" for result in s2_results):
        return EXIT_PARTIAL
    return int(crawl_summary["exit_code"]) if crawl_summary else EXIT_OK


def eta_line(papers: list[dict], delay: float) -> str:
    try:
        versions = sum(row_n_versions(row) for row in papers)
    except ValueError:
        return "Chua tinh duoc ETA (con bai thieu n_versions, crawler se tra API)."
    # Mỗi version tốn max(delay, thời gian truyền) nên chỉ tính trước được mức TỐI THIỂU; thời
    # gian thật phụ thuộc mạng và số lần thử lại.
    min_hours = versions * delay / 3600
    return (
        f"{len(papers)} bai / {versions} version => toi thieu ~{min_hours:.1f} gio cho arXiv "
        f"({delay:.0f}s/request; goi tai lau hon {delay:.0f}s hoac phai thu lai se mat lau hon; "
        f"version da xong se duoc bo qua)"
    )
