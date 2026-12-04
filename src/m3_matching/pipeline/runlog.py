"""Log của một lần chạy M3: cấu hình handler, đánh dấu bước và log tiến độ vòng lặp dài."""
from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger("m3.run")

#: Thời gian (giây) của từng bước đã chạy, ghi vào metrics.json.
STEP_SECONDS: dict[str, float] = {}
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-9s | %(message)s"


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> None:
    """Log ra màn hình và (nếu có) ra file; gọi lại thì thay handler cũ, không nhân đôi dòng log."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(level)
    fmt = logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    root.addHandler(stream)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        root.addHandler(fh)
    for noisy in ("lightgbm", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@contextmanager
def step(name: str) -> Iterator[None]:
    """Đánh dấu một bước: log lúc bắt đầu, lúc xong kèm thời gian; lưu vào ``STEP_SECONDS``."""
    log.info("=" * 72)
    log.info("BƯỚC: %s", name)
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    STEP_SECONDS[name] = round(dt, 2)
    log.info("XONG: %s (%.1f s)", name, dt)


def _fmt_s(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


class Progress:
    """Log tiến độ của vòng lặp dài sau mỗi ``every_s`` giây (và ở phần tử cuối), kèm ước tính còn lại."""

    def __init__(self, total: int, label: str, every_s: float = 30.0) -> None:
        self.total, self.label, self.every_s = max(1, total), label, every_s
        self.done, self.t0 = 0, time.perf_counter()
        self._last = self.t0

    def tick(self, n: int = 1, extra: str = "") -> None:
        self.done += n
        now = time.perf_counter()
        if now - self._last < self.every_s and self.done < self.total:
            return
        self._last = now
        elapsed = now - self.t0
        eta = elapsed / self.done * (self.total - self.done) if self.done else float("nan")
        log.info("  %s: %d/%d (%.0f%%) | đã chạy %s | còn ~%s%s", self.label, self.done, self.total,
                 100 * self.done / self.total, _fmt_s(elapsed), _fmt_s(eta), f" | {extra}" if extra else "")
