"""Hằng số, lỗi tải và kết quả (``FetchResult``) của bộ tải lịch sự (``PoliteFetcher``).
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


MIN_DELAY_S = 3.0  # quy định arXiv: tối thiểu 3 giây giữa hai request
RETRY_BACKOFF_S = (4.0, 5.0)  # chờ trước mỗi lần thử lại (lỗi mạng, HTTP 5xx, 429)
# (timeout kết nối, timeout đọc). Đọc treo quá 30 giây thì cắt và tải tiếp bằng Range, thay vì
# ngồi chờ 120 giây như trước (số đo cho thấy phần lớn thời gian thử lại là thời gian treo).
DEFAULT_TIMEOUT = (15.0, 30.0)
CHUNK_BYTES = 1 << 16  # 64 KB mỗi khối ghi xuống đĩa
MAX_ATTEMPT_LOG = 20  # số lần thử tối đa được ghi chi tiết cho một URL
PDF_CONTENT_TYPE = "application/pdf"

# Redirect: chỉ đi theo khi vẫn ở export.arxiv.org (arxiv.org sẽ bị khóa IP).
ALLOWED_HOST = "export.arxiv.org"
MAX_REDIRECTS = 3
REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})


class CrawlBlockedError(RuntimeError):
    """arXiv trả HTTP 403: có nguy cơ bị khóa IP, phải dừng toàn bộ chương trình."""


class FetchError(RuntimeError):
    """Tải thất bại sau khi đã thử lại (lỗi tạm thời, version sẽ được thử lại sau).

    Attributes:
        attempts: Số request đã gửi.
        attempt_log: Chi tiết từng lần thử (xem ``FetchResult.attempt_log``).
        wait_seconds: Tổng thời gian ngủ (delay + backoff).
        transfer_seconds: Tổng thời gian có kết nối mở.
    """

    attempts: int = 0
    wait_seconds: float = 0.0
    transfer_seconds: float = 0.0

    def __init__(self, *args: object) -> None:
        super().__init__(*args)
        self.attempt_log: list[dict] = []


class TooLargeError(FetchError):
    """Nguồn vượt ``MAX_DOWNLOAD_BYTES``: thử lại cũng vô ích -> record rỗng ``too_large``.

    Attributes:
        downloaded: Số byte đã nhận được trước khi dừng.
    """

    def __init__(self, message: str, downloaded: int = 0) -> None:
        super().__init__(message)
        self.downloaded = downloaded


class ForbiddenRedirectError(FetchError):
    """Server chuyển hướng sang host khác ``export.arxiv.org``: không đi theo."""


@dataclass
class FetchResult:
    """Kết quả một lần tải (đã gồm các lần thử lại).

    Attributes:
        status_code: Mã HTTP cuối cùng.
        body: Nội dung khi gọi ``get`` (rỗng khi 404/410 và khi gọi ``download``).
        content_type: Header Content-Type nếu có.
        attempts: Số request đã gửi cho URL này.
        seconds: Tổng thời gian tính cả thời gian chờ delay và thử lại.
        path: File đã tải xong (chỉ có khi gọi ``download`` và có body).
        size: Số byte của body đã nhận.
        content_length: Kích thước server công bố (Content-Length/Content-Range), nếu biết.
        body_skipped: True khi cố ý KHÔNG tải body (version chỉ có PDF).
        wait_seconds: Tổng thời gian ngủ (delay + backoff).
        transfer_seconds: Tổng thời gian có kết nối mở.
        attempt_log: Tối đa ``MAX_ATTEMPT_LOG`` phần tử ``{error, bytes, seconds}``, mỗi lần thử
            một phần tử (``error`` là None nếu lần đó thành công).
    """

    status_code: int
    body: bytes
    content_type: str | None
    attempts: int
    seconds: float
    path: Path | None = None
    size: int = 0
    content_length: int | None = None
    body_skipped: bool = False
    wait_seconds: float = 0.0
    transfer_seconds: float = 0.0
    attempt_log: list[dict] = field(default_factory=list)

    def to_meta(self) -> dict:
        """Phần mô tả (không gồm body) để ghi ra ``.meta.json`` cạnh file đã tải."""
        return {
            "http_status": self.status_code,
            "content_type": self.content_type,
            "attempts": self.attempts,
            "seconds": round(self.seconds, 2),
            "content_length": self.content_length,
            "size": self.size,
            "wait_seconds": round(self.wait_seconds, 2),
            "transfer_seconds": round(self.transfer_seconds, 2),
            "attempt_log": self.attempt_log,
        }


def part_path(dest: Path) -> Path:
    """File tải dở tương ứng với ``dest`` (``x.src`` -> ``x.part``)."""
    return dest.with_suffix(".part")


def meta_path(dest: Path) -> Path:
    """File mô tả tương ứng với ``dest`` (``x.src`` -> ``x.meta.json``)."""
    return dest.with_suffix(".meta.json")
