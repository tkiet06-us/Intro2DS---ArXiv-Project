"""Hằng số, lỗi riêng và cấu hình (``CrawlerSettings``) của bước crawl M1.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from src.m1_crawling.extract.extractor import (
    STATUS_EMPTY,
    STATUS_OK,
)
from src.m1_crawling.fetch.downloader import PoliteFetcher
from src.m1_crawling.fetch.models import DEFAULT_TIMEOUT, MIN_DELAY_S

logger = logging.getLogger(__name__)


SRC_URL = "https://export.arxiv.org/src/{arxiv_id}v{version}"  # KHÔNG dùng arxiv.org
DEFAULT_DISCOVERY = Path("data/raw/discovery_25k.jsonl")  # đầu ra của P1-00 (đã vá)
DEFAULT_OUT = Path("data/raw/papers")
CONTACT_ENV = "ARXIV_CONTACT"  # biến môi trường thay cho --contact / tham số contact
USER_AGENT = "DS-Project-HCMUS-arXiv-crawler/0.1 (student project; contact: {contact})"
LOG_NAME = "crawl_log.jsonl"
SUMMARY_NAME = "crawl_summary.json"
DISK_CHECK_EVERY = 500  # cứ N version vừa tải thì đo dung lượng output một lần (rglob tốn kém)
METADATA_ERRORS_NAME = "metadata_errors.json"  # bài không dựng được metadata.json

# [Review #1] Lý do "nghi lỗi tạm thời" (arXiv trả trang HTML lỗi, tải thiếu/hỏng): KHÔNG chốt
# empty ngay mà ghi STATUS_ERROR để resume thử lại, tối đa MAX_SOFT_RETRIES lần rồi mới chốt.
RETRYABLE_REASONS = frozenset({"html_response", "corrupt_archive"})
MAX_SOFT_RETRIES = 3  # tổng số lần được gặp lý do trên; lần thứ 3 vẫn gặp thì chốt empty

SPOOL_DIRNAME = ".spool"  # nơi chứa gói đã tải chờ trích xuất khi không chỉ định spool_dir
DEFAULT_EXTRACT_WORKERS = 1
DEFAULT_MAX_SPOOL_GB = 2.0

# STATUS_OK / STATUS_EMPTY / STATUS_ERROR import từ extractor.py (error: lỗi tạm thời như mạng,
# html_response/corrupt_archive chưa hết lượt thử...).
STATUS_BLOCKED = "blocked"  # arXiv trả 403: dừng toàn bộ
# [Review #1] Chỉ ok/empty mới là "xong". html_response/corrupt_archive KHÔNG còn đi vào empty
# ngay (xem RETRYABLE_REASONS), nên resume sẽ thử lại chúng thay vì bỏ qua vĩnh viễn.
TERMINAL_STATUSES = frozenset({STATUS_OK, STATUS_EMPTY})  # xong, resume bỏ qua


class CrawlAbortedError(RuntimeError):
    """Quá nhiều lỗi liên tiếp: dừng để không dồn dập request vào server đang có vấn đề."""


class DiskLimitError(CrawlAbortedError):
    """Dung lượng thư mục output vượt ``--max_disk_gb``: dừng sớm, chưa mất checkpoint."""


@dataclass
class CrawlerSettings:
    """Các khóa tùy chỉnh của mục ``crawler`` trong ``configs/config.yaml``.

    Attributes:
        timeout_connect: Timeout kết nối (giây).
        timeout_read: Timeout đọc (giây). Kết nối treo quá mức này thì cắt và tải tiếp bằng Range.
        extract_workers: Số luồng trích xuất chạy nền (tải vẫn tuần tự, một kết nối).
        max_spool_gb: Luồng tải chờ khi gói đã tải mà chưa trích xuất vượt mức này.
    """

    timeout_connect: float = DEFAULT_TIMEOUT[0]
    timeout_read: float = DEFAULT_TIMEOUT[1]
    extract_workers: int = DEFAULT_EXTRACT_WORKERS
    max_spool_gb: float = DEFAULT_MAX_SPOOL_GB

    @classmethod
    def from_config(cls, config_path: Path | str | None) -> "CrawlerSettings":
        """Đọc mục ``crawler`` của file cấu hình; thiếu file/khóa/PyYAML thì dùng mặc định."""
        settings = cls()
        if config_path is None:
            return settings
        try:
            import yaml  # noqa: PLC0415  (crawler vẫn chạy được khi thiếu PyYAML)

            with Path(config_path).open(encoding="utf-8") as handle:
                section = (yaml.safe_load(handle) or {}).get("crawler") or {}
        except (ImportError, OSError, ValueError):
            logger.warning("Khong doc duoc %s, dung cau hinh crawler mac dinh", config_path)
            return settings
        for key, cast in (
            ("timeout_connect", float),
            ("timeout_read", float),
            ("extract_workers", int),
            ("max_spool_gb", float),
        ):
            if section.get(key) is not None:
                setattr(settings, key, cast(section[key]))
        return settings

    def make_fetcher(self, contact: str, delay: float = MIN_DELAY_S) -> PoliteFetcher:
        """Tạo bộ tải theo cấu hình (``delay`` < 3 giây vẫn bị từ chối)."""
        return PoliteFetcher(
            USER_AGENT.format(contact=contact),
            delay,
            timeout=(self.timeout_connect, self.timeout_read),
        )
