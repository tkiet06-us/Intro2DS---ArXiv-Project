"""Hằng số, cấu hình và kiểu dữ liệu của bước lấy references từ Semantic Scholar.
"""

import logging
import re
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


DEFAULT_CONFIG_PATH = Path("configs/config.yaml")
S2_BASE_URL = "https://api.semanticscholar.org/graph/v1"
# Các field của bài ĐƯỢC TRÍCH DẪN (endpoint /references). paperId luôn được trả sẵn.
S2_FIELDS = "title,authors,year,publicationDate,venue,externalIds"
S2_PAGE_SIZE = 1000  # S2 cho tối đa 1000 phần tử mỗi trang
# Batch endpoint: tối đa 500 ID/request; field dùng dot-notation "references.X".
BATCH_SIZE = 500
S2_BATCH_FIELDS = "references.paperId,references.title,references.authors,references.year,references.publicationDate,references.venue,references.externalIds"
# Lỗi tạm thời: chờ rồi thử lại. Các lỗi khác (400, 401, 403...) thử lại cũng vô ích.
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_BACKOFF_SECONDS = 60
# Khớp hậu tố version, ví dụ "2310.12345v2" -> "2310.12345". ID cũ như "hep-th/9901001"
# không kết thúc bằng vN nên không bị ảnh hưởng.
VERSION_SUFFIX = re.compile(r"v\d+$")
# Bài S2 báo không có (not_found) được ghi vào file này ở thư mục gốc, để lần Resume sau
# không gọi lại S2 cho bài đó (trước đây not_found không ghi gì nên bị cào lại mỗi lần).
NOT_FOUND_LOG = "s2_not_found.jsonl"


class S2Error(RuntimeError):
    """Gọi S2 thất bại sau khi đã thử lại hết số lần cho phép."""


class S2Settings(BaseModel):
    """Tham số của S2Client; giá trị mặc định khớp configs/config.yaml."""

    base_url: str = S2_BASE_URL
    api_key: str | None = None  # None: lấy từ biến môi trường S2_API_KEY
    delay_seconds: float = Field(default=1.0, ge=0)
    timeout: float = Field(default=30, gt=0)
    max_retries: int = Field(default=5, ge=1)

    @classmethod
    def from_config(cls, config_path: Path | str = DEFAULT_CONFIG_PATH) -> Self:
        """Đọc mục ``s2_api`` của file cấu hình; thiếu khóa nào thì dùng mặc định.

        Args:
            config_path: Đường dẫn configs/config.yaml.

        Returns:
            Cấu hình đã kiểm tra kiểu.
        """
        try:
            with Path(config_path).open(encoding="utf-8") as handle:
                section = (yaml.safe_load(handle) or {}).get("s2_api") or {}
        except FileNotFoundError:
            logger.warning("Khong thay %s, dung cau hinh S2 mac dinh", config_path)
            return cls()
        return cls(**{key: section[key] for key in cls.model_fields if key in section})


class S2Reference(BaseModel):
    """Một tài liệu được trích dẫn, lưu đầy đủ kể cả khi không có arXiv ID."""

    s2_id: str | None = None
    arxiv_id: str | None = None
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    publication_date: str | None = None
    year: int | None = None
    venue: str | None = None


class CrawlResult(BaseModel):
    """Kết quả xử lý một bài, để Profiler và main.py thống kê tỉ lệ thành công.

    status:
        done: gọi S2 và đã ghi file.
        skipped: references.json đã có từ lần chạy trước (Resume); không đọc lại số đếm.
        skipped_not_found: lần chạy trước S2 đã báo không có bài này (đã ghi NOT_FOUND_LOG); không gọi lại.
        not_found: S2 không có bài này (khác với bài có mặt nhưng không trích dẫn gì).
        failed: lỗi sau khi đã thử lại (chỉ do run_s2_stage tạo ra, kèm log lỗi).
    """

    arxiv_id: str
    status: Literal["done", "skipped", "skipped_not_found", "not_found", "failed"]
    n_refs: int = 0
    n_refs_co_arxiv_id: int = 0
