"""Cấu hình, đường dẫn, mô hình kết quả và hằng số trạng thái của stage M2."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

STATUS_OK = "ok"
STATUS_EMPTY = "empty_record"
STATUS_FAILED = "failed"
STATUS_SKIPPED_LARGE = "skipped_large"
STATUS_TIMEOUT = "timeout"
TERMINAL_STATUSES = frozenset({STATUS_OK, STATUS_EMPTY, STATUS_SKIPPED_LARGE, STATUS_TIMEOUT})

HIERARCHY_NAME = "hierarchy.json"
BIB_NAME = "refs.bib"
DEFAULT_CONFIG_PATH = Path("configs/config.yaml")

NODE_KINDS = ("document", "heading", "itemize", "item", "sentence", "formula", "figure")

EXIT_OK = 0
EXIT_BAD_INPUT = 1
EXIT_INTERRUPTED = 130

CHECKPOINT_STAGE = "m2"


class M2Settings(BaseModel):
    """Tham số stage M2; giá trị mặc định khớp ``configs/config.yaml`` mục ``m2``."""

    max_tex_bytes: int = Field(default=5_000_000, ge=0)
    max_tex_bytes_skip: int = Field(default=20_000_000, ge=0)
    max_include_depth: int = Field(default=10, ge=1)
    paper_timeout_s: float = Field(default=120.0, gt=0)
    max_nodes: int = Field(default=200_000, ge=1)
    failures_max: int = Field(default=100, ge=1)
    use_worker: bool = True
    n_workers: int = Field(default=4, ge=1)
    profiler_interval_s: float = Field(default=0.5, gt=0)
    profiler_disk_every: int = Field(default=10, ge=1)

    @classmethod
    def from_config(cls, config_path: Path | str = DEFAULT_CONFIG_PATH) -> Self:
        """Đọc mục ``m2`` của file cấu hình; thiếu khóa nào thì dùng mặc định."""
        try:
            with Path(config_path).open(encoding="utf-8") as handle:
                section = (yaml.safe_load(handle) or {}).get("m2") or {}
        except FileNotFoundError:
            logger.warning("Khong thay %s, dung cau hinh M2 mac dinh", config_path)
            return cls()
        known = {key: section[key] for key in cls.model_fields if key in section}
        return cls(**known)


@dataclass
class PaperResult:
    """Kết quả xử lý một bài ở M2, đủ để dựng checkpoint và gộp vào summary."""

    arxiv_id: str
    status: str
    n_versions: int = 0
    n_versions_done: int = 0
    nodes_by_kind: dict[str, int] = field(default_factory=dict)
    max_depth: int = 0
    n_bib_before: int = 0
    n_bib_after: int = 0
    n_duplicate_nodes_merged: int = 0
    seconds: float = 0.0
    stage: str | None = None
    reason: str | None = None
    degraded: bool = False
    truncated: bool = False
    partial: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Chuyển kết quả sang dict phẳng (JSON-hóa được) cho checkpoint/summary."""
        return asdict(self)


@dataclass
class M2Paths:
    """Đường dẫn của một lần chạy M2, suy ra từ ``--name`` để nhiều người không đè dữ liệu nhau."""

    name: str
    papers_in: Path
    papers_out: Path
    reports: Path
    checkpoint: Path
    summary: Path

    @classmethod
    def build(
        cls, name: str, data_root: Path, processed_root: Path, reports: Path
    ) -> M2Paths:
        """Dựng bộ đường dẫn cho ``--name`` từ các thư mục gốc."""
        return cls(
            name=name,
            papers_in=data_root / f"papers_{name}",
            papers_out=processed_root / f"papers_{name}",
            reports=reports,
            checkpoint=reports / f"checkpoint_m2_{name}.jsonl",
            summary=reports / f"summary_stats_m2_{name}.json",
        )
