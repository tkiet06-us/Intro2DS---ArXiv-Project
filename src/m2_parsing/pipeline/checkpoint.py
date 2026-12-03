"""Đọc/ghi checkpoint ``.jsonl`` và logic resume của stage M2."""

from __future__ import annotations

import logging
from dataclasses import fields
from pathlib import Path

from src.common.utils_io import append_jsonl, iter_jsonl
from src.m2_parsing.pipeline.settings import (
    CHECKPOINT_STAGE,
    STATUS_FAILED,
    TERMINAL_STATUSES,
    PaperResult,
)

logger = logging.getLogger(__name__)


def load_checkpoint(path: Path, id_start: str, id_end: str) -> dict[str, dict]:
    """Đọc checkpoint và trả về bản ghi mới nhất của từng ``arxiv_id`` thuộc đúng dải."""
    state: dict[str, dict] = {}
    for record in iter_jsonl(path):
        if (
            record.get("stage") == CHECKPOINT_STAGE
            and record.get("id_start") == id_start
            and record.get("id_end") == id_end
            and "arxiv_id" in record
        ):
            state[record["arxiv_id"]] = record
    return state


def resume_skip(record: dict, retry_failed: bool = False) -> bool:
    """True nếu checkpoint cho thấy bài đã xử lý xong (không thử lại khi resume)."""
    status = record.get("status")
    if retry_failed and status == STATUS_FAILED:
        return False
    return status in TERMINAL_STATUSES or status == STATUS_FAILED


def paper_result_from_dict(
    data: dict, arxiv_id: str, fallback_status: str = STATUS_FAILED
) -> PaperResult:
    """Dựng ``PaperResult`` từ dict (bỏ qua khóa lạ/thiếu, giữ giá trị mặc định của dataclass)."""
    known = {item.name: data[item.name] for item in fields(PaperResult) if item.name in data}
    known.setdefault("arxiv_id", arxiv_id)
    known.setdefault("status", fallback_status)
    return PaperResult(**known)


def result_from_record(record: dict, arxiv_id: str) -> PaperResult:
    """Dựng lại ``PaperResult`` từ bản ghi checkpoint."""
    return paper_result_from_dict(
        record.get("result") or {}, arxiv_id, record.get("status", STATUS_FAILED)
    )


def checkpoint_record(id_start: str, id_end: str, result: PaperResult) -> dict:
    """Bản ghi checkpoint của một bài (đủ để dựng lại summary khi resume)."""
    return {
        "stage": CHECKPOINT_STAGE,
        "id_start": id_start,
        "id_end": id_end,
        "arxiv_id": result.arxiv_id,
        "status": result.status,
        "result": result.to_dict(),
    }


def flush_checkpoint(path: Path, records: list[dict]) -> None:
    """Ghi nối các bản ghi checkpoint; lỗi I/O được log và thử lại một lần."""
    for record in records:
        try:
            append_jsonl(path, record)
        except OSError:
            logger.exception("Ghi checkpoint that bai, thu lai mot lan: %s", path)
            try:
                append_jsonl(path, record)
            except OSError:
                logger.error("Van khong ghi duoc checkpoint %s; ket qua van giu trong RAM", path)
                continue
