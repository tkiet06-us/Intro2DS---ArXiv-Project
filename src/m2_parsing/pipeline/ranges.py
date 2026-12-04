"""Kiểm tra dải arXiv ID, liệt kê bài trong dải và thư mục version."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from src.common.ids import from_folder_name, validate_arxiv_id

logger = logging.getLogger(__name__)

_VERSION_DIR = re.compile(r"^v([1-9]\d*)$")


def list_version_dirs(paper_dir: Path) -> list[tuple[int, Path]]:
    """Liệt kê các thư mục version ``v1``, ``v2``... của một bài, sắp theo số version."""
    if not paper_dir.is_dir():
        return []
    versions = [
        (int(match.group(1)), child)
        for child in paper_dir.iterdir()
        if child.is_dir() and (match := _VERSION_DIR.match(child.name))
    ]
    versions.sort(key=lambda item: item[0])
    return versions


def id_range_key(arxiv_id: str) -> tuple[str, int]:
    """Khóa so sánh ID theo thứ tự ``(tháng/archive, số thứ tự)``."""
    validate_arxiv_id(arxiv_id)
    if "/" in arxiv_id:
        prefix, _, number = arxiv_id.partition("/")
        return prefix, int(number)
    prefix, _, number = arxiv_id.partition(".")
    return prefix, int(number)


def validate_id_range(id_start: str, id_end: str) -> None:
    """Kiểm tra hai đầu dải ID có cùng dạng chuẩn và đúng thứ tự."""
    validate_arxiv_id(id_start)
    validate_arxiv_id(id_end)
    is_old_start = "/" in id_start
    is_old_end = "/" in id_end
    if is_old_start != is_old_end:
        raise ValueError(
            f"--id_start ({id_start}) va --id_end ({id_end}) khong cung dang ID (cu / moi)"
        )
    if is_old_start:
        arch_start = id_start.partition("/")[0]
        arch_end = id_end.partition("/")[0]
        if arch_start != arch_end:
            raise ValueError(
                f"--id_start ({id_start}) va --id_end ({id_end}) khac archive ({arch_start} != {arch_end})"
            )
    if id_range_key(id_start) > id_range_key(id_end):
        raise ValueError(f"--id_start ({id_start}) phai <= --id_end ({id_end})")


def list_papers_in_range(
    papers_root: Path, id_start: str, id_end: str, limit: int | None = None
) -> list[tuple[str, Path]]:
    """Liệt kê bài M1 đã tải nằm trong ``[id_start, id_end]``."""
    if not papers_root.is_dir():
        return []
    validate_id_range(id_start, id_end)
    low, high = id_range_key(id_start), id_range_key(id_end)
    is_old_range = "/" in id_start
    range_archive = id_start.partition("/")[0] if is_old_range else None
    found: list[tuple[str, Path]] = []
    for child in papers_root.iterdir():
        if not child.is_dir():
            continue
        try:
            arxiv_id = from_folder_name(child.name)
            if ("/" in arxiv_id) != is_old_range:
                continue
            if is_old_range and arxiv_id.partition("/")[0] != range_archive:
                continue
            key = id_range_key(arxiv_id)
        except ValueError:
            logger.warning("Bo qua muc khong dung dang ID trong %s: %s", papers_root, child.name)
            continue
        if low <= key <= high:
            found.append((arxiv_id, child))
    found.sort(key=lambda item: id_range_key(item[0]))
    return found[:limit] if limit else found
