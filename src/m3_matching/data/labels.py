"""Nhãn ghép entry–reference: hằng số trạng thái, bản ghi nhãn và đọc file ``<id>.json``."""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MATCHED, NO_MATCH, UNRESOLVED = "matched", "no_match_confirmed", "unresolved"
MANUAL, AUTO = "manual", "auto"
SPLIT_FILE = "split.json"


class LabelError(ValueError):
    """Nhãn hoặc split vi phạm quy tắc check_labels."""


@dataclass(frozen=True)
class LabelRecord:
    citation_key: str
    groundtruth: str | None
    status: str
    rule: str | None = None
    annotator: str | None = None


def iter_label_docs(labels_dir: str | Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Duyệt ``(đường dẫn, nội dung)`` của mọi file nhãn ``*.json`` theo tên, bỏ qua ``split.json``."""
    for path in sorted(Path(labels_dir).glob("*.json")):
        if path.name == SPLIT_FILE:
            continue
        yield path, json.loads(path.read_text(encoding="utf-8"))


def _record_status(record: dict[str, Any], source: str | None) -> str:
    """Trạng thái ghi trong file; file cũ thiếu trường này thì suy ra từ đáp án và nguồn nhãn."""
    if record.get("label_status"):
        return record["label_status"]
    if record.get("groundtruth_arxiv_id") is not None:
        return MATCHED
    return NO_MATCH if source == MANUAL else UNRESOLVED


def load_label_files(labels_dir: str | Path) -> dict[str, dict[str, Any]]:
    """``{arxiv_id: {"label_source", "records"}}`` từ mọi file nhãn; bài xác định bằng trường ``arxiv_id``."""
    files: dict[str, dict[str, Any]] = {}
    for path, doc in iter_label_docs(labels_dir):
        aid = doc["arxiv_id"]
        source = doc.get("label_source")
        records = [
            LabelRecord(r["citation_key"], r.get("groundtruth_arxiv_id"), _record_status(r, source),
                        r.get("rule"), r.get("annotator"))
            for r in doc.get("labels", [])
        ]
        if aid in files:
            raise LabelError(f"bài {aid} có nhiều hơn một file nhãn ({path.name})")
        files[aid] = {"label_source": source, "records": records}
    return files


def load_labels(labels_dir: str | Path) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]]]:
    """``(split, label_files)``: ``split.json`` (bắt buộc) và mọi file nhãn trong ``labels_dir``."""
    labels_dir = Path(labels_dir)
    split_path = labels_dir / SPLIT_FILE
    if not split_path.exists():
        raise FileNotFoundError(f"thiếu {split_path} (nguồn sự thật duy nhất cho việc chia tập)")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    return split, load_label_files(labels_dir)
