"""Bảng ``predictions`` (9 cột): dựng, kiểm tra schema và ràng buộc, ghi/đọc Parquet."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.m3_matching.evaluation.metrics import PARTITIONS, K, is_valid_arxiv_id

PREDICTIONS_SCHEMA = pa.schema(
    [
        pa.field("arxiv_id", pa.string(), nullable=False),
        pa.field("partition", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        pa.field("citation_key", pa.string(), nullable=False),
        pa.field("groundtruth_arxiv_id", pa.string(), nullable=True),
    ]
    + [pa.field(f"cand_{k}", pa.string(), nullable=True) for k in range(1, K + 1)]
)


@dataclass(frozen=True)
class PredictionRow:
    """Một dòng của bảng predictions (một BibTeX entry)."""

    arxiv_id: str
    partition: str
    citation_key: str
    groundtruth_arxiv_id: str | None
    candidates: tuple[str | None, ...]  # tối đa K phần tử; thiếu thì đệm None


def predictions_table(rows: Sequence[PredictionRow]) -> pa.Table:
    """Dựng bảng Arrow đúng schema 9 cột (partition là dictionary int8)."""
    for r in rows:
        if r.partition not in PARTITIONS:
            raise ValueError(f"partition '{r.partition}' không hợp lệ ({PARTITIONS})")
        if len(r.candidates) > K:
            raise ValueError(f"{r.arxiv_id}/{r.citation_key}: {len(r.candidates)} ứng viên > {K}")

    def col(values: Sequence[str | None]) -> pa.Array:
        return pa.array([None if v is None else str(v) for v in values], type=pa.string())

    part_idx = pa.array([PARTITIONS.index(r.partition) for r in rows], type=pa.int8())
    arrays: list[pa.Array] = [
        col([r.arxiv_id for r in rows]),
        pa.DictionaryArray.from_arrays(part_idx, pa.array(PARTITIONS, type=pa.string())),
        col([r.citation_key for r in rows]),
        col([r.groundtruth_arxiv_id for r in rows]),
    ]
    for k in range(K):
        arrays.append(col([r.candidates[k] if k < len(r.candidates) else None for r in rows]))
    return pa.Table.from_arrays(arrays, schema=PREDICTIONS_SCHEMA)


def validate_predictions(
    table: pa.Table,
    pools: Mapping[str, Sequence[str]],
    split: Mapping[str, str] | None = None,
) -> list[str]:
    """Kiểm tra ràng buộc nội dung của bảng predictions; trả về danh sách lỗi (rỗng = đạt)."""
    errors: list[str] = []
    if table.schema.names != PREDICTIONS_SCHEMA.names:
        return [f"tên cột {table.schema.names} khác {PREDICTIONS_SCHEMA.names}"]
    for f_actual, f_expected in zip(table.schema, PREDICTIONS_SCHEMA):
        if f_actual.type != f_expected.type:
            errors.append(f"cột {f_actual.name}: kiểu {f_actual.type}, cần {f_expected.type}")
        if f_actual.nullable != f_expected.nullable:
            errors.append(f"cột {f_actual.name}: nullable={f_actual.nullable}, "
                          f"cần {f_expected.nullable}")

    data = table.to_pydict()
    for name in ("arxiv_id", "partition", "citation_key"):
        if any(v is None for v in data[name]):
            errors.append(f"cột {name} có giá trị null")

    seen: set[tuple[str, str]] = set()
    paper_part: dict[str, set[str]] = {}
    pool_sets = {k: set(v) for k, v in pools.items()}
    for i in range(table.num_rows):
        aid, key = data["arxiv_id"][i], data["citation_key"][i]
        where = f"({aid}, {key})"
        if (aid, key) in seen:
            errors.append(f"{where}: trùng khóa")
        seen.add((aid, key))
        paper_part.setdefault(aid, set()).add(data["partition"][i])

        pool = pool_sets.get(aid)
        if pool is None:
            errors.append(f"{where}: không có pool reference của bài")
            continue
        gt = data["groundtruth_arxiv_id"][i]
        if gt is not None and (not is_valid_arxiv_id(gt) or gt not in pool):
            errors.append(f"{where}: groundtruth '{gt}' không hợp lệ hoặc ngoài pool")

        cands = [data[f"cand_{k}"][i] for k in range(1, K + 1)]
        filled = [c for c in cands if c is not None]
        for c in filled:
            if not is_valid_arxiv_id(c) or c not in pool:
                errors.append(f"{where}: ứng viên '{c}' không hợp lệ hoặc ngoài pool")
        if len(set(filled)) != len(filled):
            errors.append(f"{where}: ứng viên trùng nhau")
        if any(c is None for c in cands[: len(filled)]) or cands[: len(filled)] != filled:
            errors.append(f"{where}: có khoảng trống giữa các cand_k")
        if len(filled) != min(K, len(pool)):
            errors.append(f"{where}: {len(filled)} ứng viên, cần {min(K, len(pool))} "
                          f"(pool {len(pool)})")

    for aid, parts in paper_part.items():
        if len(parts) > 1:
            errors.append(f"bài {aid}: nhiều partition {sorted(parts)}")
        elif split is not None and aid in split and split[aid] not in parts:
            errors.append(f"bài {aid}: partition {sorted(parts)} khác split.json '{split[aid]}'")
    return errors


def write_predictions(
    path: str | Path,
    rows: Sequence[PredictionRow],
    pools: Mapping[str, Sequence[str]],
    split: Mapping[str, str] | None = None,
) -> pa.Table:
    """Kiểm tra rồi ghi ``predictions.parquet``; đọc lại để xác nhận schema và nullability."""
    table = predictions_table(rows)
    errors = validate_predictions(table, pools, split)
    if errors:
        shown = "\n  - ".join(errors[:20])
        raise ValueError(f"predictions vi phạm {len(errors)} ràng buộc:\n  - {shown}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    back = pq.read_table(path)
    errors = validate_predictions(back, pools, split)
    if errors:
        raise ValueError("file đọc lại không khớp schema: " + "; ".join(errors[:5]))
    return table


def read_predictions(path: str | Path) -> pa.Table:
    return pq.read_table(path)
