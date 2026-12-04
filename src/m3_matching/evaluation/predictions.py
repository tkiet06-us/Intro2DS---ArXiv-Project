"""Bảng ``predictions`` theo ``src.schemas`` (model ``Prediction``, schema ``PARQUET_SCHEMAS``).

Dựng dòng từ top-k ứng viên, kiểm tra ràng buộc cần ngữ cảnh pool của bài, ghi/đọc Parquet.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError

from src.m3_matching.evaluation.metrics import PARTITIONS, K
from src.schemas import PARQUET_SCHEMAS, Prediction

#: Schema Parquet của bảng, dùng chung với 5 bảng còn lại của dataset.
PREDICTIONS_SCHEMA: pa.Schema = PARQUET_SCHEMAS["predictions"]
#: Tên cột ứng viên theo hạng: ``cand_1`` (tốt nhất) .. ``cand_K``.
CAND_COLUMNS: tuple[str, ...] = tuple(f"cand_{k}" for k in range(1, K + 1))


def make_prediction(
    arxiv_id: str,
    partition: str,
    citation_key: str,
    groundtruth_arxiv_id: str | None,
    candidates: Sequence[str | None],
) -> Prediction:
    """Dựng một dòng ``Prediction`` từ top-k ứng viên (tối đa K, thiếu thì đệm None).

    Ném ``ValueError`` nếu dòng vi phạm ``Prediction`` (ID sai dạng, top-k có lỗ hổng hoặc trùng).
    """
    cands = [None if c is None else str(c) for c in candidates]
    if len(cands) > K:
        raise ValueError(f"{arxiv_id}/{citation_key}: {len(cands)} ứng viên > {K}")
    cands += [None] * (K - len(cands))
    return Prediction(arxiv_id=arxiv_id, partition=partition, citation_key=citation_key,
                      groundtruth_arxiv_id=groundtruth_arxiv_id, **dict(zip(CAND_COLUMNS, cands)))


def prediction_candidates(row: Prediction) -> list[str | None]:
    """Danh sách ``cand_1..cand_K`` của một dòng, theo thứ tự hạng."""
    return [getattr(row, c) for c in CAND_COLUMNS]


def predictions_table(rows: Sequence[Prediction]) -> pa.Table:
    """Dựng bảng Arrow đúng ``PREDICTIONS_SCHEMA`` (``partition`` là dictionary int8)."""
    def col(values: Sequence[str | None]) -> pa.Array:
        return pa.array(list(values), type=pa.string())

    part_idx = pa.array([PARTITIONS.index(r.partition) for r in rows], type=pa.int8())
    arrays: list[pa.Array] = [
        col([r.arxiv_id for r in rows]),
        pa.DictionaryArray.from_arrays(part_idx, pa.array(PARTITIONS, type=pa.string())),
        col([r.citation_key for r in rows]),
        col([r.groundtruth_arxiv_id for r in rows]),
    ] + [col([getattr(r, c) for r in rows]) for c in CAND_COLUMNS]
    return pa.Table.from_arrays(arrays, schema=PREDICTIONS_SCHEMA)


def _schema_errors(table: pa.Table) -> list[str]:
    errors: list[str] = []
    for f_actual, f_expected in zip(table.schema, PREDICTIONS_SCHEMA):
        if f_actual.type != f_expected.type:
            errors.append(f"cột {f_actual.name}: kiểu {f_actual.type}, cần {f_expected.type}")
        if f_actual.nullable != f_expected.nullable:
            errors.append(f"cột {f_actual.name}: nullable={f_actual.nullable}, cần {f_expected.nullable}")
    return errors


def _row_errors(record: Mapping[str, object], where: str) -> list[str]:
    """Quy tắc của từng dòng, dùng lại đúng ``Prediction`` (định dạng ID, top-k liền mạch, không trùng)."""
    try:
        Prediction.model_validate(dict(record))
    except ValidationError as exc:
        return [f"{where}: {e['msg']}" for e in exc.errors()]
    return []


def validate_predictions(
    table: pa.Table,
    pools: Mapping[str, Sequence[str]],
    split: Mapping[str, str] | None = None,
    expected_keys: Mapping[str, Iterable[str]] | None = None,
) -> list[str]:
    """Kiểm tra bảng predictions; trả danh sách lỗi (rỗng = đạt).

    Ngoài quy tắc từng dòng của ``Prediction``: đáp án và ứng viên nằm trong pool của bài, số ứng
    viên = min(K, kích thước pool), khóa (arxiv_id, citation_key) không trùng, mỗi bài một tập,
    và (nếu có ``expected_keys``) mỗi entry của bài có đúng một dòng.
    """
    if table.schema.names != PREDICTIONS_SCHEMA.names:
        return [f"tên cột {table.schema.names} khác {PREDICTIONS_SCHEMA.names}"]
    errors = _schema_errors(table)

    data = table.to_pydict()
    for name in ("arxiv_id", "partition", "citation_key"):
        if any(v is None for v in data[name]):
            errors.append(f"cột {name} có giá trị null")

    seen: set[tuple[str, str]] = set()
    paper_part: dict[str, set[str]] = {}
    pool_sets = {k: set(v) for k, v in pools.items()}
    for i in range(table.num_rows):
        record = {name: data[name][i] for name in PREDICTIONS_SCHEMA.names}
        aid, key = record["arxiv_id"], record["citation_key"]
        where = f"({aid}, {key})"
        if (aid, key) in seen:
            errors.append(f"{where}: trùng khóa")
        seen.add((aid, key))
        paper_part.setdefault(aid, set()).add(record["partition"])
        errors += _row_errors(record, where)

        pool = pool_sets.get(aid)
        if pool is None:
            errors.append(f"{where}: không có pool reference của bài")
            continue
        gt = record["groundtruth_arxiv_id"]
        if gt is not None and gt not in pool:
            errors.append(f"{where}: groundtruth '{gt}' ngoài pool")
        filled = [c for c in (record[c] for c in CAND_COLUMNS) if c is not None]
        errors += [f"{where}: ứng viên '{c}' ngoài pool" for c in filled if c not in pool]
        if len(filled) != min(K, len(pool)):
            errors.append(f"{where}: {len(filled)} ứng viên, cần {min(K, len(pool))} (pool {len(pool)})")

    for aid, parts in paper_part.items():
        if len(parts) > 1:
            errors.append(f"bài {aid}: nhiều partition {sorted(map(str, parts))}")
        elif split is not None and aid in split and split[aid] not in parts:
            errors.append(f"bài {aid}: partition {sorted(map(str, parts))} khác split.json '{split[aid]}'")
    for aid, keys in (expected_keys or {}).items():
        missing = sorted(k for k in set(keys) if (aid, k) not in seen)
        if missing:
            errors.append(f"bài {aid}: thiếu dòng cho {len(missing)} entry {missing[:10]}")
    return errors


def write_predictions(
    path: str | Path,
    rows: Sequence[Prediction],
    pools: Mapping[str, Sequence[str]],
    split: Mapping[str, str] | None = None,
    expected_keys: Mapping[str, Iterable[str]] | None = None,
) -> pa.Table:
    """Kiểm tra rồi ghi ``predictions.parquet``; đọc lại để xác nhận schema và nullability."""
    table = predictions_table(rows)
    errors = validate_predictions(table, pools, split, expected_keys)
    if errors:
        shown = "\n  - ".join(errors[:20])
        raise ValueError(f"predictions vi phạm {len(errors)} ràng buộc:\n  - {shown}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    back = pq.read_table(path)
    errors = validate_predictions(back, pools, split, expected_keys)
    if errors:
        raise ValueError("file đọc lại không khớp schema: " + "; ".join(errors[:5]))
    return table


def read_predictions(path: str | Path) -> pa.Table:
    return pq.read_table(path)


def write_predictions_json(
    path: str | Path,
    predictions: pa.Table | Sequence[Prediction],
    *,
    indent: int | None = None,
) -> Path:
    """Ghi bảng predictions ra JSON: một mảng object, mỗi object là một dòng với đủ 9 cột.

    Nhận bảng Arrow (ví dụ kết quả của ``write_predictions``) hoặc danh sách ``Prediction``;
    null ghi là ``null``. ``indent=None`` cho file gọn nhất (bảng thường có hàng trăm nghìn dòng).
    """
    table = predictions if isinstance(predictions, pa.Table) else predictions_table(predictions)
    if table.schema.names != PREDICTIONS_SCHEMA.names:
        raise ValueError(f"tên cột {table.schema.names} khác {PREDICTIONS_SCHEMA.names}")
    records = [{k: (None if v is None else str(v)) for k, v in row.items()} for row in table.to_pylist()]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=indent), encoding="utf-8")
    return path


def read_predictions_json(path: str | Path) -> list[Prediction]:
    """Đọc file JSON do ``write_predictions_json`` ghi; mỗi dòng được kiểm tra bằng ``Prediction``."""
    return [Prediction.model_validate(r) for r in json.loads(Path(path).read_text(encoding="utf-8"))]
