"""Kiểm tra exporter P4-02 trên mock data (không gọi mạng)."""

import pyarrow.parquet as pq
import pytest

from src.common.utils_io import read_json, write_json
from src.m3_matching.export import export_parquet as ep
from src.schemas import PARQUET_SCHEMAS
from tests.make_mock import PARQUET_FILE_NAME, generate


@pytest.fixture
def mock_root(tmp_path):
    root = tmp_path / "mock"
    generate(root)
    return root


def run_export(mock_root, tmp_path, *extra):
    """Xuất bộ 'all' từ mock (dữ liệu M1 và M2 của mock nằm chung một thư mục)."""
    out = tmp_path / "out"
    predictions = mock_root / "parquet" / "predictions" / PARQUET_FILE_NAME
    code = ep.main(
        ["--raw_dir", str(mock_root), "--processed_dir", str(mock_root),
         "--predictions", str(predictions), "--out_dir", str(out), "--members", "all", *extra]
    )  # fmt: skip
    return code, out / "all"


def read_table(directory):
    return pq.read_table(directory).to_pylist()


def test_writes_six_tables_with_spec_schema(mock_root, tmp_path):
    code, root = run_export(mock_root, tmp_path)

    assert code == ep.EXIT_OK
    assert (root / "README.md").read_text(encoding="utf-8").startswith("---\nconfigs:")
    ep.verify_dataset(root)  # schema từng shard khớp PARQUET_SCHEMAS
    assert {path.name for path in (root / "data").iterdir()} == set(PARQUET_SCHEMAS)


def test_exported_rows_match_mock_parquet(mock_root, tmp_path):
    _, root = run_export(mock_root, tmp_path)

    for name in PARQUET_SCHEMAS:
        expected = read_table(mock_root / "parquet" / name)
        actual = read_table(root / "data" / name)
        assert len(actual) == len(expected), name
    # kind suy từ tiền tố id phải trùng kind mà mock ghi
    expected_kinds = {r["element_id"]: r["kind"] for r in read_table(mock_root / "parquet" / "elements")}
    actual_kinds = {r["element_id"]: r["kind"] for r in read_table(root / "data" / "elements")}
    assert actual_kinds == expected_kinds


@pytest.mark.parametrize(
    ("arxiv_id", "member"),
    [
        ("2506.00788", "kien"),
        ("2503.16914", "bao"),
        ("2502.20000", "nhi"),  # dải của Nhi đi qua hai tháng
        ("2503.01913", "nhi"),
        ("2411.03799", "khang"),
        ("2410.18024", "kiet"),
        ("2503.01914", None),  # nằm giữa hai dải
        ("2301.00001", None),
    ],
)
def test_assign_member(arxiv_id, member):
    assert ep.assign_member(arxiv_id) == member


def test_strict_stops_and_lenient_skips_broken_paper(mock_root, tmp_path):
    path = mock_root / "2401-00001" / "hierarchy.json"
    data = read_json(path)
    data["hierarchy"]["1"]["2401-00001#ghost"] = "2401-00001#nope"  # id không có trong elements
    write_json(path, data)

    with pytest.raises(ValueError, match="ghost"):
        run_export(mock_root, tmp_path)

    code, root = run_export(mock_root, tmp_path, "--lenient")
    assert code == ep.EXIT_FAILURES
    ids = {row["arxiv_id"] for row in read_table(root / "data" / "papers")}
    assert "2401.00001" not in ids and len(ids) == 3
    # bài bị bỏ thì predictions của nó cũng không lọt sang bảng khác
    assert all(r["arxiv_id"] != "2401.00001" for r in read_table(root / "data" / "predictions"))
