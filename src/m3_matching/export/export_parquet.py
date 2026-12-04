"""P4-02 (Owner: Bảo) – Xuất 6 bảng Parquet phẳng, chia theo dải ID, (tùy chọn) upload Hugging Face.

Luồng chạy: đọc -> kiểm tra -> ghi -> kiểm tra lại file đã ghi.

1. Đọc từng bài từ thư mục làm việc của M1/M2:
     <raw_dir>/<yymm-id>/metadata.json, references.json          (M1)
     <processed_dir>/<yymm-id>/hierarchy.json, refs.bib          (M2)
     --predictions: file/thư mục Parquet do P4-01 xuất (9 cột)
2. Dựng dòng bằng model Pydantic trong ``src/schemas.py`` (sai là nổ ngay) và kiểm tra chéo
   các bảng của CHÍNH bài đó (hierarchy ⊆ elements, predictions ⊆ bibtex/references).
3. Ghi ``<out_dir>/<thành_viên>/data/<bảng>/part-XXX.parquet`` theo ``PARQUET_SCHEMAS``.
4. Đọc lại schema từng shard, ghi Dataset Card ``README.md``, tùy chọn upload.

Cách chạy (từ thư mục gốc repo)::

    python -m src.m3_matching.export_parquet \\
        --raw_dir data/raw/papers_all --processed_dir data/processed/papers_all \\
        --predictions data/labels/predictions.parquet --out_dir hf_upload --members kien

Đọc thẳng từ thư mục Data/ của Drive (Colab: /content/drive/MyDrive/Data; Drive for Desktop:
G:/My Drive/Data). Các file .tar.gz được giải nén có chọn lọc (chỉ metadata.json, references.json,
hierarchy.json, refs.bib) vào --raw_dir/--processed_dir trên đĩa local rồi mới xuất::

    python -m src.m3_matching.export_parquet --drive_dir "/content/drive/MyDrive/Data" --members kien

Tham khảo: Hugging Face "Upload a dataset"/Dataset Card
(https://huggingface.co/docs/hub/datasets-adding).
"""

import argparse
import logging
import os
import shutil
import sys
import tarfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

from src.common.ids import from_folder_name, to_folder_name
from src.common.utils_io import read_json
from src.m2_parsing.bibtex.bibfile import parse_bib_file
from src.m2_parsing.dedup.fulltext import _infer_kind  # noqa: PLC2701  TODO: đổi thành hàm public
from src.m2_parsing.run_m2 import id_range_key
from src.schemas import MODELS, PARQUET_SCHEMAS, Bibtex, Element, Hierarchy, Paper, Prediction, Reference

logger = logging.getLogger(__name__)

# Dải ID cá nhân (README mục 4). Dải của Nhi đi qua hai tháng nên so sánh bằng id_range_key.
MEMBER_RANGES: dict[str, tuple[str, str]] = {
    "kien": ("2506.00788", "2506.05787"),
    "bao": ("2503.16914", "2503.21913"),
    "nhi": ("2502.18235", "2503.01913"),
    "khang": ("2411.03799", "2411.08798"),
    "kiet": ("2410.13025", "2410.18024"),
}
ALL_MEMBERS = "all"  # không chia: gom mọi bài vào một bộ (để kiểm tra tổng)
SHARD_ROWS = 200_000
PART_NAME = "part-{index:03d}.parquet"
EXIT_OK, EXIT_FAILURES, EXIT_BAD_INPUT = 0, 1, 2


@dataclass
class PaperSource:
    """Vị trí dữ liệu làm việc của một bài."""

    arxiv_id: str
    raw_dir: Path
    processed_dir: Path


@dataclass
class ExportReport:
    """Kết quả xuất một bộ dữ liệu."""

    member: str
    n_papers: int = 0
    failed: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- chia theo dải ID
def assign_member(arxiv_id: str) -> str | None:
    """Trả về thành viên có dải ID chứa ``arxiv_id``, hoặc None nếu không dải nào chứa."""
    key = id_range_key(arxiv_id)
    for member, (start, end) in MEMBER_RANGES.items():
        if id_range_key(start) <= key <= id_range_key(end):
            return member
    return None


def discover_papers(raw_dir: Path, processed_dir: Path) -> list[PaperSource]:
    """Liệt kê bài trong ``raw_dir`` (thư mục có metadata.json), sắp theo thứ tự ID."""
    sources: list[PaperSource] = []
    for child in sorted(raw_dir.iterdir()):
        if not child.is_dir() or not (child / "metadata.json").is_file():
            continue
        try:
            arxiv_id = from_folder_name(child.name)
        except ValueError:
            logger.warning("Bỏ qua thư mục không đúng dạng ID: %s", child.name)
            continue
        sources.append(PaperSource(arxiv_id, child, processed_dir / child.name))
    sources.sort(key=lambda source: id_range_key(source.arxiv_id))
    return sources


# --------------------------------------------------------------------------- nạp từ Drive
# Cấu trúc Drive: Data/M1_crawling/<tên>.tar.gz (+ papers_all.tar.gz), Data/m2_parsing/papers_<tên>.tar.gz,
# Data/m3_matching_v2/m3_outputs/predictions.parquet. Các thư mục m3_matching/, m3_data.zip,
# feature_analysis/ không cần cho việc xuất 6 bảng.
M1_SUBDIR = "M1_crawling"
M2_SUBDIR = "m2_parsing"
PREDICTIONS_REL = Path("m3_matching_v2") / "m3_outputs" / "predictions.parquet"
RAW_FILES = frozenset({"metadata.json", "references.json"})  # M1: chỉ cần hai file nhỏ này
PROCESSED_FILES = frozenset({"hierarchy.json", "refs.bib"})  # M2
STAGE_MARKER_DIR = ".staged"  # đánh dấu archive đã giải nén xong (để chạy lại không phải giải nén)


def select_archives(drive_dir: Path, members: list[str]) -> tuple[list[Path], list[Path]]:
    """Chọn archive M1 và M2 cần giải nén cho các ``members``.

    Bộ ``all`` dùng ``papers_all.tar.gz`` của M1 nếu có; các trường hợp khác dùng archive của
    từng thành viên (nhanh hơn nhiều khi chỉ xuất một người).

    Raises:
        FileNotFoundError: Khi thiếu archive nào đó (liệt kê hết các file thiếu).
    """
    names = list(MEMBER_RANGES) if ALL_MEMBERS in members else list(members)
    m1_dir, m2_dir = drive_dir / M1_SUBDIR, drive_dir / M2_SUBDIR
    papers_all = m1_dir / "papers_all.tar.gz"
    if ALL_MEMBERS in members and papers_all.is_file():
        m1 = [papers_all]
    else:
        m1 = [m1_dir / f"{name}.tar.gz" for name in names]
    m2 = [m2_dir / f"papers_{name}.tar.gz" for name in names]
    missing = [str(path) for path in (*m1, *m2) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu archive trên Drive: " + ", ".join(missing))
    return m1, m2


def default_predictions_path(drive_dir: Path) -> Path:
    """Đường dẫn ``predictions.parquet`` mới nhất (m3_matching_v2) trên Drive."""
    path = drive_dir / PREDICTIONS_REL
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy {path}; truyền --predictions để chỉ file khác")
    return path


def _flatten(name: str, wanted: frozenset[str]) -> str | None:
    """Đổi tên member trong tar thành ``<yymm-id>/<file>``; None nếu không cần giữ.

    Không phụ thuộc cách nén có tiền tố gì (``data/raw/papers_bao/...``, ``papers_bao/...``,
    hay không có tiền tố): lấy thành phần đường dẫn đầu tiên có dạng tên thư mục bài. Tên đích
    chỉ gồm thư mục bài đã kiểm tra dạng và một tên file cố định nên không có path traversal.
    """
    parts = [part for part in name.replace("\\", "/").split("/") if part not in ("", ".")]
    for index, part in enumerate(parts):
        try:
            from_folder_name(part)
        except ValueError:
            continue
        rest = parts[index + 1 :]
        return f"{part}/{rest[0]}" if len(rest) == 1 and rest[0] in wanted else None
    return None


def stage_archive(archive: Path, dest: Path, wanted: frozenset[str], *, force: bool = False) -> int:
    """Giải nén CÓ CHỌN LỌC một ``.tar.gz`` vào ``dest`` (làm phẳng thành ``dest/<yymm-id>/<file>``).

    Đọc tuần tự (không seek) nên chạy được trên ổ Drive gắn vào; chỉ ghi các file trong
    ``wanted`` nên không giải nén mã nguồn ``.tex`` nặng. Archive đã giải nén xong (cùng kích
    thước) thì bỏ qua, trừ khi ``force``.

    Returns:
        Số file đã ghi (0 nếu bỏ qua).

    Raises:
        tarfile.TarError, EOFError: Khi archive hỏng/cụt (không ghi dấu hoàn tất).
    """
    marker = dest / STAGE_MARKER_DIR / f"{archive.name}.done"
    size = str(archive.stat().st_size)
    if not force and marker.is_file() and marker.read_text(encoding="utf-8").strip() == size:
        logger.info("Bỏ qua %s (đã giải nén, dùng --restage để làm lại)", archive.name)
        return 0
    written = 0
    with tarfile.open(archive, mode="r|*") as tar:
        for member in tar:
            target = _flatten(member.name, wanted) if member.isfile() else None
            handle = tar.extractfile(member) if target else None
            if target is None or handle is None:
                continue
            out = dest / target
            out.parent.mkdir(parents=True, exist_ok=True)
            partial = out.with_name(out.name + ".part")
            with partial.open("wb") as sink:
                shutil.copyfileobj(handle, sink)
            partial.replace(out)
            written += 1
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(size, encoding="utf-8")
    logger.info("Giải nén %s: %d file", archive.name, written)
    return written


def stage_from_drive(
    drive_dir: Path, members: list[str], raw_dir: Path, processed_dir: Path, *, force: bool = False
) -> None:
    """Nạp dữ liệu M1 vào ``raw_dir`` và M2 vào ``processed_dir`` từ thư mục Data/ của Drive."""
    m1, m2 = select_archives(drive_dir, members)
    for archives, dest, wanted in ((m1, raw_dir, RAW_FILES), (m2, processed_dir, PROCESSED_FILES)):
        for archive in archives:
            stage_archive(archive, dest, wanted, force=force)


# --------------------------------------------------------------------------- đọc từng bảng
def load_paper(source: PaperSource) -> Paper:
    """Đọc ``metadata.json`` thành một dòng bảng ``papers``."""
    paper = Paper(**read_json(source.raw_dir / "metadata.json"))
    if paper.arxiv_id != source.arxiv_id:
        raise ValueError(f"metadata.json ghi {paper.arxiv_id}, thư mục là {source.arxiv_id}")
    return paper


def load_references(source: PaperSource) -> list[Reference]:
    """Đọc ``references.json`` (key dạng thư mục) thành các dòng bảng ``references``."""
    path = source.raw_dir / "references.json"
    if not path.is_file():
        return []
    return [
        Reference(arxiv_id=source.arxiv_id, ref_arxiv_id=from_folder_name(key), **(info or {}))
        for key, info in sorted(read_json(path).items())
    ]


def load_elements_and_hierarchy(source: PaperSource) -> tuple[list[Element], list[Hierarchy]]:
    """Đọc ``hierarchy.json`` của M2 thành dòng bảng ``elements`` và ``hierarchy``.

    ``kind`` không được M2 lưu nên suy ra từ tiền tố id (``h``, ``s``, ``fig``...).
    """
    path = source.processed_dir / "hierarchy.json"
    if not path.is_file():  # empty_record / failed / skipped_large: không có cây
        return [], []
    data = read_json(path)
    prefix = to_folder_name(source.arxiv_id)
    elements: list[Element] = []
    for element_id, content in data["elements"].items():
        if element_id.split("#", 1)[0] != prefix:
            raise ValueError(f"element_id {element_id!r} không bắt đầu bằng {prefix!r}")
        elements.append(
            Element(
                element_id=element_id,
                arxiv_id=source.arxiv_id,
                kind=_infer_kind(element_id, content),
                content=content,
            )
        )
    hierarchy = [
        Hierarchy(arxiv_id=source.arxiv_id, version=int(version), element_id=child, parent_id=parent)
        for version, edges in sorted(data["hierarchy"].items(), key=lambda item: int(item[0]))
        for child, parent in edges.items()
    ]
    return elements, hierarchy


def load_bibtex(source: PaperSource) -> list[Bibtex]:
    """Đọc ``refs.bib`` đã chuẩn hóa của M2 thành các dòng bảng ``bibtex``."""
    path = source.processed_dir / "refs.bib"
    if not path.is_file():
        return []
    allowed = set(Bibtex.model_fields) - {"arxiv_id"}
    rows: list[Bibtex] = []
    seen: set[str] = set()
    for entry in parse_bib_file(path):
        key = str(entry.get("citation_key") or "").strip()
        if not key or key in seen:
            logger.warning("%s: bỏ citation_key rỗng/trùng %r", source.arxiv_id, key)
            continue
        seen.add(key)
        data = {name: value for name, value in entry.items() if name in allowed}
        data["authors"] = [str(author) for author in data.get("authors") or []]
        rows.append(Bibtex(arxiv_id=source.arxiv_id, **data))
    return rows


def load_predictions(path: Path | None) -> dict[str, list[Prediction]]:
    """Đọc ``predictions`` do P4-01 xuất, kiểm tra từng dòng, gom theo ``arxiv_id``."""
    grouped: dict[str, list[Prediction]] = defaultdict(list)
    if path is None:
        logger.warning("Không có --predictions: bảng predictions sẽ rỗng")
        return grouped
    for row in pq.read_table(path).to_pylist():
        prediction = Prediction(**row)
        grouped[prediction.arxiv_id].append(prediction)
    return grouped


# --------------------------------------------------------------------------- kiểm tra chéo
def check_paper(rows: dict[str, list[BaseModel]]) -> None:
    """Kiểm tra các bảng của MỘT bài khớp nhau; sai thì ValueError.

    - mọi ``element_id``/``parent_id`` của hierarchy phải có trong elements;
    - predictions: mỗi mục BibTeX đúng một dòng, đáp án và ứng viên nằm trong references của bài.
    """
    element_ids = {row.element_id for row in rows["elements"]}
    for edge in rows["hierarchy"]:
        for node in (edge.element_id, edge.parent_id):
            if node not in element_ids:
                raise ValueError(f"hierarchy v{edge.version}: {node!r} không có trong elements")

    predictions = rows["predictions"]
    if not predictions:
        return
    bib_keys = {row.citation_key for row in rows["bibtex"]}
    pred_keys = [row.citation_key for row in predictions]
    if len(pred_keys) != len(set(pred_keys)) or set(pred_keys) != bib_keys:
        raise ValueError(
            "predictions phải có đúng một dòng cho mỗi mục BibTeX; "
            f"thiếu={sorted(bib_keys - set(pred_keys))[:5]}, thừa={sorted(set(pred_keys) - bib_keys)[:5]}"
        )
    pool = {row.ref_arxiv_id for row in rows["references"]}
    for row in predictions:
        ids = {row.groundtruth_arxiv_id, row.cand_1, row.cand_2, row.cand_3, row.cand_4, row.cand_5}
        ids.discard(None)
        if not ids <= pool:
            raise ValueError(f"{row.citation_key}: id ngoài pool references: {sorted(ids - pool)[:5]}")


def build_paper_rows(
    source: PaperSource, predictions: list[Prediction]
) -> dict[str, list[BaseModel]]:
    """Dựng và kiểm tra toàn bộ dòng của một bài (đủ 6 bảng). Một bài hoặc đủ, hoặc không có gì."""
    elements, hierarchy = load_elements_and_hierarchy(source)
    rows: dict[str, list[BaseModel]] = {
        "papers": [load_paper(source)],
        "elements": elements,
        "hierarchy": hierarchy,
        "bibtex": load_bibtex(source),
        "references": load_references(source),
        "predictions": list(predictions),
    }
    check_paper(rows)
    return rows


# --------------------------------------------------------------------------- ghi Parquet
class ShardWriter:
    """Ghi một bảng thành nhiều shard ``part-XXX.parquet`` để không giữ cả bảng trong RAM."""

    def __init__(self, name: str, directory: Path, shard_rows: int = SHARD_ROWS) -> None:
        self.name = name
        self.schema = PARQUET_SCHEMAS[name]
        self.directory = directory
        self.shard_rows = shard_rows
        self.buffer: list[dict] = []
        self.n_shards = 0
        self.n_rows = 0
        directory.mkdir(parents=True, exist_ok=True)
        for old in directory.glob("*.parquet"):  # không để shard của lần xuất trước lẫn vào
            old.unlink()

    def add(self, row: BaseModel) -> None:
        """Thêm một dòng đã là model Pydantic đúng loại của bảng."""
        if not isinstance(row, MODELS[self.name]):
            raise TypeError(f"Bảng {self.name} cần {MODELS[self.name].__name__}, nhận {type(row).__name__}")
        self.buffer.append(row.model_dump(mode="json"))
        self.n_rows += 1
        if len(self.buffer) >= self.shard_rows:
            self._flush()

    def _flush(self) -> None:
        # Truyền schema tường minh để kiểu cột (int32, dictionary, non-null) không do pyarrow đoán.
        table = pa.Table.from_pylist(self.buffer, schema=self.schema)
        pq.write_table(table, self.directory / PART_NAME.format(index=self.n_shards))
        self.n_shards += 1
        self.buffer = []

    def close(self) -> None:
        """Ghi nốt phần còn lại; bảng rỗng vẫn có một shard rỗng để Hub nhận đủ 6 config."""
        if self.buffer or self.n_shards == 0:
            self._flush()


def export_member(
    member: str,
    sources: list[PaperSource],
    predictions: dict[str, list[Prediction]],
    out_dir: Path,
    *,
    strict: bool = True,
    shard_rows: int = SHARD_ROWS,
) -> ExportReport:
    """Xuất một bộ dữ liệu vào ``out_dir/<member>/data/<bảng>/``.

    Args:
        member: Tên bộ (thành viên hoặc ``all``).
        sources: Các bài thuộc bộ này.
        predictions: ``arxiv_id`` -> predictions của bài (đã kiểm tra).
        out_dir: Thư mục gốc đầu ra.
        strict: True thì bài lỗi làm dừng ngay; False thì ghi log, bỏ nguyên bài đó và đi tiếp.
        shard_rows: Số dòng tối đa mỗi shard.

    Returns:
        Báo cáo số bài, bài lỗi, số dòng từng bảng.
    """
    root = out_dir / member
    writers = {name: ShardWriter(name, root / "data" / name, shard_rows) for name in PARQUET_SCHEMAS}
    report = ExportReport(member)
    for source in sources:
        try:
            rows = build_paper_rows(source, predictions.get(source.arxiv_id, []))
        except (ValueError, KeyError, TypeError, OSError) as exc:  # ValidationError là ValueError
            if strict:
                logger.error("%s: %s (dùng --lenient để bỏ qua bài lỗi)", source.arxiv_id, exc)
                raise
            logger.exception("Bỏ bài %s", source.arxiv_id)
            report.failed[source.arxiv_id] = f"{type(exc).__name__}: {str(exc)[:300]}"
            continue
        for name, items in rows.items():
            for row in items:
                writers[name].add(row)
        report.n_papers += 1
    for writer in writers.values():
        writer.close()
    report.counts = {name: writer.n_rows for name, writer in writers.items()}
    return report


# --------------------------------------------------------------------------- kiểm tra lại + card
def _plain(data_type: pa.DataType) -> pa.DataType:
    """dictionary<string> và string coi là cùng kiểu khi so schema."""
    return data_type.value_type if pa.types.is_dictionary(data_type) else data_type


def verify_dataset(root: Path) -> dict[str, int]:
    """Đọc lại schema mọi shard và so với ``PARQUET_SCHEMAS``; trả về số dòng từng bảng."""
    counts: dict[str, int] = {}
    for name, expected in PARQUET_SCHEMAS.items():
        shards = sorted((root / "data" / name).glob("*.parquet"))
        if not shards:
            raise FileNotFoundError(f"Thiếu shard của bảng {name} trong {root}")
        counts[name] = 0
        for shard in shards:
            parquet_file = pq.ParquetFile(shard)
            actual = parquet_file.schema_arrow
            if actual.names != expected.names:
                raise ValueError(f"{shard}: cột {actual.names} khác {expected.names}")
            for want, got in zip(expected, actual, strict=True):
                if want.nullable != got.nullable or _plain(want.type) != _plain(got.type):
                    raise ValueError(f"{shard}: cột {want.name} sai kiểu hoặc nullable")
            counts[name] += parquet_file.metadata.num_rows
    return counts


def write_dataset_card(root: Path, member: str, counts: dict[str, int]) -> None:
    """Ghi ``README.md`` có khối YAML khai báo 6 config (không dùng loading script)."""
    configs = "\n".join(
        f"- config_name: {name}\n  data_files:\n  - split: train\n    path: data/{name}/*.parquet"
        for name in PARQUET_SCHEMAS
    )
    table = "\n".join(f"| `{name}` | {count} |" for name, count in counts.items())
    text = (
        f"---\nconfigs:\n{configs}\n---\n\n"
        f"# arXiv Pipeline Dataset ({member})\n\n"
        "Bộ dữ liệu thuộc đồ án Intro2DS: Crawl – Parse – Match.\n\n"
        f"| Bảng | Số dòng |\n|---|---|\n{table}\n"
    )
    (root / "README.md").write_text(text, encoding="utf-8")


def upload(folder: Path, repo_id: str, *, public: bool) -> None:
    """Upload thư mục lên Hugging Face bằng ``HF_TOKEN`` (quyền Write) trong môi trường.

    Repo mới tạo ở chế độ Private để xem thử viewer trước; thêm ``public=True`` hoặc đổi trong
    Settings của dataset khi đã kiểm tra xong.
    """
    from huggingface_hub import HfApi  # noqa: PLC0415  (chỉ cần khi upload)

    token = os.environ.get("HF_TOKEN")
    if not token or token == "your_huggingface_token":
        raise SystemExit("Chưa cấu hình HF_TOKEN hợp lệ (xem .env.example)")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=not public, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="dataset")
    logger.info("Đã upload %s -> https://huggingface.co/datasets/%s", folder, repo_id)


# --------------------------------------------------------------------------- CLI
DEFAULT_DRIVE_DIR = Path("/content/drive/MyDrive/Data")


def build_parser() -> argparse.ArgumentParser:
    """Bộ phân tích tham số."""
    parser = argparse.ArgumentParser(description="Xuất 6 bảng Parquet và chia theo dải ID.")
    parser.add_argument(
        "--drive_dir",
        type=Path,
        default=None,
        help=f"Thư mục Data/ trên Google Drive (vd: {DEFAULT_DRIVE_DIR}); bỏ trống để đọc trực tiếp từ --raw_dir/--processed_dir",
    )
    parser.add_argument(
        "--restage",
        action="store_true",
        help="Giải nén lại archive từ Drive kể cả khi đã có dấu .done",
    )
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw/papers_all"))
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed/papers_all"))
    parser.add_argument("--predictions", type=Path, default=None, help="Parquet 9 cột của P4-01")
    parser.add_argument("--out_dir", type=Path, default=Path("hf_upload"))
    parser.add_argument(
        "--members",
        nargs="+",
        default=list(MEMBER_RANGES),
        choices=[*MEMBER_RANGES, ALL_MEMBERS],
        help="Bộ cần xuất ('all' = không chia)",
    )
    parser.add_argument("--shard_rows", type=int, default=SHARD_ROWS)
    parser.add_argument("--lenient", action="store_true", help="Bỏ bài lỗi thay vì dừng")
    parser.add_argument("--upload_repo", default=None, help="username/ten-dataset (chỉ 1 member)")
    parser.add_argument("--public", action="store_true", help="Tạo repo Public khi upload")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI. Trả 0 xong, 1 có bài bị bỏ (--lenient), 2 sai tham số/dữ liệu."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        from dotenv import load_dotenv  # noqa: PLC0415

        load_dotenv()
    except ImportError:
        logger.warning("Chưa cài python-dotenv: phải set HF_TOKEN trực tiếp")

    args = build_parser().parse_args(argv)
    if args.upload_repo and len(args.members) != 1:
        logger.error("--upload_repo chỉ dùng với đúng một --members")
        return EXIT_BAD_INPUT

    # Nạp dữ liệu từ Google Drive vào thư mục đệm local (--raw_dir, --processed_dir)
    if args.drive_dir is not None:
        if not args.drive_dir.is_dir():
            logger.error("Không thấy --drive_dir: %s", args.drive_dir)
            return EXIT_BAD_INPUT
        try:
            stage_from_drive(
                args.drive_dir,
                args.members,
                args.raw_dir,
                args.processed_dir,
                force=args.restage,
            )
            if args.predictions is None:
                args.predictions = default_predictions_path(args.drive_dir)
        except (FileNotFoundError, tarfile.TarError, EOFError) as exc:
            logger.error("Lỗi khi đọc dữ liệu từ Drive: %s", exc)
            return EXIT_BAD_INPUT

    if not args.raw_dir.is_dir():
        logger.error("Không thấy --raw_dir: %s", args.raw_dir)
        return EXIT_BAD_INPUT

    sources = discover_papers(args.raw_dir, args.processed_dir)
    predictions = load_predictions(args.predictions)
    orphans = set(predictions) - {source.arxiv_id for source in sources}
    if orphans:
        logger.warning("%d bài có predictions nhưng không có dữ liệu: %s", len(orphans), sorted(orphans)[:5])

    by_member: dict[str, list[PaperSource]] = defaultdict(list)
    unassigned = 0
    for source in sources:
        member = ALL_MEMBERS if ALL_MEMBERS in args.members else assign_member(source.arxiv_id)
        if member is None:
            unassigned += 1
        elif member in args.members or member == ALL_MEMBERS:
            by_member[member].append(source)
    if unassigned:
        logger.warning("%d bài không thuộc dải ID nào (không được xuất)", unassigned)

    exit_code = EXIT_OK
    for member in args.members:
        report = export_member(
            member,
            by_member[member],
            predictions,
            args.out_dir,
            strict=not args.lenient,
            shard_rows=args.shard_rows,
        )
        root = args.out_dir / member
        counts = verify_dataset(root)
        write_dataset_card(root, member, counts)
        logger.info("[%s] %d bài, bỏ %d, dòng: %s", member, report.n_papers, len(report.failed), counts)
        if report.failed:
            exit_code = EXIT_FAILURES
        if args.upload_repo:
            upload(root, args.upload_repo, public=args.public)
    return exit_code