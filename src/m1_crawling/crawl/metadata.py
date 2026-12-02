"""Dựng ``metadata.json`` từ dòng discovery và chọn bài theo dải ID được giao.
"""

import logging
import re
from pathlib import Path

from src.common.utils_io import iter_jsonl

logger = logging.getLogger(__name__)


_FULL_ID = re.compile(r"^(?P<prefix>\d{4})\.(?P<number>\d{4,5})$")

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_schema_warned = False  # chỉ cảnh báo thiếu src.schemas một lần


def _iso_date(value: str | None) -> str | None:
    """Lấy phần ngày ``YYYY-MM-DD`` của chuỗi ISO 8601, hoặc None nếu không đọc được."""
    if value and _ISO_DATE.match(value):
        return value[:10]
    return None


def row_n_versions(row: dict) -> int:
    """Số version của một dòng discovery.

    [Review #3] Trước đây thiếu/None thì âm thầm coi là 1 version: bài có 4 version vẫn chỉ tải
    v1 rồi được đánh dấu hoàn tất. Giờ thiếu hoặc sai là LỖI, để không mất dữ liệu trong im lặng.

    Raises:
        ValueError: Khi ``n_versions`` thiếu, là None, không đọc được thành số, hoặc nhỏ hơn 1.
    """
    raw = row.get("n_versions")
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"{row.get('arxiv_id', '?')}: thieu truong n_versions trong discovery")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{row.get('arxiv_id', '?')}: n_versions khong hop le: {raw!r}") from None
    if value < 1:
        raise ValueError(f"{row.get('arxiv_id', '?')}: n_versions phai >= 1, nhan {value}")
    return value


def has_n_versions(row: dict) -> bool:
    """True nếu ``row_n_versions(row)`` đọc được."""
    try:
        row_n_versions(row)
    except ValueError:
        return False
    return True


def revised_dates(row: dict) -> tuple[list[str], list[int]]:
    """Ngày của v2..vn và danh sách số version KHÔNG có ngày hợp lệ.

    Dòng discovery chưa vá ``version_dates`` thì ngày version cuối lấy từ ``latest_version_date``.

    Returns:
        (revised_dates, missing): ``missing`` rỗng nghĩa là đủ ``n_versions - 1`` ngày.
    """
    n_versions = row_n_versions(row)
    version_dates = row.get("version_dates") or {}
    revised: list[str] = []
    missing: list[int] = []
    for number in range(2, n_versions + 1):
        value = version_dates.get(f"v{number}")
        if value is None and number == n_versions:
            value = row.get("latest_version_date")
        date = _iso_date(value)
        if date:
            revised.append(date)
        else:
            missing.append(number)
    return revised, missing


def build_metadata(row: dict) -> dict:
    """Dựng nội dung ``metadata.json`` (schema ``Paper``) từ một dòng discovery.

    ``submission_date`` là ngày v1; ``revised_dates`` là ngày các version v2..vn. Dòng discovery
    chưa vá ``version_dates`` thì ngày version cuối lấy từ ``latest_version_date``.

    Args:
        row: Một dòng của ``discovery_25k.jsonl``.

    Returns:
        Dict JSON-hóa được, đã qua kiểm tra của ``Paper`` (ID hợp lệ, không có trường lạ) khi
        ``src.schemas`` import được.
    """
    revised, missing = revised_dates(row)
    if missing:
        # [Review #9] Thiếu ngày của vài version giữa chừng: revised_dates ngắn hơn
        # n_versions - 1 và các ngày còn lại bị dồn lệch vị trí. Schema Paper không cho thêm
        # trường lạ nên không gắn cờ vào metadata.json; cờ đi vào summary
        # (``revised_dates_incomplete``) qua write_metadata_once.
        logger.warning(
            "%s: thieu ngay cua version %s -> revised_dates co %d/%d phan tu, "
            "cac ngay con lai co the bi lech vi tri",
            row.get("arxiv_id"),
            missing,
            len(revised),
            row_n_versions(row) - 1,
        )
    authors = row.get("authors") or []
    if isinstance(authors, (list, tuple)):
        authors = list(authors)
    else:
        # list("John Doe") sẽ ra ['J', 'o', 'h', ...] mà schema Paper vẫn chấp nhận: bọc lại.
        logger.warning(
            "%s: authors khong phai list (%s), boc thanh list 1 phan tu",
            row.get("arxiv_id"),
            type(authors).__name__,
        )
        authors = [str(authors)]
    metadata = {
        "arxiv_id": row["arxiv_id"],
        "title": row.get("title") or None,
        "authors": authors,
        "submission_date": _iso_date(row.get("v1_date")),
        "revised_dates": revised,
        "venue": row.get("venue") or None,
    }
    # Import khi cần: src.schemas kéo theo pyarrow/pydantic. Thiếu chúng thì vẫn crawl được
    # (metadata ghi cùng khóa nhưng không qua kiểm tra schema), tránh chặn việc crawl hàng giờ.
    global _schema_warned
    try:
        from src.schemas import Paper  # noqa: PLC0415
    except ImportError:
        if not _schema_warned:
            logger.warning(
                "Khong import duoc src.schemas (thieu pyarrow/pydantic?): "
                "metadata khong duoc kiem tra schema"
            )
            _schema_warned = True
        return metadata
    return Paper(**metadata).model_dump(mode="json")


def select_papers(
    discovery_path: Path, id_start: str, id_end: str, limit: int | None = None
) -> list[dict]:
    """Chọn các bài discovery nằm trong ``[id_start, id_end]`` (so sánh chuỗi ID, đã sắp xếp).

    ID đầy đủ ``YYMM.NNNNN`` cùng độ rộng nên so sánh chuỗi đúng thứ tự, kể cả dải đi qua nhiều
    tháng (cùng cách ``discovery.py`` lọc).

    Args:
        discovery_path: File jsonl của discovery.
        id_start: ID đầu dải (gồm cả ID này).
        id_end: ID cuối dải (gồm cả ID này).
        limit: Chỉ lấy N bài đầu (chạy thử); None là lấy hết.

    Returns:
        Danh sách dòng discovery, sắp xếp theo ID.
    """
    rows = [
        row
        for row in iter_jsonl(discovery_path)
        if "arxiv_id" in row and id_start <= row["arxiv_id"] <= id_end
    ]
    rows.sort(key=lambda row: row["arxiv_id"])
    return rows[:limit] if limit else rows


def find_ids_not_in_discovery(papers: list[dict], id_start: str, id_end: str) -> list[str] | None:
    """[Review #3] ID nằm trong dải được giao nhưng discovery không có (``select_papers`` bỏ qua).

    Chỉ tính được khi hai đầu dải cùng tháng (``YYMM``) và cùng độ rộng số thứ tự, vì khi đó
    mọi số ở giữa đều là ID có thể tồn tại. Dải đi qua nhiều tháng thì không biết mỗi tháng có
    bao nhiêu bài. Lưu ý: ID "thiếu" có thể là bài bị bộ lọc của discovery loại hợp lệ, hoặc
    ID không tồn tại trên arXiv; danh sách này chỉ để đo độ phủ, không tự động là lỗi.

    Args:
        papers: Các bài đã chọn bằng ``select_papers`` (chưa cắt ``limit``).
        id_start: ID đầu dải.
        id_end: ID cuối dải.

    Returns:
        Danh sách ID thiếu (sắp xếp), hoặc None nếu dải không tính được.
    """
    start, end = _FULL_ID.match(id_start), _FULL_ID.match(id_end)
    if not start or not end:
        return None
    if start["prefix"] != end["prefix"] or len(start["number"]) != len(end["number"]):
        return None
    width = len(start["number"])
    have = {row["arxiv_id"] for row in papers}
    return [
        f"{start['prefix']}.{number:0{width}d}"
        for number in range(int(start["number"]), int(end["number"]) + 1)
        if f"{start['prefix']}.{number:0{width}d}" not in have
    ]


def add_coverage(
    summary: dict, papers: list[dict], id_start: str, id_end: str, limit: int | None = None
) -> None:
    """[Review #3] Ghi độ phủ so với dải được giao vào ``summary`` và in cảnh báo.

    Thêm các khóa ``ids_not_in_discovery`` (danh sách, hoặc None nếu không tính được),
    ``ids_not_in_discovery_count`` và ``range_size``. Khi dùng ``limit`` thì bỏ qua, vì
    ``papers`` bị cắt chủ ý và mọi ID sau điểm cắt sẽ bị tính là thiếu.
    """
    missing = None if limit else find_ids_not_in_discovery(papers, id_start, id_end)
    summary["ids_not_in_discovery"] = missing
    summary["ids_not_in_discovery_count"] = None if missing is None else len(missing)
    if missing is None:
        logger.info(
            "Khong tinh duoc do phu so voi dai %s -> %s (limit hoac dai nhieu thang)",
            id_start,
            id_end,
        )
        return
    if missing:
        logger.warning(
            "%d ID trong dai %s -> %s KHONG co trong discovery (VD: %s)",
            len(missing),
            id_start,
            id_end,
            ", ".join(missing[:5]),
        )
