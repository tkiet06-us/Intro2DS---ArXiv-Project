"""P4-02 (Owner: Bảo) – Xuất 6 bảng Parquet phẳng và upload lên Hugging Face.

Sáu bảng của dataset cuối lấy từ ``src.schemas.PARQUET_SCHEMAS`` (nguồn sự thật duy nhất)
để tên bảng không lệch giữa schema, mock generator và exporter.
"""

from src.schemas import PARQUET_SCHEMAS

# papers, references, elements, hierarchy, bibtex, predictions (đề M1/M2/M3).
TABLES: tuple[str, ...] = tuple(PARQUET_SCHEMAS)


def export_all(processed_dir: str, out_dir: str) -> None:
    """Xuất mọi bảng trong ``TABLES`` ra ``<out_dir>/data/<table>/*.parquet``.

    Args:
        processed_dir: Thư mục dữ liệu đã xử lý của M1/M2/M3.
        out_dir: Thư mục gốc của dataset repo.

    Raises:
        NotImplementedError: Chưa hiện thực (task P4-02).
    """
    raise NotImplementedError("P4-02 chưa hiện thực")
