"""Ghi kết quả trích xuất thành thư mục ``v{n}/`` một cách nguyên tử (thư mục tạm rồi đổi tên).
"""

import logging
import os
import shutil
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def staging_dir(folder: Path, version: int) -> Path:
    """Tạo thư mục tạm cho ``folder/v{n}`` (cùng ổ đĩa để đổi tên là thao tác nguyên tử).

    Tên UNIQUE mỗi lần, nên không bao giờ phải xóa tmp cũ (tránh vòng lặp "tmp cũ bị
    Defender/Indexer lock -> rmtree fail -> lần sau lại fail").
    """
    tmp = folder / f".v{version}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    tmp.mkdir(parents=True)
    return tmp


def write_version(folder: Path, version: int, files: "dict[str, bytes] | Path") -> None:
    """Ghi một version ra ``folder/v{n}/`` theo kiểu nguyên tử.

    Nội dung nằm trong thư mục tạm rồi mới đổi tên, nên chương trình bị ngắt giữa chừng không
    để lại thư mục ``v{n}`` ghi dở.

    Args:
        folder: Thư mục của bài.
        version: Số version.
        files: Dict đường dẫn tương đối -> nội dung (rỗng thì tạo thư mục rỗng, tức "record
            rỗng"); HOẶC đường dẫn một thư mục tạm đã chứa sẵn nội dung (tạo bằng
            ``staging_dir`` và điền bằng ``extract_from_path``), khi đó hàm chỉ việc đổi tên.

    Raises:
        OSError: Khi ghi/đổi tên thất bại sau khi đã thử lại. Thư mục tạm được dọn.
    """
    final = folder / f"v{version}"
    tmp = files if isinstance(files, Path) else staging_dir(folder, version)
    try:
        if not isinstance(files, Path):
            for relpath, content in files.items():
                target = tmp / relpath
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        if final.exists():
            rmtree_with_retry(final)
        # Retry os.replace: Windows Defender/Indexer có thể lock tmp trong vài giây.
        last_error: Exception | None = None
        for wait in (0.5, 1.0, 2.0, 4.0):
            try:
                tmp.replace(final)
                return
            except PermissionError as exc:
                last_error = exc
                logger.warning(
                    "PermissionError khi doi ten %s -> %s, thu lai sau %.1fs", tmp, final, wait
                )
                time.sleep(wait)
        raise last_error  # type: ignore[misc]
    except Exception:
        rmtree_with_retry(tmp, ignore_errors=True)
        raise


def rmtree_with_retry(path: Path, *, ignore_errors: bool = False) -> None:
    """``shutil.rmtree`` có retry cho Windows/Defender/Indexer lock.

    Args:
        path: Thư mục cần xóa (không tồn tại thì bỏ qua).
        ignore_errors: True thì nuốt lỗi cuối cùng (dùng khi dọn tmp trong except).
    """
    if not path.exists():
        return
    last_error: Exception | None = None
    for wait in (0.5, 1.0, 2.0, 4.0):
        try:
            shutil.rmtree(path)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(wait)
    if not ignore_errors:
        raise last_error  # type: ignore[misc]
