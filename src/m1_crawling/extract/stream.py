"""Giải nén THEO LUỒNG xuống đĩa (không nạp cả archive vào RAM), từ file đã tải về spool.
"""

import gzip
import logging
import shutil
import tarfile
import zlib
from pathlib import Path
from typing import BinaryIO

from src.m1_crawling.extract.extractor import (
    COPY_BYTES,
    MARKER_SCAN_BYTES,
    READ_ERRORS,
    SINGLE_FILE_NAME,
    STATUS_EMPTY,
    STATUS_OK,
    BrokenArchiveError,
    Extracted,
    has_tex,
    member_decision,
    single_file_reason,
)
from src.m1_crawling.fetch.limits import MAX_UNCOMPRESSED_BYTES

logger = logging.getLogger(__name__)


def _clear_dir(folder: Path) -> None:
    """Xóa mọi thứ BÊN TRONG ``folder`` (giữ lại chính thư mục, tạo nếu chưa có)."""
    folder.mkdir(parents=True, exist_ok=True)
    for child in folder.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _read_block(reader: BinaryIO, size: int) -> bytes:
    """Đọc một khối; lỗi đọc gói được đổi thành ``BrokenArchiveError``."""
    try:
        return reader.read(size)
    except READ_ERRORS as exc:
        raise BrokenArchiveError(str(exc)) from exc


def _read_prefix(reader: BinaryIO, size: int) -> bytes:
    """Đọc đúng ``size`` byte đầu (ít hơn nếu hết file)."""
    blocks: list[bytes] = []
    remaining = size
    while remaining > 0:
        block = _read_block(reader, remaining)
        if not block:
            break
        blocks.append(block)
        remaining -= len(block)
    return b"".join(blocks)


def _tar_to_dir(tar: tarfile.TarFile, dest_tmp: Path) -> Extracted:
    """Duyệt tar TUẦN TỰ, ghi từng ``.tex``/``.bib`` thẳng vào ``dest_tmp``.

    Cùng quy tắc với ``_from_tar``. Lỗi ghi đĩa (đĩa đầy, tên file xung đột...) được ném ra
    nguyên vẹn để crawler ghi ``error`` kèm tên lỗi; chỉ lỗi ĐỌC gói mới thành ``corrupt_archive``.
    """
    result = Extracted(STATUS_EMPTY, "no_tex")
    seen: set[str] = set()
    members = iter(tar)
    try:
        while True:
            try:
                member = next(members)
            except StopIteration:
                break
            except READ_ERRORS as exc:
                raise BrokenArchiveError(str(exc)) from exc
            if not member.isfile():
                continue
            result.n_files_before += 1
            result.size_before += member.size
            if result.size_before > MAX_UNCOMPRESSED_BYTES:
                _clear_dir(dest_tmp)
                return Extracted(STATUS_EMPTY, "too_large", size_before=result.size_before)
            relpath, wanted = member_decision(member.name, member.size, seen)
            if relpath is None:
                if wanted:
                    result.skipped.append(member.name)
                continue
            try:
                handle = tar.extractfile(member)
            except READ_ERRORS as exc:
                raise BrokenArchiveError(str(exc)) from exc
            if handle is None:
                continue
            seen.add(relpath.lower())  # so khớp không phân biệt hoa thường (Windows)
            target = dest_tmp / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            written = 0
            with target.open("wb") as out:
                while True:
                    block = _read_block(handle, COPY_BYTES)
                    if not block:
                        break
                    out.write(block)
                    written += len(block)
            if written != member.size:
                raise BrokenArchiveError(f"{member.name}: doc {written}/{member.size} byte")
            result.sizes[relpath] = written
    except BrokenArchiveError as exc:
        logger.warning("Tar hong giua chung (%d file da doc): %s", result.n_files_before, exc)
        _clear_dir(dest_tmp)
        return Extracted(
            STATUS_EMPTY,
            "corrupt_archive",
            size_before=result.size_before,
            n_files_before=result.n_files_before,
        )
    if has_tex(result.sizes):
        result.status, result.reason = STATUS_OK, None
    else:
        # Chỉ có .bib/.bbl mà không có .tex: không phải bài LaTeX dùng được -> record rỗng.
        result.sizes.clear()
        _clear_dir(dest_tmp)
    return result


def _single_to_dir(
    reader: BinaryIO, dest_tmp: Path, *, source_size: int, max_bytes: int | None
) -> Extracted:
    """Nguồn là MỘT file: phân loại bằng phần đầu rồi chép theo khối vào ``main.tex``.

    Args:
        reader: Luồng nội dung (đã giải nén nếu nguồn là ``.gz``).
        dest_tmp: Thư mục tạm nhận ``main.tex``.
        source_size: Kích thước file nguồn trên đĩa (ghi vào ``size_before`` khi hỏng/quá lớn).
        max_bytes: Trần số byte sau giải nén; None là không giới hạn (nguồn không nén).
    """
    try:
        prefix = _read_prefix(reader, MARKER_SCAN_BYTES)
        reason = single_file_reason(prefix)
        total = len(prefix)
        target = dest_tmp / SINGLE_FILE_NAME
        out = target.open("wb") if reason is None else None
        try:
            if out is not None:
                out.write(prefix)
            while max_bytes is None or total <= max_bytes:
                block = _read_block(reader, COPY_BYTES)
                if not block:
                    break
                total += len(block)
                if out is not None:
                    out.write(block)
        finally:
            if out is not None:
                out.close()
    except BrokenArchiveError as exc:
        logger.warning("File gz hong: %s", exc)
        _clear_dir(dest_tmp)
        return Extracted(STATUS_EMPTY, "corrupt_archive", size_before=source_size)
    if max_bytes is not None and total > max_bytes:
        _clear_dir(dest_tmp)
        return Extracted(STATUS_EMPTY, "too_large", size_before=source_size)
    if reason is not None:
        return Extracted(STATUS_EMPTY, reason, size_before=total, n_files_before=1)
    return Extracted(
        STATUS_OK, sizes={SINGLE_FILE_NAME: total}, size_before=total, n_files_before=1
    )


def extract_from_path(path: Path, dest_tmp: Path) -> Extracted:
    """Phân tích gói nguồn nằm trên đĩa và ghi ``.tex``/``.bib`` thẳng vào ``dest_tmp``.

    Đọc theo luồng nên RAM không phụ thuộc kích thước gói. Kết quả (``status``, ``reason``, tên
    file, nội dung, ``size_before``, ``n_files_before``, ``skipped``) giống hệt
    ``extract_tex_sources`` trên cùng dãy byte. Không raise vì GÓI hỏng; lỗi ghi đĩa thì raise.

    Args:
        path: File gói đã tải xong.
        dest_tmp: Thư mục tạm nhận các file giữ lại (tạo nếu chưa có). Khi kết quả không phải
            ``ok`` thì thư mục này rỗng.

    Returns:
        Kết quả đã lọc; tên và kích thước file giữ lại nằm trong ``sizes``.
    """
    path = Path(path)
    dest_tmp.mkdir(parents=True, exist_ok=True)
    source_size = path.stat().st_size
    with path.open("rb") as handle:
        magic = handle.read(5)
    if magic == b"%PDF-":
        return Extracted(STATUS_EMPTY, "pdf_only", size_before=source_size, n_files_before=1)
    is_gzip = magic[:2] == b"\x1f\x8b"
    try:
        if is_gzip:
            # Tự giải nén bằng GzipFile (kiểm CRC và dấu kết thúc) rồi mới đưa cho tarfile đọc
            # tuần tự: lớp giải nén riêng của chế độ "r|gz" âm thầm chấp nhận file bị cắt cụt.
            with gzip.GzipFile(filename=path) as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
                return _tar_to_dir(tar, dest_tmp)
        with tarfile.open(name=path, mode="r|*") as tar:
            return _tar_to_dir(tar, dest_tmp)
    except tarfile.ReadError:
        pass  # không phải tar: thử .gz đơn / văn bản thô bên dưới
    except (EOFError, zlib.error, gzip.BadGzipFile) as exc:
        logger.warning("Archive hong: %s", exc)
        _clear_dir(dest_tmp)
        return Extracted(STATUS_EMPTY, "corrupt_archive", size_before=source_size)
    _clear_dir(dest_tmp)
    if is_gzip:
        with gzip.GzipFile(filename=path) as raw:
            return _single_to_dir(
                raw,
                dest_tmp,
                source_size=source_size,
                max_bytes=MAX_UNCOMPRESSED_BYTES,
            )
    if magic[:2] == b"PK":  # zip/docx: bài nộp dạng Word
        return Extracted(STATUS_EMPTY, "word_or_zip", size_before=source_size, n_files_before=1)
    with path.open("rb") as raw:
        return _single_to_dir(raw, dest_tmp, source_size=source_size, max_bytes=None)
