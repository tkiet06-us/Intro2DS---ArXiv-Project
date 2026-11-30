"""Log checkpoint (``crawl_log.jsonl``), đo RAM/đĩa và tổng hợp số liệu cho báo cáo M1.
"""

import os
import sys
import threading
from collections import Counter
from pathlib import Path

from src.common.ids import to_folder_name
from src.common.utils_io import append_jsonl, iter_jsonl
from src.m1_crawling.crawl.metadata import row_n_versions
from src.m1_crawling.extract.extractor import (
    STATUS_EMPTY,
)


def load_log_state(log_path: Path) -> dict[tuple[str, int], dict]:
    """Đọc log và trả về dòng MỚI NHẤT của từng (arxiv_id, version).

    Args:
        log_path: Đường dẫn ``crawl_log.jsonl`` (không tồn tại thì trả dict rỗng).

    Returns:
        (arxiv_id, version) -> bản ghi log cuối cùng.
    """
    state: dict[tuple[str, int], dict] = {}
    for record in iter_jsonl(log_path):
        if "arxiv_id" in record and "version" in record:
            state[(record["arxiv_id"], int(record["version"]))] = record
    return state


def _peak_rss_mb() -> float | None:
    """RAM ĐỈNH của tiến trình (MB); None nếu không đo được.

    [Review #4] ``info.rss`` chỉ là RAM tại thời điểm gọi chứ không phải đỉnh. Dùng
    ``resource.getrusage`` (Linux/macOS), Windows không có thì dùng ``peak_wset`` của psutil.
    """
    try:
        import resource  # noqa: PLC0415  (không có trên Windows)

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss: KB trên Linux, byte trên macOS
        return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except ImportError:
        try:
            import psutil  # noqa: PLC0415

            info = psutil.Process().memory_info()
            return round(getattr(info, "peak_wset", info.rss) / 2**20, 1)
        except ImportError:
            return None


def current_rss_mb() -> float | None:
    """RAM hiện tại (MB) của tiến trình; None nếu không đo được.

    Gọi sau mỗi version và ghi vào log (``rss_mb``) để ``summarize`` tính RAM TRUNG BÌNH
    (đề yêu cầu), vì peak một mình không cho biết mức dùng điển hình.
    """
    try:
        import psutil  # noqa: PLC0415

        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except ImportError:
        pass
    try:  # Linux không có psutil: đọc /proc (cột 2 của statm là số trang resident)
        with open("/proc/self/statm", encoding="ascii") as handle:
            pages = int(handle.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / 2**20, 1)
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def dir_bytes(path: Path) -> int:
    """Tổng dung lượng mọi file dưới ``path``."""
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def summarize(
    state: dict[tuple[str, int], dict], papers: list[dict], out_dir: Path, elapsed_s: float
) -> dict:
    """Tổng hợp số liệu cho báo cáo M1 từ log (chỉ các bài trong phạm vi đang chạy).

    Args:
        state: Kết quả ``load_log_state``.
        papers: Các bài đang crawl (dòng discovery).
        out_dir: Thư mục đầu ra (để đo dung lượng đĩa).
        elapsed_s: Thời gian của LẦN CHẠY NÀY (chỉ để tham khảo, resume sẽ ngắn hơn tổng).

    Returns:
        Dict tổng hợp: số bài/version theo trạng thái, size_before/size_after, tỉ lệ nén...
        Thời gian và RAM lấy từ LOG nên không lệch sau resume (khác ``elapsed_this_run_s``):
        ``wall_seconds_*``, ``seconds_per_paper*`` và ``rss_mb_*``. Log cũ chưa có
        ``wall_seconds``/``rss_mb`` thì bị bỏ qua (xem ``versions_with_wall_seconds``).
    """
    expected = {(row["arxiv_id"], v) for row in papers for v in range(1, row_n_versions(row) + 1)}
    records = [state[key] for key in expected if key in state]
    by_status = Counter(record["status"] for record in records)
    reasons = Counter(r.get("reason") for r in records if r["status"] == STATUS_EMPTY)
    size_before = sum(r.get("size_before") or 0 for r in records)
    size_after = sum(r.get("size_after") or 0 for r in records)
    seconds = [r["seconds"] for r in records if r.get("seconds") is not None]
    # [Review #5] wall_seconds = fetch + giải nén + ghi đĩa (đã gồm thời gian chờ delay);
    # cộng theo arxiv_id để có thời gian mỗi bài. Bài mới crawl dở thì tổng mới là phần đã xong.
    wall = [r["wall_seconds"] for r in records if r.get("wall_seconds") is not None]
    per_paper: dict[str, float] = {}
    for record in records:
        if record.get("wall_seconds") is not None:
            per_paper[record["arxiv_id"]] = (
                per_paper.get(record["arxiv_id"], 0.0) + record["wall_seconds"]
            )
    rss = [r["rss_mb"] for r in records if r.get("rss_mb") is not None]
    # Phân rã thời gian và lỗi theo lần thử (chỉ có ở log ghi từ bản tối ưu trở đi).
    attempt_errors: Counter[str] = Counter()
    for record in records:
        for attempt in record.get("attempt_log") or []:
            if attempt.get("error"):
                attempt_errors[str(attempt["error"]).split(":", 1)[0]] += 1
    return {
        "papers": len(papers),
        "versions_expected": len(expected),
        "versions_logged": len(records),
        "versions_not_attempted": len(expected) - len(records),
        "by_status": dict(by_status),
        "empty_reasons": {str(k): v for k, v in reasons.items()},
        "papers_with_no_tex_at_all": sum(
            1
            for row in papers
            if all(
                state.get((row["arxiv_id"], v), {}).get("status") == STATUS_EMPTY
                for v in range(1, row_n_versions(row) + 1)
            )
        ),
        "archive_bytes_downloaded": sum(r.get("archive_bytes") or 0 for r in records),
        # Body PDF KHÔNG tải (đóng kết nối ngay sau header); archive_bytes của các dòng này là
        # Content-Length, tức số byte đã tránh được chứ không phải số byte đã tải.
        "bytes_skipped_pdf": sum(
            r.get("archive_bytes") or 0 for r in records if r.get("body_skipped")
        ),
        "wait_seconds_total": round(sum(r.get("wait_seconds") or 0 for r in records), 1),
        "transfer_seconds_total": round(sum(r.get("transfer_seconds") or 0 for r in records), 1),
        "extract_seconds_total": round(sum(r.get("extract_seconds") or 0 for r in records), 1),
        "retry_attempts_total": sum(max((r.get("attempts") or 1) - 1, 0) for r in records),
        "attempt_errors_by_type": dict(attempt_errors),
        "size_before_bytes": size_before,
        "size_after_bytes": size_after,
        "size_after_over_before": round(size_after / size_before, 4) if size_before else None,
        "seconds_per_version_mean": round(sum(seconds) / len(seconds), 3) if seconds else None,
        "versions_with_wall_seconds": len(wall),
        "wall_seconds_total": round(sum(wall), 1),
        "wall_seconds_per_version_mean": round(sum(wall) / len(wall), 3) if wall else None,
        "seconds_per_paper_mean": (
            round(sum(per_paper.values()) / len(per_paper), 2) if per_paper else None
        ),
        "seconds_per_paper_max": round(max(per_paper.values()), 2) if per_paper else None,
        "seconds_per_paper": {pid: round(sec, 2) for pid, sec in sorted(per_paper.items())},
        "elapsed_this_run_s": round(elapsed_s, 1),  # chỉ lần chạy này, lệch sau resume
        "rss_mb_mean": round(sum(rss) / len(rss), 1) if rss else None,  # trung bình các mẫu/log
        "rss_mb_max_logged": max(rss) if rss else None,
        "peak_rss_mb": _peak_rss_mb(),  # đỉnh của TIẾN TRÌNH lần chạy này
        "output_dir_bytes": dir_bytes(out_dir) if out_dir.exists() else 0,
    }


_LOG_LOCK = (
    threading.Lock()
)  # mọi dòng crawl_log.jsonl (lỗi tải lẫn kết quả trích xuất) đi qua khóa này
SPOOL_SUFFIXES = (".meta.json", ".src", ".part")


def append_log(log_path: Path, record: dict) -> None:
    """Ghi một dòng log; an toàn khi luồng tải và luồng trích xuất cùng ghi."""
    with _LOG_LOCK:
        append_jsonl(log_path, record)


def spool_stem(arxiv_id: str, version: int) -> str:
    """Tên (không đuôi) của một version trong thư mục spool, ví dụ ``2410-13025v1``."""
    return f"{to_folder_name(arxiv_id)}v{version}"
