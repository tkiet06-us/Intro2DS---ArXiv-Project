"""Module Crawling arXiv Multi-format (task P2-01).

Đọc danh sách bài từ discovery (``discovery_25k.jsonl``, đầu ra của P1-00), tải mã nguồn LaTeX
của MỌI version (v1, v2, ...) qua ``export.arxiv.org/src/{id}v{n}``, chỉ giữ lại ``.tex`` và
``.bib``, rồi ghi ra thư mục làm việc của M1/M2 (khớp ``tests/make_mock.py``)::

    <out>/2506-00788/metadata.json
    <out>/2506-00788/v1/main.tex, refs.bib, sections/intro.tex ...
    <out>/2506-00788/v2/...
    <out>/crawl_log.jsonl      # mỗi dòng một version: trạng thái, size_before/size_after...
    <out>/crawl_summary.json   # tổng hợp cho báo cáo M1

Quy định của arXiv mà module tuân thủ (đề bài + kế hoạch dự án):
    - CHỈ dùng ``export.arxiv.org``, tuyệt đối không dùng ``arxiv.org`` (sẽ bị khóa IP).
    - User-Agent mô tả rõ dự án + email liên hệ.
    - Một kết nối tại một thời điểm, hai lần gửi request cách nhau tối thiểu 3 giây
      (``--delay`` nhỏ hơn 3 bị từ chối).
    - Gặp HTTP 403 thì DỪNG NGAY, không thử lại (tránh bị khóa IP lâu hơn).

Quy tắc dữ liệu:
    - Nhận diện ``.tar.gz``, ``.tar`` và ``.gz`` đơn (một file ``.tex``). Chỉ giải nén ``.tex`` và
      ``.bib``; ảnh và mọi file khác không bao giờ vào corpus. Lệnh ``\\begin{figure}`` và
      ``\\includegraphics`` trong ``.tex`` được giữ NGUYÊN VĂN (module không sửa nội dung file).
    - Version không có TeX (PDF/Word-only, archive không có ``.tex``...) vẫn có thư mục
      ``v{n}/`` RỖNG ("record rỗng"), không bỏ qua.
    - Ghi ``size_before`` (tổng dung lượng mọi file trong archive, đã giải nén) và
      ``size_after`` (dung lượng ``.tex``/``.bib`` giữ lại) cho báo cáo M1.
    - Checkpoint/Resume: sau mỗi version ghi một dòng vào ``crawl_log.jsonl``; chạy lại cùng
      lệnh sẽ bỏ qua version đã xong và thử lại version bị lỗi. ``html_response`` và
      ``corrupt_archive`` cũng được thử lại (tối đa ``MAX_SOFT_RETRIES`` lần) trước khi chốt rỗng.

Luồng xử lý (sau đợt tối ưu M1; nhiều module nhỏ, mỗi module một nhiệm vụ):
    1. ``downloader.py``: tải TUẦN TỰ từng version thẳng xuống đĩa vào thư mục spool
       (``<stem>.part`` -> ``<stem>.src`` + ``<stem>.meta.json``). Đứt thì tải tiếp bằng ``Range``,
       kể cả sau khi tắt tiến trình. Version chỉ có PDF thì đóng kết nối ngay, không tải body.
    2. ``extractor.py``: một luồng nền đọc gói theo luồng, ghi ``.tex``/``.bib`` vào thư mục tạm,
       đổi tên nguyên tử thành ``v{n}/``, ghi dòng log rồi xóa gói. Luồng tải không phải chờ.
    3. Khởi động lại: gói còn trong spool mà chưa trích xuất được làm tiếp, KHÔNG tải lại.
    Mục ``crawler`` của ``configs/config.yaml``: ``timeout_read`` (30), ``extract_workers`` (1),
    ``max_spool_gb`` (2).
    Trường log mới (chỉ THÊM, trường cũ giữ nguyên nghĩa): ``wait_seconds``,
    ``transfer_seconds``, ``extract_seconds``, ``attempt_log``, ``body_skipped``.
    ``wall_seconds = seconds + extract_seconds``.

Dùng từ code khác (Runner ``main.py``): ``crawl_range(id_start, id_end, out_dir, resume=True)`` và
``crawl_paper(arxiv_id, out_dir)``, đúng chữ ký stub ban đầu của task (xem hai hàm đó bên dưới).

Cách chạy (từ thư mục gốc repo)::

    python -m src.m1_crawling.crawl.cli --id_start 2506.00788 --id_end 2506.05787 --contact "email"

Thông điệp in ra màn hình cố ý viết KHÔNG DẤU để console Windows (cp1252) không lỗi mã hóa.
"""

import os
from pathlib import Path

from src.common.ids import to_folder_name
from src.common.utils_io import iter_jsonl, write_json
from src.m1_crawling.crawl.log import load_log_state
from src.m1_crawling.crawl.loop import run
from src.m1_crawling.crawl.metadata import add_coverage, row_n_versions, select_papers
from src.m1_crawling.crawl.settings import (
    CONTACT_ENV,
    DEFAULT_DISCOVERY,
    LOG_NAME,
    SUMMARY_NAME,
    USER_AGENT,
)
from src.m1_crawling.fetch.downloader import PoliteFetcher
from src.m1_crawling.fetch.models import MIN_DELAY_S


def _require_contact(contact: str | None) -> str:
    """Lấy email liên hệ cho User-Agent từ tham số hoặc biến môi trường ``ARXIV_CONTACT``.

    Raises:
        ValueError: Khi không có email (arXiv yêu cầu User-Agent có thông tin liên hệ).
    """
    value = contact or os.environ.get(CONTACT_ENV)
    if not value:
        raise ValueError(
            f"can email lien he cho User-Agent: truyen contact=... hoac dat {CONTACT_ENV}"
        )
    return value


def _load_discovery_row(arxiv_id: str, discovery_path: Path) -> dict | None:
    """Tìm dòng discovery của một bài (None nếu không có)."""
    for row in iter_jsonl(discovery_path):
        if row.get("arxiv_id") == arxiv_id:
            return row
    return None


def crawl_paper(
    arxiv_id: str,
    out_dir: str | Path,
    *,
    row: dict | None = None,
    contact: str | None = None,
    discovery_path: str | Path = DEFAULT_DISCOVERY,
    delay: float = MIN_DELAY_S,
    write_metadata: bool = True,
    resume: bool = True,
    api_fallback: bool = True,
    fetcher: PoliteFetcher | None = None,
) -> dict:
    """Crawl MỌI version của MỘT bài, ghi vào ``<out_dir>/<yymm-id>/v{n}/``.

    Số version lấy từ discovery (``n_versions``), nên bài phải có trong ``discovery_path`` hoặc
    truyền sẵn ``row``.

    Args:
        arxiv_id: Mã chuẩn, ví dụ ``"2506.00788"`` hoặc ``"hep-th/9901001"``.
        out_dir: Thư mục đầu ra.
        row: Dòng discovery của bài (nếu có sẵn thì khỏi đọc file).
        contact: Email cho User-Agent (mặc định lấy biến môi trường ``ARXIV_CONTACT``).
        discovery_path: File discovery dùng khi không truyền ``row``.
        delay: Giây giữa hai request, tối thiểu 3.
        write_metadata: Ghi ``metadata.json``.
        resume: True bỏ qua version đã xong theo log; False tải lại.
        api_fallback: True thì thiếu ``n_versions`` trong discovery sẽ tra arXiv API.
        fetcher: Bộ tải có sẵn (tests truyền bản giả); None là tạo mới.

    Returns:
        Dict tổng hợp (như ``crawl_range``) kèm khóa ``versions``: trạng thái từng version.

    Raises:
        ValueError: Khi ID sai dạng, bài không có trong discovery, thiếu ``n_versions`` (mà tra
            API cũng không ra), hoặc thiếu email liên hệ.
        CrawlBlockedError: Khi arXiv trả HTTP 403.
        CrawlAbortedError: Khi quá nhiều lỗi liên tiếp.
    """
    to_folder_name(arxiv_id)  # ID sai dạng nổ ngay tại đây
    row = row or _load_discovery_row(arxiv_id, Path(discovery_path))
    if row is None:
        raise ValueError(f"{arxiv_id} khong co trong discovery {discovery_path} (can n_versions)")
    fetcher = fetcher or PoliteFetcher(USER_AGENT.format(contact=_require_contact(contact)), delay)
    out_dir = Path(out_dir)
    summary = run(
        [row],
        out_dir,
        fetcher,
        write_metadata=write_metadata,
        resume=resume,
        api_fallback=api_fallback,
    )
    state = load_log_state(out_dir / LOG_NAME)
    summary["versions"] = [
        {
            key: state[(arxiv_id, v)].get(key)
            for key in ("version", "status", "reason", "size_before", "size_after")
        }
        for v in range(1, row_n_versions(row) + 1)
        if (arxiv_id, v) in state
    ]
    return summary


def crawl_range(
    id_start: str,
    id_end: str,
    out_dir: str | Path,
    resume: bool = True,
    *,
    contact: str | None = None,
    discovery_path: str | Path = DEFAULT_DISCOVERY,
    delay: float = MIN_DELAY_S,
    limit: int | None = None,
    write_metadata: bool = True,
    max_consecutive_errors: int = 10,
    api_fallback: bool = True,
    max_disk_gb: float | None = None,
    fetcher: PoliteFetcher | None = None,
) -> dict:
    """Crawl mọi bài trong ``[id_start, id_end]``, có Checkpoint/Resume.

    Bốn tham số đầu giữ đúng chữ ký stub ban đầu của P2-01. Khác stub: trả về dict tổng hợp
    (ngoài ra cũng ghi ``<out_dir>/crawl_summary.json``); người gọi có thể bỏ qua giá trị trả về.

    Args:
        id_start: ID đầu dải (gồm cả ID này).
        id_end: ID cuối dải (gồm cả ID này).
        out_dir: Thư mục đầu ra.
        resume: True bỏ qua version đã xong theo log; False tải lại tất cả.
        contact: Email cho User-Agent (mặc định lấy biến môi trường ``ARXIV_CONTACT``).
        discovery_path: File jsonl của discovery (P1-00).
        delay: Giây giữa hai request, tối thiểu 3.
        limit: Chỉ crawl N bài đầu (chạy thử); None là hết.
        write_metadata: Ghi ``metadata.json`` cho mỗi bài.
        max_consecutive_errors: Dừng sau chừng này version lỗi liên tiếp.
        api_fallback: True thì thiếu ``n_versions`` trong discovery sẽ tra arXiv API.
        max_disk_gb: Dừng (``DiskLimitError``) khi thư mục output vượt mức này (GB).
        fetcher: Bộ tải có sẵn (tests truyền bản giả); None là tạo mới.

    Returns:
        Dict tổng hợp: số version theo trạng thái, size_before/size_after, ``exit_code``,
        ``ids_not_in_discovery``...

    Raises:
        FileNotFoundError: Khi không thấy file discovery.
        ValueError: Khi không có bài nào trong dải, thiếu email liên hệ, hoặc còn bài thiếu
            ``n_versions``.
        CrawlBlockedError: Khi arXiv trả HTTP 403.
        CrawlAbortedError: Khi quá nhiều lỗi liên tiếp.
    """
    discovery_path = Path(discovery_path)
    if not discovery_path.exists():
        raise FileNotFoundError(f"khong thay file discovery: {discovery_path}")
    papers = select_papers(discovery_path, id_start, id_end, limit)
    if not papers:
        raise ValueError(f"khong co bai nao trong dai {id_start} -> {id_end}")
    fetcher = fetcher or PoliteFetcher(USER_AGENT.format(contact=_require_contact(contact)), delay)
    out_dir = Path(out_dir)
    summary = run(
        papers,
        out_dir,
        fetcher,
        write_metadata=write_metadata,
        max_consecutive_errors=max_consecutive_errors,
        resume=resume,
        api_fallback=api_fallback,
        max_disk_gb=max_disk_gb,
    )
    add_coverage(summary, papers, id_start, id_end, limit)  # [Review #3] độ phủ so với dải
    write_json(out_dir / SUMMARY_NAME, summary)
    return summary
