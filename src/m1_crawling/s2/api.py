"""Lấy danh sách tham khảo của một bài báo từ Semantic Scholar API (M1, task P2-02).

Mỗi bài được lưu thành hai file trong thư mục của bài:

- ``references_all.json``: MỌI reference S2 trả về, kể cả ref không có arXiv ID (đề M1 yêu cầu
  giữ đầy đủ ở máy; chỉ lọc theo arXiv ID khi xuất bảng ``references`` Parquet).
- ``references.json``: chỉ các reference có arXiv ID, key dạng "yymm-id", đúng định dạng của
  mock để M3 dùng được ngay.

Lưu ý: S2 lưu reference theo BÀI, không phân biệt version, nên chỉ cần gọi một lần cho mỗi bài.

Tham khảo: Semantic Scholar Academic Graph API, https://api.semanticscholar.org/api-docs/
"""

import logging
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import requests

from src.common.ids import to_folder_name
from src.common.utils_io import read_json, write_json
from src.m1_crawling.s2.client import S2Client
from src.m1_crawling.s2.fetch import (
    fetch_references,
    fetch_references_batch,
    is_done,
    load_not_found,
    mark_not_found,
    to_references_json,
)
from src.m1_crawling.s2.models import BATCH_SIZE, CrawlResult, S2Error, S2Reference

logger = logging.getLogger(__name__)


def crawl_references_batch(
    arxiv_ids: list[str],
    root: Path,
    client: S2Client | None = None,
    on_result: Callable[[CrawlResult, float], None] | None = None,
    resume: bool = True,
) -> list[CrawlResult]:
    """Lấy references của nhiều bài cùng lúc bằng POST /paper/batch.

    Hiệu quả hơn crawl_references khi xử lý nhiều bài: gom BATCH_SIZE bài vào một request
    thay vì gọi đơn lẻ từng bài. Bài đã có references.json (resume) được bỏ qua trước khi
    gộp vào batch để không tốn request.

    Thời gian trả cho ``on_result`` = thời gian request batch chia đều (amortized)
    cho mỗi bài trong ``to_fetch`` + thời gian ghi file riêng của bài đó. Bài
    ``skipped`` không nhận phần network vì không có request nào cho chúng.

    Args:
        arxiv_ids: Danh sách mã arXiv chuẩn, theo thứ tự đầu vào.
        root: Thư mục gốc chứa các thư mục bài, ví dụ data/raw.
        client: Client dùng chung; None thì tạo từ cấu hình mặc định.
        on_result: Hàm gọi sau mỗi bài với (kết quả, số giây xử lý).
        resume: True thì bỏ qua bài đã có references.json.

    Returns:
        Kết quả của từng bài theo thứ tự đầu vào.
    """
    client = client or S2Client()
    results: list[CrawlResult] = []

    # Phân loại: bài đã xong (skipped) và bài cần crawl.
    to_fetch: list[str] = []
    skipped_set: set[str] = set()
    not_found_known = load_not_found(root) if resume else set()
    skipped_nf_set: set[str] = set()
    all_not_found = load_not_found(root)  # để không ghi trùng khi đánh dấu mới
    for arxiv_id in arxiv_ids:
        try:
            target = root / to_folder_name(arxiv_id) / "references.json"
        except ValueError:
            # to_folder_name cũng validate; bắt sớm để không crash cả vòng.
            logger.exception("Lỗi khi lấy reference của %s", arxiv_id)
            continue
        if resume and target.exists():
            skipped_set.add(arxiv_id)
        elif resume and arxiv_id in not_found_known:
            skipped_nf_set.add(arxiv_id)  # lần trước S2 đã báo không có: không cào lại
        else:
            # Không cần validate lại
            to_fetch.append(arxiv_id)

    # Gọi batch cho những bài cần crawl.
    fetch_results: dict[str, list[S2Reference] | None] = {}
    failed_ids: set[str] = set()
    # Một batch call phục vụ nhiều bài cùng lúc nên không đo riêng được từng bài.
    # Amortize: tổng thời gian mạng của batch chia đều cho số bài trong to_fetch,
    # để avg_seconds_per_paper của Profiler phản ánh cả network.
    batch_seconds_per_paper = 0.0
    if to_fetch:
        batch_started = time.perf_counter()
        try:
            fetch_results = fetch_references_batch(to_fetch, client)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status != 400:
                # 401/403/... hoặc không rõ mã: thử lại cũng vô ích, đánh failed cả nhóm
                # để lần Resume sau thử lại, không làm sập luồng S2.
                logger.exception("Batch loi HTTP %s; chuyen toan nhom sang failed", status)
                failed_ids = set(to_fetch)
            else:
                logger.warning("Batch 400, chuyển sang GET từng bài (%d bài)", len(to_fetch))
                for aid in to_fetch:
                    try:
                        fetch_results[aid] = fetch_references(aid, client)
                    except requests.HTTPError as inner:
                        if inner.response is not None and inner.response.status_code == 400:
                            fetch_results[aid] = None  # S2 không nhận ID này: not_found
                        else:
                            failed_ids.add(aid)
                    except S2Error:
                        failed_ids.add(aid)
        except (S2Error, requests.RequestException):
            logger.exception("Lỗi batch; chuyển toàn nhóm sang failed")
            failed_ids = set(to_fetch)
        finally:
            # to_fetch không rỗng nên không chia cho 0.
            batch_seconds_per_paper = (time.perf_counter() - batch_started) / len(to_fetch)

    # Duyệt theo thứ tự đầu vào để kết quả khớp arxiv_ids.
    for arxiv_id in arxiv_ids:
        started = time.perf_counter()
        if arxiv_id in skipped_set:
            # Không có request cho bài skipped → không cộng giờ mạng.
            result = CrawlResult(arxiv_id=arxiv_id, status="skipped")
            api_seconds = 0.0
        elif arxiv_id in skipped_nf_set:
            result = CrawlResult(arxiv_id=arxiv_id, status="skipped_not_found")
            api_seconds = 0.0
        elif arxiv_id in failed_ids:
            # Batch call đã được gửi nhưng lỗi — mạng đã tiêu → cộng giờ mạng.
            result = CrawlResult(arxiv_id=arxiv_id, status="failed")
            api_seconds = batch_seconds_per_paper
        elif arxiv_id not in fetch_results:
            # 1) ID sai dạng: đã log exception ở vòng validate phía trên.
            # 2) Fallback GET thất bại trong fetch_references_batch (đã log ở đó).
            # Cả hai đều để failed để lần Resume sau thử lại.
            result = CrawlResult(arxiv_id=arxiv_id, status="failed")
            api_seconds = 0.0
        else:
            refs = fetch_results[arxiv_id]
            paper_dir = root / to_folder_name(arxiv_id)
            # not_found cũng đã tiêu network (S2 trả null) → vẫn cộng giờ mạng.
            api_seconds = batch_seconds_per_paper
            try:
                if refs is None:
                    logger.warning("S2 không có bài %s", arxiv_id)
                    mark_not_found(root, arxiv_id, all_not_found)
                    result = CrawlResult(arxiv_id=arxiv_id, status="not_found")
                else:
                    by_arxiv = to_references_json(arxiv_id, refs)
                    paper_dir.mkdir(parents=True, exist_ok=True)
                    write_json(
                        paper_dir / "references_all.json",
                        [ref.model_dump(mode="json") for ref in refs],
                    )
                    write_json(paper_dir / "references.json", by_arxiv)
                    logger.info(
                        "Xong reference %s: %d ref, %d có arXiv ID",
                        arxiv_id,
                        len(refs),
                        len(by_arxiv),
                    )
                    result = CrawlResult(
                        arxiv_id=arxiv_id,
                        status="done",
                        n_refs=len(refs),
                        n_refs_co_arxiv_id=len(by_arxiv),
                    )
            except OSError:
                logger.exception("Lỗi ghi file cho %s", arxiv_id)
                result = CrawlResult(arxiv_id=arxiv_id, status="failed")

        results.append(result)
        if on_result is not None:
            # Tổng thời gian bài = giờ mạng amortized + giờ ghi file riêng của bài.
            on_result(result, api_seconds + (time.perf_counter() - started))

    return results


def run_s2_stage(
    arxiv_ids: Iterable[str],
    root: Path,
    client: S2Client | None = None,
    on_result: Callable[[CrawlResult, float], None] | None = None,
    resume: bool = True,
    batch_size: int = BATCH_SIZE,
) -> list[CrawlResult]:
    """Chạy bước S2 cho cả một dải bài; một bài lỗi không làm sập cả dải.

    Hàm này không phụ thuộc vào bước tải source của arXiv (S2 chỉ cần arxiv_id), nên có thể
    chạy trong một luồng riêng song song với crawler arXiv mà không vi phạm giới hạn nào.

    Resume được lọc TRƯỚC khi chia chunk, để bài pending rải rác gom được vào ít request
    nhất có thể. ``crawl_references_batch`` được gọi với ``resume=False`` (đã lọc ở ngoài).

    Ghi chú thứ tự ``on_result``: các bài pending được báo trước (theo thứ tự chunk),
    sau đó các bài skipped (theo thứ tự đầu vào).

    Args:
        arxiv_ids: Các mã arXiv chuẩn (list hay generator đều được).
        root: Thư mục gốc chứa các thư mục bài (tên dạng "yymm-id"), ví dụ data/raw.
        client: Client dùng chung cho cả dải; None thì tạo từ cấu hình mặc định.
        on_result: Hàm gọi sau mỗi bài với (kết quả, số giây xử lý). Bài skipped được
            báo với 0.0 giây để caller đếm đủ số bài dù chúng không tiêu network.
        resume: True thì bỏ qua bài đã có references.json.
        batch_size: Số bài mỗi chunk gửi xuống crawl_references_batch. Dùng làm
            checkpoint granularity khi giữa dải có 1 chunk lỗi.

    Returns:
        Kết quả của từng bài theo đúng thứ tự đầu vào.
    """
    client = client or S2Client()
    all_ids = list(arxiv_ids)

    # Filter resume TRƯỚC khi chia chunk để pending rải rác gom được vào ít POST nhất.
    not_found = load_not_found(root) if resume else set()
    pending = [aid for aid in all_ids if not is_done(root, aid, not_found)] if resume else all_ids

    by_id: dict[str, CrawlResult] = {}
    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        # resume=False vì đã filter ở trên, tránh kiểm tra đĩa hai lần.
        for result in crawl_references_batch(chunk, root, client, on_result, resume=False):
            by_id[result.arxiv_id] = result

    # Merge theo đúng thứ tự all_ids; bài không có trong by_id là bài skipped.
    results: list[CrawlResult] = []
    for arxiv_id in all_ids:
        if arxiv_id not in by_id:
            is_nf = arxiv_id in not_found and not is_done(root, arxiv_id)
            skipped = CrawlResult(
                arxiv_id=arxiv_id, status="skipped_not_found" if is_nf else "skipped"
            )
            by_id[arxiv_id] = skipped
            if on_result is not None:
                on_result(skipped, 0.0)
        results.append(by_id[arxiv_id])

    return results


def count_saved_references(root: Path) -> tuple[int, int, int]:
    """Đếm số liệu reference của toàn corpus bằng cách quét các file đã lưu.

    Dùng cho thống kê trong báo cáo (số ref trung bình mỗi bài, tỉ lệ ref có arXiv ID). Số
    này không phụ thuộc lịch sử chạy hay Resume, khác với CrawlResult chỉ mô tả MỘT lần gọi.

    Args:
        root: Thư mục gốc chứa các thư mục bài, ví dụ data/raw.

    Returns:
        (số bài đã có references.json, tổng số ref, tổng số ref có arXiv ID). Bài thiếu
        references_all.json (dữ liệu cũ) chỉ góp vào số bài và số ref có arXiv ID.
        references.json hỏng (không đọc được) bị bỏ qua hoàn toàn, kể cả khỏi số bài, để
        trung bình ref/bài không bị kéo thấp; mỗi file hỏng được ghi một warning.
    """
    n_papers = n_refs = n_arxiv = 0
    for by_arxiv_file in sorted(root.glob("*/references.json")):
        try:
            n_by_arxiv = len(read_json(by_arxiv_file))
        except (OSError, ValueError, TypeError):
            logger.warning("Bỏ qua references.json hỏng: %s", by_arxiv_file, exc_info=True)
            continue
        n_papers += 1
        n_arxiv += n_by_arxiv
        all_file = by_arxiv_file.parent / "references_all.json"
        if all_file.exists():
            try:
                n_refs += len(read_json(all_file))
            except (OSError, ValueError, TypeError):
                logger.warning("Bỏ qua references_all.json hỏng: %s", all_file, exc_info=True)
    return n_papers, n_refs, n_arxiv
