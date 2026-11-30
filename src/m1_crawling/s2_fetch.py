"""Lấy, phân tích và lưu references của từng bài (hoặc theo lô) từ Semantic Scholar.
"""

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import requests

from src.common.ids import to_folder_name, validate_arxiv_id
from src.common.utils_io import append_jsonl, iter_jsonl, write_json
from src.m1_crawling.s2_client import S2Client
from src.m1_crawling.s2_models import (
    BATCH_SIZE,
    NOT_FOUND_LOG,
    S2_BATCH_FIELDS,
    S2_FIELDS,
    S2_PAGE_SIZE,
    VERSION_SUFFIX,
    CrawlResult,
    S2Error,
    S2Reference,
)
from src.schemas import Reference

logger = logging.getLogger(__name__)


def parse_reference(cited: dict[str, Any] | None) -> S2Reference | None:
    """Đổi một ``citedPaper`` của S2 thành S2Reference.

    Chịu được dữ liệu thiếu: externalIds là None, authors là None, title là None...

    Args:
        cited: Giá trị khóa ``citedPaper`` trong một phần tử ``data`` của response.

    Returns:
        S2Reference, hoặc None nếu bản ghi rỗng.
    """
    if not cited:
        return None
    # externalIds có thể là None chứ không phải {}, nên bắt buộc có "or {}".
    raw_arxiv = (cited.get("externalIds") or {}).get("ArXiv")
    arxiv_id = None
    if raw_arxiv:
        try:
            arxiv_id = validate_arxiv_id(VERSION_SUFFIX.sub("", str(raw_arxiv).strip()))
        except ValueError:
            logger.warning("ArXiv ID lạ từ S2: %r", raw_arxiv)
    authors = [a["name"] for a in (cited.get("authors") or []) if a.get("name")]
    return S2Reference(
        s2_id=cited.get("paperId"),
        arxiv_id=arxiv_id,
        title=cited.get("title"),
        authors=authors,
        publication_date=cited.get("publicationDate"),
        year=cited.get("year"),
        venue=cited.get("venue"),
    )


def _references_path(arxiv_id: str) -> str:
    # arxiv_id đã qua validate_arxiv_id nên chỉ chứa chữ, số, ".", "-", "/": giữ nguyên dấu "/"
    # của ID cũ ("hep-th/9901001"), không cần mã hóa.
    return f"/paper/arXiv:{arxiv_id}/references"


def fetch_references(arxiv_id: str, client: S2Client | None = None) -> list[S2Reference] | None:
    """Lấy mọi reference của một bài, tự đi qua các trang.

    Args:
        arxiv_id: Mã arXiv chuẩn, không có hậu tố version.
        client: Client dùng chung giữa các bài để delay được tính đúng; None thì tạo mới.

    Returns:
        Danh sách reference (có thể rỗng nếu bài không trích dẫn gì), hoặc None nếu S2 không
        có bài này. Hai trường hợp phải phân biệt khi thống kê "tỉ lệ crawl reference".

    Raises:
        ValueError: Khi arxiv_id sai dạng.
        S2Error: Khi S2 lỗi tạm thời quá số lần thử.
    """
    validate_arxiv_id(arxiv_id)
    client = client or S2Client()
    refs: list[S2Reference] = []
    offset = 0
    while True:
        page = client.get_json(
            _references_path(arxiv_id),
            {"fields": S2_FIELDS, "limit": S2_PAGE_SIZE, "offset": offset},
        )
        if page is None:
            return None
        for item in page.get("data") or []:
            ref = parse_reference(item.get("citedPaper"))
            if ref is not None:
                refs.append(ref)
        next_offset = page.get("next")
        # Hết trang khi không còn "next"; kiểm tra thêm next > offset để không lặp vô hạn.
        if next_offset is None or next_offset <= offset:
            return refs
        offset = next_offset


def fetch_references_batch(
    arxiv_ids: list[str],
    client: S2Client | None = None,
) -> dict[str, list[S2Reference] | None]:
    """Lấy references của nhiều bài trong một lần gọi POST /paper/batch.

    Hiệu quả hơn gọi đơn lẻ vì gom tối đa 500 ID vào một request.
    Nếu một bài trả về đúng S2_PAGE_SIZE refs (có thể bị cắt do giới hạn trang),
    sẽ fallback sang fetch_references (GET với pagination) cho bài đó.

    Args:
        arxiv_ids: Danh sách mã arXiv chuẩn, không có hậu tố version. Mỗi ID đã được
            validate trước khi gọi hàm này.
        client: Client dùng chung; None thì tạo mới.

    Returns:
        Dict ánh xạ arxiv_id -> list[S2Reference] (bài có mặt, kể cả khi không có ref)
        hoặc None (S2 không có bài).

    Raises:
        S2Error: Khi S2 lỗi tạm thời quá số lần thử.
    """
    client = client or S2Client()
    result: dict[str, list[S2Reference] | None] = {}

    # Chia thành các nhóm BATCH_SIZE, gọi POST mỗi nhóm.
    for chunk_start in range(0, len(arxiv_ids), BATCH_SIZE):
        chunk = arxiv_ids[chunk_start : chunk_start + BATCH_SIZE]
        s2_ids = [f"ARXIV:{aid}" for aid in chunk]
        batch_resp = client.post_json(
            "/paper/batch",
            {"fields": S2_BATCH_FIELDS},
            {"ids": s2_ids},
        )
        if batch_resp is None:
            # Toàn batch 404 (cực hiếm): đánh dấu not_found cho tất cả.
            for aid in chunk:
                result[aid] = None
            continue

        # Raise để caller đánh failed cả chunk và retry lần sau, thay vì lưu data có thể sai.
        if len(batch_resp) != len(chunk):
            raise S2Error(f"Batch trả {len(batch_resp)} phần tử, mong đợi {len(chunk)}")

        for arxiv_id, item in zip(chunk, batch_resp, strict=False):
            if item is None:
                # S2 không có bài này.
                result[arxiv_id] = None
                continue

            raw_refs: list[dict[str, Any]] = item.get("references") or []
            refs = [r for raw in raw_refs if (r := parse_reference(raw)) is not None]

            # Nếu trả về đúng S2_PAGE_SIZE refs thì rất có thể bị cắt trang.
            # Fallback sang GET /references có pagination đầy đủ để không mất dữ liệu.
            if len(raw_refs) >= S2_PAGE_SIZE:
                logger.info(
                    "Bài %s có >= %d refs trong batch, fallback sang GET /references",
                    arxiv_id,
                    S2_PAGE_SIZE,
                )
                try:
                    full = fetch_references(arxiv_id, client)
                except (S2Error, requests.RequestException):
                    # Bỏ qua bài fallback lỗi để crawl_references_batch đánh failed
                    # riêng bài đó, các bài khác trong batch vẫn được xử lý bình thường.
                    # Lần chạy Resume sau sẽ thử lại bài này từ đầu.
                    logger.exception("Fallback GET thất bại cho %s", arxiv_id)
                    continue
                # full is None: S2 bất ngờ báo không có bài dù batch vừa trả refs.
                # Giữ refs từ batch (đã có data thật) thay vì overwrite thành [].
                if full is not None:
                    refs = full

            result[arxiv_id] = refs

    return result


def to_references_json(arxiv_id: str, refs: list[S2Reference]) -> dict[str, dict[str, Any]]:
    """Dựng nội dung references.json: chỉ ref có arXiv ID, key dạng "yymm-id".

    Args:
        arxiv_id: Bài đang trích dẫn.
        refs: Mọi reference đã crawl của bài đó.

    Returns:
        Dict key -> {ref_title, ref_authors, ref_submission_date, ref_s2_id}. Ref trùng
        arXiv ID thì bản sau ghi đè bản trước.
    """
    result: dict[str, dict[str, Any]] = {}
    for ref in refs:
        if ref.arxiv_id is None:
            continue
        # Đi qua model Reference để định dạng luôn khớp schema chung của dự án.
        row = Reference(
            arxiv_id=arxiv_id,
            ref_arxiv_id=ref.arxiv_id,
            ref_title=ref.title,
            ref_authors=ref.authors,
            ref_submission_date=ref.publication_date,
            ref_s2_id=ref.s2_id,
        )
        result[to_folder_name(ref.arxiv_id)] = row.model_dump(
            mode="json", exclude={"arxiv_id", "ref_arxiv_id"}
        )
    return result


def crawl_references(
    arxiv_id: str,
    paper_dir: Path,
    client: S2Client | None = None,
    resume: bool = True,
) -> CrawlResult:
    """Lấy reference của một bài và ghi references_all.json cùng references.json.

    Args:
        arxiv_id: Mã arXiv chuẩn của bài.
        paper_dir: Thư mục của bài (do crawler quyết định), ví dụ data/raw/2310-12345.
        client: Client dùng chung giữa các bài.
        resume: True thì bỏ qua bài đã có references.json (Checkpoint/Resume).

    Returns:
        CrawlResult cho biết bài đã xong, bị bỏ qua hay S2 không có.
        Nếu muốn thống kê toàn corpus (kể cả bài đã xong từ các lần chạy trước), hãy dùng count_saved_references.
    """
    target = paper_dir / "references.json"
    if resume and target.exists():
        return CrawlResult(arxiv_id=arxiv_id, status="skipped")
    refs = fetch_references(arxiv_id, client)
    if refs is None:
        # Không ghi gì: lần chạy sau sẽ thử lại (tốn một request) thay vì coi như đã xong.
        logger.warning("S2 không có bài %s", arxiv_id)
        return CrawlResult(arxiv_id=arxiv_id, status="not_found")
    by_arxiv = to_references_json(arxiv_id, refs)
    paper_dir.mkdir(parents=True, exist_ok=True)
    write_json(paper_dir / "references_all.json", [ref.model_dump(mode="json") for ref in refs])
    # Ghi references.json SAU CÙNG: file này tồn tại nghĩa là bài đã xong hoàn toàn.
    write_json(target, by_arxiv)
    logger.info("Xong reference %s: %d ref, %d có arXiv ID", arxiv_id, len(refs), len(by_arxiv))
    return CrawlResult(
        arxiv_id=arxiv_id, status="done", n_refs=len(refs), n_refs_co_arxiv_id=len(by_arxiv)
    )


def load_not_found(root: Path) -> set[str]:
    """Đọc tập arxiv_id mà S2 đã báo không có (từ NOT_FOUND_LOG ở ``root``).

    Args:
        root: Thư mục gốc chứa các thư mục bài.

    Returns:
        Tập arxiv_id; rỗng nếu chưa có file.
    """
    return {r["arxiv_id"] for r in iter_jsonl(root / NOT_FOUND_LOG) if "arxiv_id" in r}


def mark_not_found(root: Path, arxiv_id: str, known: set[str]) -> None:
    """Ghi nhớ bài not_found (không ghi trùng) để các lần Resume sau bỏ qua."""
    if arxiv_id in known:
        return
    try:
        append_jsonl(root / NOT_FOUND_LOG, {"arxiv_id": arxiv_id})
        known.add(arxiv_id)
    except OSError:
        logger.exception("Không ghi được %s cho %s", NOT_FOUND_LOG, arxiv_id)


def pending_ids(arxiv_ids: Iterable[str], root: Path) -> list[str]:
    """Các bài S2 còn phải xử lý: chưa có references.json và chưa được đánh dấu not_found.

    Gồm cả bài từng ``failed`` lẫn bài chưa thử lần nào. Rỗng nghĩa là có thể bỏ qua cả stage S2.

    Args:
        arxiv_ids: Các mã arXiv cần kiểm tra.
        root: Thư mục gốc chứa các thư mục bài.

    Returns:
        Danh sách ID còn pending theo thứ tự đầu vào.
    """
    not_found = load_not_found(root)
    return [aid for aid in arxiv_ids if not is_done(root, aid, not_found)]


def is_done(root: Path, arxiv_id: str, not_found: set[str] | None = None) -> bool:
    """Kiểm tra bài đã xử lý xong chưa (dùng cho resume).

    Args:
        root: Thư mục gốc chứa các thư mục bài (tên dạng "yymm-id").
        arxiv_id: Mã arXiv chuẩn.
        not_found: Tập bài S2 đã báo không có (từ ``load_not_found``); None thì chỉ xét file.

    Returns:
        True nếu references.json đã tồn tại hoặc bài nằm trong ``not_found``.
        False nếu file chưa có, hoặc ID sai dạng (để lọt vào pending; lúc đó
        crawl_references_batch sẽ tự log và đánh failed).
    """
    try:
        target = root / to_folder_name(arxiv_id) / "references.json"
    except ValueError:
        # ID sai dạng: coi như chưa xong để lọt vào pending. crawl_references_batch
        # sẽ log và đánh failed riêng bài đó, các bài khác vẫn chạy.
        return False
    return target.exists() or (not_found is not None and arxiv_id in not_found)
