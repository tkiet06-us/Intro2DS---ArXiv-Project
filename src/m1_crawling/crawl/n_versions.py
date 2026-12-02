"""Xác định số version (``n_versions``) của từng bài: kiểm tra discovery và tra arXiv API khi thiếu.
"""

import logging
import re
import xml.etree.ElementTree as ET

from src.m1_crawling.crawl.metadata import has_n_versions
from src.m1_crawling.fetch.downloader import PoliteFetcher
from src.m1_crawling.fetch.models import FetchError

logger = logging.getLogger(__name__)


# [Review #3] Fallback tra n_versions bằng arXiv API (cũng qua PoliteFetcher: delay 3 giây).
API_URL = "https://export.arxiv.org/api/query?id_list={ids}&max_results={n}"
API_BATCH = 100  # số ID mỗi request
_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ATOM_ID = re.compile(
    r"/abs/(?P<id>.+?)v(?P<n>\d+)\s*$"
)  # <id>http://arxiv.org/abs/2506.00788v3</id>


def validate_n_versions(papers: list[dict]) -> None:
    """[Review #3] Kiểm tra MỌI dòng có ``n_versions`` hợp lệ TRƯỚC khi bắt đầu crawl.

    Raises:
        ValueError: Liệt kê (tối đa 10) ID thiếu/sai ``n_versions``.
    """
    bad = [str(row.get("arxiv_id", "?")) for row in papers if not has_n_versions(row)]
    if bad:
        raise ValueError(
            f"{len(bad)} bai thieu/sai n_versions trong discovery (se chi tai v1 va mat du lieu), "
            f"VD: {bad[:10]}"
        )


def fetch_n_versions_from_api(fetcher: "PoliteFetcher", arxiv_ids: list[str]) -> dict[str, int]:
    """[Review #3] Tra số version mới nhất của các bài qua arXiv API theo lô.

    Đi qua ``fetcher`` nên vẫn tuân thủ delay 3 giây, một kết nối, dừng khi 403. ID entry trong
    Atom feed có dạng ``.../abs/2506.00788v3``: phần ``v3`` chính là số version mới nhất.

    Args:
        fetcher: Bộ tải lịch sự.
        arxiv_ids: ID cần tra.

    Returns:
        ID -> n_versions của những bài tra được (ID không tra được thì vắng mặt).

    Raises:
        CrawlBlockedError: Khi arXiv trả HTTP 403.
    """
    found: dict[str, int] = {}
    for start in range(0, len(arxiv_ids), API_BATCH):
        batch = arxiv_ids[start : start + API_BATCH]
        url = API_URL.format(ids=",".join(batch), n=len(batch))
        try:
            fetched = fetcher.get(url)
            if fetched.status_code != 200:
                continue
            root = ET.fromstring(fetched.body)
        except (FetchError, ET.ParseError) as exc:
            logger.warning("Tra n_versions bang API that bai (lo %d): %s", start // API_BATCH, exc)
            continue
        for entry in root.iterfind(f"{_ATOM_NS}entry"):
            match = _ATOM_ID.search(entry.findtext(f"{_ATOM_NS}id") or "")
            if match:
                found[match["id"]] = int(match["n"])
    return found


def resolve_n_versions(
    papers: list[dict], fetcher: "PoliteFetcher", *, api_fallback: bool = True
) -> list[str]:
    """[Review #3] Đảm bảo mọi bài có ``n_versions``; bài thiếu thì tra API (nếu được phép).

    Cập nhật ``row["n_versions"]`` TRONG BỘ NHỚ (không sửa file discovery).

    Args:
        papers: Dòng discovery sẽ crawl.
        fetcher: Bộ tải lịch sự dùng cho API.
        api_fallback: False thì không tra API, bài thiếu sẽ làm ``validate_n_versions`` báo lỗi.

    Returns:
        Danh sách ID đã được điền ``n_versions`` từ API.

    Raises:
        ValueError: Khi sau khi tra API vẫn còn bài thiếu/sai ``n_versions``.
        CrawlBlockedError: Khi arXiv trả HTTP 403.
    """
    from_api: list[str] = []
    missing = [row for row in papers if not has_n_versions(row)]
    if missing and api_fallback:
        logger.warning("%d bai thieu n_versions, tra arXiv API", len(missing))
        found = fetch_n_versions_from_api(fetcher, [row["arxiv_id"] for row in missing])
        for row in missing:
            if row["arxiv_id"] in found:
                row["n_versions"] = found[row["arxiv_id"]]
                from_api.append(row["arxiv_id"])
    validate_n_versions(papers)
    return from_api
