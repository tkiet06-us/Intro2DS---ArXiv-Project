"""CLI của bước crawl M1: ``python -m src.m1_crawling.crawl.cli --id_start ... --id_end ... --contact EMAIL``.
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from src.common.utils_io import write_json
from src.m1_crawling.crawl.loop import run
from src.m1_crawling.crawl.metadata import add_coverage, select_papers
from src.m1_crawling.crawl.settings import (
    CONTACT_ENV,
    DEFAULT_DISCOVERY,
    DEFAULT_OUT,
    SUMMARY_NAME,
    CrawlAbortedError,
    CrawlerSettings,
    DiskLimitError,
)
from src.m1_crawling.fetch.models import MIN_DELAY_S, CrawlBlockedError

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Tạo bộ phân tích tham số dòng lệnh (``--id_start`` và ``--id-start`` đều dùng được)."""
    parser = argparse.ArgumentParser(
        description="Crawl nguon LaTeX (.tex/.bib) cua moi version tu export.arxiv.org."
    )

    def add(name: str, **kwargs) -> None:
        parser.add_argument(name, name.replace("_", "-"), **kwargs)

    add("--id_start", required=True, help="ID day du dau dai, VD 2506.00788")
    add("--id_end", required=True, help="ID day du cuoi dai, VD 2506.05787")
    parser.add_argument(
        "--contact",
        default=os.environ.get(CONTACT_ENV),
        help=f"Email lien he, ghi vao User-Agent (hoac dat bien moi truong {CONTACT_ENV})",
    )
    parser.add_argument("--discovery", default=DEFAULT_DISCOVERY, type=Path)
    parser.add_argument("--out", default=DEFAULT_OUT, type=Path)
    parser.add_argument("--fresh", action="store_true", help="Bo checkpoint, tai lai tu dau")
    parser.add_argument(
        "--delay", default=MIN_DELAY_S, type=float, help="Giay giua 2 request (>=3)"
    )
    parser.add_argument("--limit", default=None, type=int, help="Chi crawl N bai dau (chay thu)")
    add("--max_consecutive_errors", default=10, type=int)
    add(
        "--max_disk_gb",
        default=None,
        type=float,
        help="Dung khi thu muc output vuot nguong nay (GB). Mac dinh khong gioi han.",
    )
    parser.add_argument(
        "--config",
        default=Path("configs/config.yaml"),
        type=Path,
        help="File cau hinh (muc crawler: timeout_read, extract_workers, max_spool_gb)",
    )
    parser.add_argument(
        "--spool",
        default=None,
        type=Path,
        help="Thu muc chua goi da tai cho trich xuat (mac dinh <out>/.spool)",
    )
    add("--no_metadata", action="store_true", help="Khong ghi metadata.json")
    add(
        "--no_api_fallback",
        action="store_true",
        help="Khong tra n_versions bang arXiv API khi discovery thieu (se bao loi)",
    )
    return parser


def _printable(summary: dict, max_items: int = 20) -> dict:
    """Bản summary để IN: list/dict dài hơn ``max_items`` được rút gọn (file thì giữ đủ)."""
    return {
        key: (
            f"<{len(value)} muc, xem day du trong {SUMMARY_NAME}>"
            if isinstance(value, (list, dict)) and len(value) > max_items
            else value
        )
        for key, value in summary.items()
    }


def main(argv: list[str] | None = None) -> int:
    """Điểm vào của CLI.

    Args:
        argv: Tham số dòng lệnh (None là dùng ``sys.argv``).

    Returns:
        Mã thoát: 0 xong; 1 còn version lỗi (chạy lại để thử lại); 2 sai tham số;
        3 bị arXiv chặn (HTTP 403); 4 dừng vì quá nhiều lỗi liên tiếp; 5 đầy đĩa (--max_disk_gb).
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.delay < MIN_DELAY_S:
        sys.stderr.write(f"LOI: --delay phai >= {MIN_DELAY_S} giay (quy dinh arXiv).\n")
        return 2
    if args.max_disk_gb is not None and args.max_disk_gb <= 0:
        sys.stderr.write("LOI: --max_disk_gb phai > 0.\n")
        return 2
    if args.limit is not None and args.limit < 10:
        # select_papers lay N bai dau theo ID; cac bai lien nhau co the toan PDF-only.
        sys.stderr.write(
            f"CANH BAO: --limit {args.limit} chi lay {args.limit} bai dau theo ID, co the toan bai khong co TeX nen smoke test khong dai dien. Nen dung --limit >= 10.\n"
        )
    if not args.contact:
        sys.stderr.write(
            f"LOI: can --contact (hoac bien moi truong {CONTACT_ENV}) cho User-Agent.\n"
        )
        return 2
    if not args.discovery.exists():
        sys.stderr.write(f"LOI: khong thay file discovery: {args.discovery}\n")
        return 2
    papers = select_papers(args.discovery, args.id_start, args.id_end, args.limit)
    if not papers:
        sys.stderr.write("LOI: khong co bai nao trong dai ID da cho.\n")
        return 2
    settings = CrawlerSettings.from_config(args.config)
    fetcher = settings.make_fetcher(args.contact, args.delay)
    started = time.monotonic()
    try:
        summary = run(
            papers,
            args.out,
            fetcher,
            write_metadata=not args.no_metadata,
            max_consecutive_errors=args.max_consecutive_errors,
            resume=not args.fresh,
            api_fallback=not args.no_api_fallback,
            max_disk_gb=args.max_disk_gb,
            spool_dir=args.spool,
            extract_workers=settings.extract_workers,
            max_spool_gb=settings.max_spool_gb,
        )
    except ValueError as exc:  # [Review #3] thieu n_versions: dung truoc khi tai gi
        sys.stderr.write(f"LOI du lieu discovery: {exc}\n")
        return 2
    except CrawlBlockedError as exc:
        logger.info(
            "\nBI CHAN: %s. DUNG NGAY. Cho vai gio, kiem tra User-Agent/delay roi chay lai.", exc
        )
        return 3
    except DiskLimitError as exc:
        logger.info(
            "\nDAY DIA: %s. Don/chuyen du lieu hoac tang --max_disk_gb roi chay lai CUNG LENH.", exc
        )
        return 5
    except CrawlAbortedError as exc:
        logger.info("\nDUNG: %s. Kiem tra mang roi chay lai CUNG LENH de tiep tuc.", exc)
        return 4
    except KeyboardInterrupt:
        logger.info("\nDa dung theo yeu cau. Chay lai CUNG LENH de tiep tuc.")
        return 1
    add_coverage(summary, papers, args.id_start, args.id_end, args.limit)
    write_json(args.out / SUMMARY_NAME, summary)
    logger.info("%s", json.dumps(_printable(summary), indent=2, ensure_ascii=False))
    missing_ids = summary.get("ids_not_in_discovery")
    if missing_ids:
        logger.warning(
            "CANH BAO: %s ID trong dai khong co trong discovery (VD: %s); day du trong %s",
            len(missing_ids),
            ", ".join(missing_ids[:5]),
            SUMMARY_NAME,
        )
    logger.info(
        "Tong ket ghi o %s (lan chay nay %.0fs)",
        args.out / SUMMARY_NAME,
        time.monotonic() - started,
    )
    return int(summary["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
