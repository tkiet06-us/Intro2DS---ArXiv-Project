"""Chạy toàn bộ Milestone 1 trong một lệnh: discovery -> (crawl arXiv || S2 references) -> thống kê.

Đặt tại ``src/m1_crawling/run_m1.py``, chạy từ thư mục gốc repo::

    python -m src.m1_crawling.run_m1 --name kien --id_start 2506.00788 --id_end 2506.05787 \\
        --kaggle_json data/arxiv-metadata-oai-snapshot.json --max_disk_gb 25

Luồng chạy và chỗ được tăng tốc:

    1. Discovery (script ``discovery.py``, chạy như tiến trình con): đọc snapshot Kaggle từng dòng
       + gọi arXiv API lấy ``n_versions``, rồi vá ``version_dates``. Phải xong TRƯỚC khi crawl vì
       crawler cần ``n_versions``. Bước này chỉ vài chục phút nên không chồng lên crawl.
    2. Hai luồng chạy SONG SONG ngay sau đó:
         - luồng ``arxiv``: ``crawler.run`` tải mã nguồn từng version (nút cổ chai: >= 3 giây/request
           và một kết nối, quy định của arXiv, KHÔNG thể song song hóa trong chính luồng này).
           Gói tải thẳng xuống ``data/sources/<name>/`` (spool), một luồng nền ``extract`` giải nén
           và ghi ``v{n}/`` trong lúc luồng ``arxiv`` chờ/tải version kế tiếp;
         - luồng ``s2``: ``s2_api.run_s2_stage`` lấy references theo lô. S2 là host khác, giới hạn
           khác, và chỉ cần ``arxiv_id`` nên không phải chờ arXiv. Nhờ vậy toàn bộ thời gian S2 được
           "giấu" vào thời gian chạy của luồng arXiv thay vì cộng thêm vào.
       Mỗi request tốn max(3 giây, thời gian truyền) vì 3 giây tính từ lúc GỬI request; cộng thêm
       thời gian thử lại (CPU không đáng kể). Phần tối ưu nằm ở: không tải body của version chỉ
       có PDF, cắt kết nối treo sau ``crawler.timeout_read`` giây rồi tải tiếp bằng Range, và
       không tải lại gói đã nằm trong spool khi chạy lại.
    3. Profiler (RAM đỉnh/trung bình, đĩa, thời gian) bao trùm cả hai luồng, rồi xuất
       ``reports/summary_stats_<name>.json`` cho Jupyter Book và ``reports/profile_m1_<name>.json``.

Checkpoint/Resume: chạy lại CÙNG LỆNH sẽ bỏ qua version/bài đã xong (cả arXiv lẫn S2). Ctrl+C an toàn.

Mã thoát: 0 xong; 1 còn lỗi (chạy lại để thử lại); 2 sai tham số/dữ liệu; 3 bị arXiv chặn (403);
4 dừng vì quá nhiều lỗi liên tiếp; 5 đầy đĩa (--max_disk_gb); 6 discovery thất bại.
Thông điệp in ra màn hình cố ý viết không dấu cho console Windows.
"""

import argparse
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from src.common.utils_io import write_json
from src.m1_crawling.crawl.log import load_log_state, summarize
from src.m1_crawling.crawl.loop import run
from src.m1_crawling.crawl.metadata import add_coverage, select_papers
from src.m1_crawling.crawl.settings import CONTACT_ENV, LOG_NAME, CrawlerSettings
from src.m1_crawling.fetch.downloader import PoliteFetcher
from src.m1_crawling.fetch.models import MIN_DELAY_S
from src.m1_crawling.pipeline.common import (
    EXIT_BAD_INPUT,
    EXIT_DISCOVERY,
    EXIT_OK,
    EXIT_PARTIAL,
    STOP_JOIN_S,
    DiscoveryFailedError,
    Paths,
    Stage,
    eta_line,
    exit_code_for,
    read_ranges,
    start_stage,
)
from src.m1_crawling.pipeline.report import (
    build_stats,
    print_report,
    write_failure_reports,
)
from src.m1_crawling.profiler import Profiler
from src.m1_crawling.s2.api import run_s2_stage
from src.m1_crawling.s2.client import S2Client
from src.m1_crawling.s2.fetch import pending_ids
from src.m1_crawling.s2.models import CrawlResult, S2Settings

logger = logging.getLogger(__name__)


DISCOVERY_MODULE = "src.m1_crawling.discovery.cli"  # chạy bằng ``python -m`` từ thư mục gốc repo


def run_discovery(args: argparse.Namespace, paths: Paths, contact: str) -> None:
    """Chạy discovery.py ``--mode full`` rồi ``--mode patch`` (in thẳng ra console).

    Raises:
        DiscoveryFailedError: Khi bước full thất bại. Bước patch lỗi chỉ cảnh báo (idempotent,
            chạy lại được, và thiếu ngày version chỉ làm ``revised_dates`` ngắn đi).
    """
    paths.reports.mkdir(parents=True, exist_ok=True)
    paths.discovery.parent.mkdir(parents=True, exist_ok=True)
    full = [
        sys.executable, "-m", DISCOVERY_MODULE, "--mode", "full", "--contact", contact,
        "--kaggle-json", str(args.kaggle_json), "--total-ids", str(args.total_ids),
        "--out", str(paths.discovery), "--report", str(paths.report("discovery_full", args.name)),
    ]  # fmt: skip
    if args.ranges:
        full += ["--ranges", str(args.ranges)]
    else:
        full += ["--id-start", args.id_start, "--id-end", args.id_end]
    if args.fresh_discovery:
        full.append("--fresh")
    logger.info("Discovery (full): %s", " ".join(full).replace(contact, "<email>"))
    if subprocess.run(full, check=False).returncode != 0:
        raise DiscoveryFailedError(
            "discovery.py --mode full that bai (chay lai cung lenh de resume)"
        )

    patch = [
        sys.executable, "-m", DISCOVERY_MODULE, "--mode", "patch", "--contact", contact,
        "--out", str(paths.discovery),
        "--patch-report", str(paths.report("discovery_patch", args.name)),
    ]  # fmt: skip
    if subprocess.run(patch, check=False).returncode != 0:
        logger.warning("discovery.py --mode patch con bai chua va duoc ngay version (xem bao cao)")


def run_pipeline(
    args: argparse.Namespace,
    contact: str,
    fetcher: PoliteFetcher | None = None,
    s2_client: S2Client | None = None,
) -> int:
    """Chạy discovery (nếu cần) rồi hai luồng arXiv và S2 song song, sau đó xuất thống kê.

    Profiler bao trùm CẢ discovery: ``discovery.py`` là tiến trình con nên RSS của nó được
    cộng vào mẫu RAM, và ``wall_seconds`` của Profiler là thời gian end-to-end cả hệ thống
    (đề yêu cầu tính tổng RAM/thời gian của toàn hệ thống khi có nhiều chương trình).

    ``fetcher`` và ``s2_client`` cho phép test truyền bản giả, không cần mạng.

    Returns:
        Mã thoát (xem docstring module).
    """
    paths = Paths.build(
        args.name, args.data_root, args.reports, getattr(args, "sources_root", None)
    )
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    paths.reports.mkdir(parents=True, exist_ok=True)
    wall_start = time.monotonic()

    stages = {"arxiv": Stage("arxiv"), "s2": Stage("s2")}
    interrupted = False
    discovery_seconds: float | None = None
    id_start, id_end = args.id_start, args.id_end
    settings = CrawlerSettings.from_config(args.config)
    stop_event = threading.Event()

    # Spool nằm ngoài out_dir nên phải khai báo riêng để "đĩa đỉnh" tính cả gói đang chờ.
    with Profiler(watch_dir=paths.out_dir, extra_dirs=[paths.spool]) as prof:
        if not args.skip_discovery:
            started = time.monotonic()
            run_discovery(args, paths, contact)
            discovery_seconds = time.monotonic() - started
            logger.info("Discovery xong sau %.0fs", discovery_seconds)
        if not paths.discovery.exists():
            sys.stderr.write(f"LOI: khong thay file discovery {paths.discovery}\n")
            return EXIT_BAD_INPUT

        if args.ranges:
            ranges = read_ranges(args.ranges)
            id_start, id_end = ranges[0][0], max(end for _, end in ranges)
        papers = select_papers(paths.discovery, id_start, id_end, args.limit)
        if not papers:
            sys.stderr.write("LOI: khong co bai nao trong dai ID.\n")
            return EXIT_BAD_INPUT
        logger.info(eta_line(papers, args.delay))

        fetcher = fetcher or settings.make_fetcher(contact, args.delay)
        if discovery_seconds is not None:
            # discovery.py (tiến trình con) vừa gọi arXiv API/OAI: request tải đầu tiên cũng
            # phải cách request cuối của nó >= delay.
            fetcher.note_external_request()
        arxiv_ids = [row["arxiv_id"] for row in papers]
        # Tự bỏ qua stage S2 khi không còn bài nào pending (đã có references.json hoặc đã được
        # đánh dấu not_found; bài failed/chưa thử vẫn là pending nên S2 vẫn chạy). --fresh_s2 thì luôn chạy.
        skip_s2 = args.skip_s2
        if not skip_s2 and not args.fresh_s2 and not pending_ids(arxiv_ids, paths.out_dir):
            logger.info("S2: khong con bai fail/pending -> tu dong skip_s2")
            skip_s2 = True
        if not skip_s2:
            s2_client = s2_client or S2Client(S2Settings.from_config(args.config))

        def on_s2_result(result: CrawlResult, seconds: float) -> None:
            # Bài skipped (đã xong ở lần chạy trước) không tốn mạng: không đưa vào trung bình.
            if not result.status.startswith("skipped"):
                prof.record_paper(
                    result.arxiv_id, seconds, result.n_refs, result.n_refs_co_arxiv_id
                )

        def crawl_arxiv() -> dict:
            return run(
                papers, paths.out_dir, fetcher,
                write_metadata=True,
                max_consecutive_errors=args.max_consecutive_errors,
                resume=not args.fresh_crawl,
                max_disk_gb=args.max_disk_gb,
                spool_dir=paths.spool,
                extract_workers=settings.extract_workers,
                max_spool_gb=settings.max_spool_gb,
                stop_event=stop_event,
            )  # fmt: skip

        def crawl_s2() -> list[CrawlResult]:
            return run_s2_stage(
                arxiv_ids, paths.out_dir, s2_client, on_result=on_s2_result,
                resume=not args.fresh_s2, batch_size=args.s2_batch,
            )  # fmt: skip

        threads = []
        if not args.skip_crawl:
            threads.append(start_stage(stages["arxiv"], crawl_arxiv))
        if not skip_s2:
            threads.append(start_stage(stages["s2"], crawl_s2))
        try:
            while any(thread.is_alive() for thread in threads):
                for thread in threads:
                    thread.join(timeout=1.0)  # timeout để Ctrl+C vẫn ngắt được
        except KeyboardInterrupt:
            interrupted = True
            logger.info(
                "\nDang dung: cho request dang chay xong va trich xuat not cac goi da tai..."
            )
            stop_event.set()  # luồng arXiv ngừng tải version mới, xử lý nốt hàng đợi rồi thoát
            for thread in threads:
                if thread.name == "arxiv":
                    thread.join(timeout=STOP_JOIN_S)
            logger.info("Da dung theo yeu cau. Chay lai CUNG LENH de tiep tuc.")

    wall = time.monotonic() - wall_start
    crawl_summary = stages["arxiv"].value
    if crawl_summary is None and (
        not args.skip_crawl or (paths.out_dir / LOG_NAME).exists()
    ):
        try:  # luồng arXiv dừng giữa chừng: dựng thống kê từ log đã ghi
            state = load_log_state(paths.out_dir / LOG_NAME)
            crawl_summary = summarize(state, papers, paths.out_dir, stages["arxiv"].seconds)
            crawl_summary["exit_code"] = EXIT_OK if args.skip_crawl else EXIT_PARTIAL
        except ValueError:
            crawl_summary = None
    if crawl_summary:
        add_coverage(crawl_summary, papers, id_start, id_end, args.limit)
        for arxiv_id, seconds in crawl_summary.get("seconds_per_paper", {}).items():
            prof.record_paper(arxiv_id, seconds)  # cộng dồn với thời gian S2 của cùng bài

    s2_results = stages["s2"].value or []
    stats = build_stats(
        args, paths, papers, crawl_summary, s2_results, prof.summary().model_dump(mode="json"),
        stages, discovery_seconds, wall, interrupted,
    )  # fmt: skip
    write_json(paths.report("summary_stats", args.name), stats)
    prof.save(paths.report("profile_m1", args.name))
    write_failure_reports(paths, args.name, s2_results)
    print_report(stats, paths, args.name)
    return EXIT_PARTIAL if interrupted else exit_code_for(stages, crawl_summary, s2_results)


def build_parser() -> argparse.ArgumentParser:
    """Bộ phân tích tham số (``--id_start`` và ``--id-start`` đều dùng được)."""
    parser = argparse.ArgumentParser(description="Chay toan bo Milestone 1 (crawl + S2 song song).")

    def add(name: str, **kwargs: Any) -> None:
        parser.add_argument(*dict.fromkeys([name, name.replace("_", "-")]), **kwargs)

    add("--name", required=True, help="Ten ban (vd kien): tao data/raw/papers_<name>/ rieng")
    add("--id_start", help="ID day du dau dai, VD 2506.00788")
    add("--id_end", help="ID day du cuoi dai, VD 2506.05787")
    add("--ranges", type=Path, help="File nhieu dai ID (thay --id_start/--id_end)")
    add(
        "--contact",
        default=None,
        help=f"Email User-Agent (hoac bien moi truong {CONTACT_ENV})",
    )
    add("--kaggle_json", type=Path, help="File snapshot Kaggle (can khi chay discovery)")
    add("--total_ids", type=int, default=5000)
    add("--config", type=Path, default=Path("configs/config.yaml"))
    add("--data_root", type=Path, default=Path("data/raw"))
    add("--reports", type=Path, default=Path("reports"))
    add("--delay", type=float, default=MIN_DELAY_S, help="Giay giua 2 request arXiv (>=3)")
    add("--limit", type=int, default=None, help="Chi crawl N bai dau (chay thu / benchmark)")
    add("--max_disk_gb", type=float, default=None, help="Dung khi thu muc output vuot nguong (GB)")
    add("--max_consecutive_errors", type=int, default=10)
    add("--s2_batch", type=int, default=100, help="So bai moi lo POST /paper/batch cua S2")
    add(
        "--sources_root",
        type=Path,
        default=None,
        help="Thu muc goc cua spool (mac dinh <data_root>/../sources => data/sources/<name>)",
    )
    add("--skip_discovery", action="store_true", help="Dung file discovery co san")
    add("--skip_crawl", action="store_true", help="Khong tai arXiv")
    add("--skip_s2", action="store_true", help="Khong goi Semantic Scholar")
    add("--fresh_discovery", action="store_true", help="Bo checkpoint discovery")
    add("--fresh_crawl", action="store_true", help="Tai lai arXiv tu dau")
    add("--fresh_s2", action="store_true", help="Lay lai references tu dau")
    return parser


def validate_args(args: argparse.Namespace, contact: str | None) -> str | None:
    """Trả thông báo lỗi tham số, hoặc None nếu hợp lệ."""
    if not (args.ranges or (args.id_start and args.id_end)):
        return "can --ranges hoac ca --id_start va --id_end"
    if not args.name or not all(c.isalnum() or c in "-_" for c in args.name):
        return "--name chi gom chu, so, '-', '_' (vd kien, bao)"
    if args.ranges and not args.ranges.exists():
        return f"--ranges: khong thay file {args.ranges}"
    if not contact:
        return f"can --contact hoac bien moi truong {CONTACT_ENV}"
    if args.delay < MIN_DELAY_S:
        return f"--delay phai >= {MIN_DELAY_S} giay (quy dinh arXiv)"
    if not args.skip_discovery and not (args.kaggle_json and args.kaggle_json.exists()):
        return "can --kaggle_json tro toi file ton tai (hoac dung --skip_discovery)"
    if args.max_disk_gb is not None and args.max_disk_gb <= 0:
        return "--max_disk_gb phai > 0"
    return None


def main(argv: list[str] | None = None) -> int:
    """Điểm vào CLI. Trả mã thoát (xem docstring module)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s [%(threadName)s] %(message)s"
    )
    try:
        from dotenv import load_dotenv  # noqa: PLC0415

        load_dotenv()  # đọc S2_API_KEY, ARXIV_CONTACT từ .env
    except ImportError:
        logger.warning("Chua cai python-dotenv: khong doc .env, phai set bien moi truong truc tiep")
    args = build_parser().parse_args(argv)
    contact = args.contact or os.environ.get(CONTACT_ENV)
    problem = validate_args(args, contact)
    if problem:
        sys.stderr.write(f"LOI: {problem}\n")
        return EXIT_BAD_INPUT
    if not args.skip_s2 and not os.environ.get("S2_API_KEY"):
        logger.warning("Chua co S2_API_KEY: S2 se bi gioi han chung va de gap 429")
    try:
        return run_pipeline(args, contact)
    except DiscoveryFailedError as exc:
        sys.stderr.write(f"LOI: {exc}\n")
        return EXIT_DISCOVERY
    except ValueError as exc:
        sys.stderr.write(f"LOI du lieu: {exc}\n")
        return EXIT_BAD_INPUT


if __name__ == "__main__":
    sys.exit(main())
