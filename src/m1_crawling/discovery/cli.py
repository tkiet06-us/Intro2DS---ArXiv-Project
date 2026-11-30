"""
P1-00 - Benchmark 3 phuong phap Discovery (thuc nghiem lap lai, do thoi gian + RAM).
VA chay that (full mode) de thu thap metadata 5.000 bai cho crawler.

Thiet ke:
  * Moi (phuong phap, lan lap) chay trong 1 TIEN TRINH RIENG => RAM dinh khong bi lan giua cac phuong phap.
  * Lap R lan (mac dinh 3), xen ke de giam sai lech do mang troi.
  * Che do "full": quet Kaggle lay ngay version -> goi API lay so version chuan -> ghi data/raw/discovery_25k.jsonl

Cai dat:  pip install requests feedparser sickle pandas psutil
Chay benchmark: python -m src.m1_crawling.discovery.cli --mode benchmark --contact "email@example.com" ...
Chay that:      python -m src.m1_crawling.discovery.cli --mode full --ranges ranges.txt --total-ids 25000 --contact "email" --kaggle_json ...
  (hoac 1 dai: --id_start 2506.00788 --id_end 2506.05787)
ranges.txt: moi dong 1 dai "ID_dau ID_cuoi" (dong trong hoac sau dau # bi bo qua). Cac dai khong duoc chong len nhau.
Che do full co CHECKPOINT/RESUME: sau moi batch API ghi noi tiep vao --out; chay lai CUNG LENH se bo qua ID da co.
  Muon chay lai tu dau: them --fresh (hoac doi --out).
Va ngay version (SAU khi chay full, khong can Kaggle/API):
  python -m src.m1_crawling.discovery.cli --mode patch --out data/raw/discovery_25k.jsonl --contact "email"
  Bai thieu dung 1 version cuoi -> dien tu latest_version_date (0 request); bai thieu >= 2 version -> OAI GetRecord.
  Chay lai nhieu lan duoc (da va thi bo qua). Ket qua ghi vao --patch-report (mac dinh discovery_patch_result.json).
(moi co --xxx-yyy deu nhan them dang --xxx_yyy; ID la ID day du YYMM.NNNNN, dai co the di qua nhieu thang)
"""

import argparse
import logging
import os
import sys
from typing import Any

from src.m1_crawling.discovery.benchmark import orchestrate
from src.m1_crawling.discovery.full import run_full
from src.m1_crawling.discovery.ids import load_ranges
from src.m1_crawling.discovery.patch import run_patch
from src.m1_crawling.discovery.workers import load_psutil, run_worker


def main() -> None:
    """Phân tích tham số rồi chạy chế độ benchmark / full / patch."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()

    def add(*names: str, **kw: Any) -> None:
        """Moi --xxx-yyy nhan them --xxx_yyy (README dung gach duoi)."""
        al = []
        for n in names:
            al.append(n)
            if "-" in n[2:]:
                al.append("--" + n[2:].replace("-", "_"))
        ap.add_argument(*al, **kw)

    add("--mode", choices=["benchmark", "full", "patch"], default="benchmark", help="Che do chay")
    add(
        "--ranges",
        dest="ranges_file",
        default=None,
        help="(mode full) file nhieu dai ID, moi dong 'ID_dau ID_cuoi'; neu co thi bo qua --id-start/--id-end",
    )
    add(
        "--fresh",
        action="store_true",
        help="(mode full) bo checkpoint cu trong --out, chay lai tu dau",
    )
    add("--id-start", default="2506.00788", help="ID day du bat dau (VD: 2506.00788)")
    add(
        "--id-end",
        default="2506.05787",
        help="ID day du ket thuc (bao gom); co the khac thang voi --id-start",
    )
    add("--n", type=int, default=50, help="so ID mau cho API trong che do benchmark")
    add("--oai-n", type=int, default=20, help="so ID mau cho OAI GetRecord")
    add("--batch", type=int, default=50)
    add("--total-ids", type=int, default=5000)
    add("--repeats", type=int, default=3)
    add("--methods", default="api,oai,kaggle")
    add("--contact", required=True)
    add("--kaggle-json", default=None)
    add("--kaggle-version", default=None)
    add("--kaggle-snapshot-date", default=None)
    add("--hash-kaggle", action="store_true")
    add("--download-seconds", type=float, default=None)
    add(
        "--chunksize",
        type=int,
        default=200_000,
        help="(KHONG con dung: Kaggle nay doc tung dong; giu co de lenh cu khong vo)",
    )
    add("--ram-limit-mb", type=float, default=6000)
    add(
        "--out",
        default="data/raw/discovery_25k.jsonl",
        help="(mode full/patch) file jsonl ban giao cho P2-01 (crawler.py doc mac dinh file nay)",
    )
    add(
        "--report",
        default="discovery_full_result.json",
        help="(mode full) file bao cao do thoi gian/doi chieu",
    )
    add(
        "--patch-report",
        default="discovery_patch_result.json",
        help="(mode patch) file bao cao va version_dates",
    )
    add("--worker", default=None, help="(noi bo)")
    a = ap.parse_args()
    if a.ranges_file and not a.worker and a.mode != "full":
        sys.exit("--ranges chi dung cho --mode full (benchmark dung --id-start/--id-end).")
    a.ranges = load_ranges(a)  # kiem tra dinh dang, thu tu, chong lan som

    if a.worker:
        run_worker(a)
    elif a.mode == "patch":
        run_patch(a)
    elif a.mode == "full":
        if not a.kaggle_json:
            sys.exit("Che do full can cung cap --kaggle-json.")
        run_full(a)
    else:
        if "kaggle" in a.methods and not a.kaggle_json:
            sys.exit("Thieu --kaggle-json (hoac bo 'kaggle' khoi --methods).")
        if a.kaggle_json and not os.path.exists(a.kaggle_json):
            sys.exit(f"Khong thay file: {a.kaggle_json}")
        if load_psutil() is None and sys.platform.startswith("win"):
            sys.exit("Windows can psutil de do RAM dinh: pip install psutil")
        orchestrate(a)


if __name__ == "__main__":
    main()
