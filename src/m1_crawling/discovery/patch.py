"""Chế độ ``patch``: vá ``version_dates`` trên file jsonl có sẵn (không quét Kaggle, không gọi lại API).
"""

import argparse
import json
import logging
import os
import sys
import time

from src.m1_crawling.discovery.records_io import (
    load_jsonl,
    oai_version_dates,
    write_jsonl,
)
from src.m1_crawling.discovery.stats import env_info, sha256_file, stats
from src.m1_crawling.discovery.workers import DELAY, OAI_URL

logger = logging.getLogger(__name__)


def run_patch(a: argparse.Namespace) -> None:
    """Va version_dates tren file jsonl CO SAN (khong quet Kaggle, khong goi lai API):
      - thieu dung 1 version (version cuoi) -> v{n} = latest_version_date (API la chuan, 0 request)
      - thieu >= 2 version -> OAI GetRecord lay ngay moi version
    Ghi lai --out (atomic). Chay lai an toan: dong da du version bi bo qua."""
    if not os.path.exists(a.out):
        sys.exit(f"Khong thay file: {a.out}")
    rows = load_jsonl(a.out)
    if not rows:
        sys.exit(f"{a.out} rong.")
    logger.info("--- VA version_dates: %s (%s bai) ---", a.out, len(rows))
    t0 = time.perf_counter()
    sha_before = sha256_file(a.out)
    free, via_oai, anomalies = [], [], []
    for aid, r in rows.items():
        n, vd = r["n_versions"], r["version_dates"]
        if len(vd) == n:
            continue
        if len(vd) == n - 1 and list(vd) == [f"v{i}" for i in range(1, n)]:
            free.append(aid)
        elif len(vd) < n - 1:
            via_oai.append(aid)
        else:
            anomalies.append(aid)  # vd nhieu hon n_versions / khoa bat thuong: khong tu dong va
    logger.info(
        "   Can va: %s bai (dien tu latest_version_date), %s bai (OAI GetRecord); bat thuong: %s",
        len(free),
        len(via_oai),
        len(anomalies),
    )
    if not (free or via_oai or anomalies):
        logger.info(
            "   Khong co bai nao can va (file da du version_dates). Khong sua file va khong ghi bao cao."
        )
        return

    for aid in free:
        r = rows[aid]
        r["version_dates"][f"v{r['n_versions']}"] = r["latest_version_date"]

    failed, oai_conflict, oai_req_s = [], [], []
    if via_oai:
        from sickle import Sickle

        ua = f"DS-Project-HCMUS-arXiv-crawler/0.1 (student project; contact: {a.contact})"
        sk = Sickle(OAI_URL, headers={"User-Agent": ua}, max_retries=3)
        for k, aid in enumerate(via_oai):
            r = rows[aid]
            n = r["n_versions"]
            t1 = time.perf_counter()
            try:
                got = oai_version_dates(sk, aid)
            except RuntimeError as ex:
                logger.info("   LOI: %s", ex)
                failed.append(aid)
                got = None
            oai_req_s.append(time.perf_counter() - t1)
            if got is not None:
                if list(got) != [f"v{i}" for i in range(1, n + 1)]:
                    logger.info(
                        "   %s: OAI tra %s khong khop n_versions=%s -> bo qua", aid, list(got), n
                    )
                    failed.append(aid)
                else:
                    # ngay Kaggle da co phai trung OAI; neu khong trung thi ghi lai, lay OAI
                    if any(got[v] != d for v, d in r["version_dates"].items()):
                        oai_conflict.append(aid)
                    if got[f"v{n}"] != r["latest_version_date"]:
                        oai_conflict.append(aid)
                    r["version_dates"] = got
                    logger.info("   [%s/%s] %s: da va %s version", k + 1, len(via_oai), aid, n)
            if k < len(via_oai) - 1:
                time.sleep(DELAY)

    write_jsonl(a.out, list(rows.values()))
    sha_after = sha256_file(a.out)
    still = [aid for aid, r in rows.items() if len(r["version_dates"]) != r["n_versions"]]
    last_ok = sum(
        1
        for r in rows.values()
        if r["version_dates"].get(f"v{r['n_versions']}") == r["latest_version_date"]
    )
    v1_ok = sum(1 for r in rows.values() if r["version_dates"].get("v1") == r["v1_date"])
    t_total = time.perf_counter() - t0
    result = {
        "mode": "patch",
        "environment": {k: v for k, v in env_info(a).items() if k != "kaggle_file"},
        "input_out": a.out,
        "rows": len(rows),
        "patched": {
            "from_latest_version_date": len(free),
            "via_oai": len(via_oai) - len([x for x in failed if x in via_oai]),
            "ids_from_latest_version_date": free,
            "ids_via_oai": [x for x in via_oai if x not in failed],
        },
        "oai_requests": {
            "n": len(oai_req_s),
            "seconds": round(sum(oai_req_s), 2),
            "seconds_stats": stats(oai_req_s) if len(oai_req_s) > 1 else None,
        },
        "failed": failed,
        "anomalies": anomalies,
        "oai_vs_kaggle_or_api_conflict": sorted(set(oai_conflict)),
        "check_after": {
            "rows_with_n_versions_dates": len(rows) - len(still),
            "rows_still_missing": still,
            "last_version_date_equals_latest_version_date": last_ok,
            "v1_equals_v1_date": v1_ok,
        },
        "timing_s": round(t_total, 2),
        "output": {"path": a.out, "sha256_before": sha_before, "sha256_after": sha_after},
    }
    with open(a.patch_report, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    logger.info("--- HOAN THANH VA ---")
    logger.info(
        "Da va: %s bai tu latest_version_date, %s bai qua OAI (%.1fs). Con thieu: %s.",
        len(free),
        len(via_oai) - len(failed),
        sum(oai_req_s),
        len(still),
    )
    logger.info(
        "Du version: %s/%s | v_n == latest_version_date: %s/%s | v1 == v1_date: %s/%s",
        len(rows) - len(still),
        len(rows),
        last_ok,
        len(rows),
        v1_ok,
        len(rows),
    )
    if oai_conflict:
        logger.warning("CANH BAO: OAI khac Kaggle/API o: %s", sorted(set(oai_conflict)))
    logger.info("SHA-256 truoc: %s\nSHA-256 sau:  %s", sha_before, sha_after)
    logger.info("Bao cao va: %s", a.patch_report)
    if failed or anomalies or still:
        sys.exit("Con bai chua va duoc (xem bao cao); chay lai cung lenh de thu lai.")
