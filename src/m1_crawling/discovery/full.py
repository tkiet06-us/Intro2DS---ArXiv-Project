"""Chế độ ``full``: quét Kaggle lấy ngày version, gọi API lấy ``n_versions``, ghi jsonl có resume.
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from typing import Any

from src.m1_crawling.discovery.ids import build_ids, iter_kaggle_rows
from src.m1_crawling.discovery.records_io import (
    api_fetch,
    iso_utc,
    load_jsonl,
    write_jsonl,
)
from src.m1_crawling.discovery.stats import env_info, sha256_file, stats
from src.m1_crawling.discovery.workers import DELAY, load_psutil, peak_ram_mb, rss_mb

logger = logging.getLogger(__name__)


def run_full(a: argparse.Namespace) -> None:
    """Chế độ full: quét Kaggle lấy ngày version, gọi API lấy n_versions, ghi jsonl (có resume)."""
    ranges = a.ranges
    logger.info("--- CHAY DISCOVERY TOAN DAI (%s dai) ---", len(ranges))
    for s_, e_ in ranges:
        logger.info("   %s -> %s", s_, e_)
    ua = f"DS-Project-HCMUS-arXiv-crawler/0.1 (student project; contact: {a.contact})"
    env = env_info(a)
    warnings = []
    if load_psutil() is None:
        warnings.append(
            "Chua cai psutil: khong do duoc RAM (pip install psutil). Tren Windows RAM dinh can psutil."
        )
    ram = {"baseline_mb": rss_mb()}  # RAM nen (khong con import pandas)
    t_all = time.perf_counter()

    # ---- 1) quet Kaggle MOT LAN: ngay tung version
    logger.info("1. Quet Kaggle de lay ngay tung version...")
    t = time.perf_counter()
    kaggle = {}  # id -> {"v1": iso, "v2": iso, ...}
    # Doc tung dong + loc bang chuoi truoc khi json.loads: RAM khong phu thuoc kich thuoc snapshot
    # (truoc day pandas doc tung chunk 200.000 dong => dinh ~3,3 GB). Loc TAT CA cac dai trong 1 lan quet.
    for aid, vs in iter_kaggle_rows(a.kaggle_json, ranges):
        kaggle[aid] = (
            {v["version"]: iso_utc(v["created"]) for v in vs} if isinstance(vs, list) else {}
        )
    t_kaggle = time.perf_counter() - t
    ram["peak_after_kaggle_scan_mb"] = peak_ram_mb()
    kgb = os.path.getsize(a.kaggle_json) / 1e6
    logger.info(
        "   Tim thay %s bai trong snapshot (%.1fs, doc %.0f MB/s, RAM dinh %s MB).",
        len(kaggle),
        t_kaggle,
        kgb / t_kaggle,
        ram["peak_after_kaggle_scan_mb"],
    )

    # ---- tap ID can hoi API
    ids, missing_kaggle, from_snapshot = build_ids(ranges, kaggle)
    if from_snapshot:
        warnings.append(
            f"{len(from_snapshot)} dai di qua nhieu thang: tap ID lay tu snapshot Kaggle "
            f"(khong sinh duoc tu 2 dau mut): {from_snapshot}"
        )
    if len(ids) != a.total_ids:
        warnings.append(f"Co {len(ids)} ID trong cac dai nhung --total-ids = {a.total_ids}.")
    if missing_kaggle:
        warnings.append(f"{len(missing_kaggle)} ID khong co trong snapshot Kaggle (van hoi API).")

    # ---- CHECKPOINT: doc ket qua cu (neu co), bo qua ID da xong
    out_dir = os.path.dirname(a.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if a.fresh and os.path.exists(a.out):
        os.remove(a.out)
    prev = load_jsonl(a.out)
    for r in prev.values():
        if not isinstance(r.get("authors"), list) or "venue" not in r:
            sys.exit(
                f"{a.out} la file cu (authors khong phai list / thieu venue). "
                "Dung --fresh hoac doi --out de chay lai tu dau."
            )
    resumed = [i for i in ids if i in prev]
    outside = len(prev) - len(resumed)
    if outside:
        warnings.append(
            f"{a.out} co {outside} ID nam ngoai cac dai hien tai: bi loai khoi file ket qua."
        )
    todo = [i for i in ids if i not in prev]
    # ghi lai file sach (bo dong hong/ngoai dai) truoc khi noi tiep
    write_jsonl(a.out, [prev[i] for i in resumed])
    if resumed:
        logger.info(
            "   RESUME: da co %s/%s ID trong %s, con %s ID can hoi API.",
            len(resumed),
            len(ids),
            a.out,
            len(todo),
        )

    def make_row(aid: str, ai: dict[str, Any]) -> dict[str, Any]:
        vd = kaggle.get(aid, {})
        return {
            "arxiv_id": aid,
            "n_versions": ai["n_versions"],
            "v1_date": ai["v1_date"],
            "latest_version_date": ai["latest_version_date"],
            "version_dates": vd,
            "title": ai["title"],
            "authors": ai["authors"],
            "venue": ai["venue"],
        }

    # ---- 2) goi API (batch), ghi noi tiep vao jsonl sau MOI batch
    n_req_expected = math.ceil(len(todo) / a.batch)
    logger.info(
        "2. Goi arXiv API: %s ID, batch %s => %s request...", len(todo), a.batch, n_req_expected
    )
    t = time.perf_counter()
    api, req_log = {}, []
    fout = open(a.out, "a", encoding="utf-8")  # noqa: SIM115 - đóng trong khối finally bên dưới

    def sink(batch: dict[str, dict]) -> None:
        for aid, ai in batch.items():
            fout.write(json.dumps(make_row(aid, ai), ensure_ascii=False) + "\n")
        fout.flush()
        os.fsync(fout.fileno())

    try:
        if todo:
            api_fetch(todo, a, ua, api, req_log, "lan 1", sink)
            missing = [i for i in todo if i not in api]
            if missing:
                logger.info("   %s ID chua co ket qua, hoi lai 1 lan...", len(missing))
                time.sleep(DELAY)
                api_fetch(missing, a, ua, api, req_log, "hoi lai", sink)
    except RuntimeError as ex:
        fout.close()
        sys.exit(
            f"\nDUNG GIUA CHUNG: {ex}\nTien do da luu trong {a.out}. Chay lai CUNG LENH de tiep tuc."
        )
    finally:
        fout.close()
    t_api = time.perf_counter() - t

    # ---- 3) gop + doi chieu API vs Kaggle (API la chuan) + ghi file cuoi (sap xep, khong trung)
    logger.info("3. Gop va ghi ket qua cuoi ra %s ...", a.out)
    t = time.perf_counter()
    rows = load_jsonl(a.out)
    missing_api = [i for i in ids if i not in rows]
    if missing_api:
        warnings.append(
            f"{len(missing_api)} ID khong co tren API (bo qua, khong ghi vao jsonl): {missing_api[:10]}..."
        )
    mismatch, v1_mismatch = [], []
    final = []
    for aid in ids:
        r = rows.get(aid)
        if not r:
            continue
        vd = r["version_dates"]
        if aid in kaggle and len(vd) != r["n_versions"]:
            mismatch.append({"id": aid, "api": r["n_versions"], "kaggle": len(vd)})
        if "v1" in vd and vd["v1"] != r["v1_date"]:
            v1_mismatch.append(aid)
        final.append(r)
    write_jsonl(a.out, final)
    written = len(final)
    t_write = time.perf_counter() - t
    t_total = (
        time.perf_counter() - t_all
    )  # wall time end-to-end (chua gom thoi gian TAI file Kaggle)
    ram["peak_final_mb"] = peak_ram_mb()  # RAM dinh toan tien trinh (max qua ca 3 giai doan)
    ram["chunksize"] = a.chunksize
    ram["limit_mb"] = a.ram_limit_mb
    if ram["peak_final_mb"] and ram["peak_final_mb"] > a.ram_limit_mb:
        warnings.append(
            f"RAM dinh {ram['peak_final_mb']} MB vuot nguong {a.ram_limit_mb:.0f} MB, can giam --chunksize."
        )
    speed = {
        "kaggle_read_mb_per_s": round(kgb / t_kaggle, 1),
        "kaggle_rows_in_range_per_s": round(len(kaggle) / t_kaggle, 1),
        "api_ids_per_s": round(len(api) / t_api, 2) if t_api else None,
        "api_mean_request_s": round(sum(r["seconds"] for r in req_log) / len(req_log), 3)
        if req_log
        else None,
        "delay_between_requests_s": DELAY,
    }

    # ---- bao cao (kiem tra duoc): ghi ra file de dua vao docs/discovery_report.md
    dl = a.download_seconds
    cfg = vars(a).copy()
    cfg["contact"] = "<email>"
    if a.hash_kaggle and "kaggle_file" in env:
        env["kaggle_file"]["sha256"] = sha256_file(a.kaggle_json)
    result = {
        "mode": "full",
        "config": cfg,
        "ranges": ranges,
        "environment": env,
        "timing_s": {
            "kaggle_scan": round(t_kaggle, 2),
            "api_total": round(t_api, 2),
            "write": round(t_write, 2),
            "total_wall_end_to_end": round(t_total, 2),
            "kaggle_download_given": dl,
            "total_incl_download": round(t_total + dl, 2) if dl else None,
        },
        "ram_mb": ram,
        "speed": speed,
        "api_requests": {
            "expected_batches": n_req_expected,
            "actual_requests": len(req_log),
            "http_attempts": sum(r["attempts"] for r in req_log),
            "seconds_stats": stats([r["seconds"] for r in req_log]),
            "log": req_log,
        },
        "counts": {
            "ids_in_range": len(ids),
            "in_kaggle": len(kaggle),
            "resumed_from_checkpoint": len(resumed),
            "fetched_this_run": len(api),
            "written": written,
            "missing_in_kaggle": len(missing_kaggle),
            "missing_in_api": len(missing_api),
        },
        "check": {
            "n_versions_mismatch_api_vs_kaggle": mismatch,
            "v1_date_mismatch_api_vs_kaggle": v1_mismatch,
        },
        "missing_in_kaggle": missing_kaggle,
        "missing_in_api": missing_api,
        "output": {"path": a.out, "sha256": sha256_file(a.out)},
        "warnings": warnings,
    }
    with open(a.report, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)

    logger.info("--- HOAN THANH ---")
    logger.info(
        "Ghi %s/%s bai ra %s (resume: %s, hoi API lan nay: %s)",
        written,
        len(ids),
        a.out,
        len(resumed),
        len(api),
    )
    logger.info(
        "Thoi gian: Kaggle %.1fs | API %.1fs (%s request) | ghi %.1fs",
        t_kaggle,
        t_api,
        len(req_log),
        t_write,
    )
    logger.info(
        "%s",
        f"TONG wall time end-to-end: {t_total:.1f} s (~{t_total / 60:.2f} phut), chua tinh thoi gian tai file Kaggle"
        + (f"; gom tai: {t_total + dl:.0f} s" if dl else ""),
    )
    logger.info(
        "RAM: nen %s MB -> dinh %s MB (chunksize %s, nguong %.0f MB)",
        ram["baseline_mb"],
        ram["peak_final_mb"],
        a.chunksize,
        a.ram_limit_mb,
    )
    logger.info(
        "Toc do: Kaggle %s MB/s | API %s ID/s (TB %ss/request + nghi %ss)",
        speed["kaggle_read_mb_per_s"],
        speed["api_ids_per_s"],
        speed["api_mean_request_s"],
        DELAY,
    )
    logger.info(
        "Doi chieu n_versions API vs Kaggle: %s ID lech (lay API lam chuan) %s",
        len(mismatch),
        [m["id"] for m in mismatch[:10]],
    )
    logger.info("Doi chieu ngay v1 API vs Kaggle: %s ID lech", len(v1_mismatch))
    for w in warnings:
        logger.warning("CANH BAO: %s", w)
    logger.info("Bao cao do (kiem tra duoc): %s", a.report)
