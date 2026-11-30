"""Chế độ ``benchmark``: chạy lặp từng phương pháp discovery trong tiến trình riêng, đo thời gian và RAM.
"""

import argparse
import json
import logging
import math
import shlex
import subprocess
import sys
import time

from src.m1_crawling.discovery.ids import range_size
from src.m1_crawling.discovery.stats import env_info, est_block, fmt, sha256_file, stats
from src.m1_crawling.discovery.workers import DELAY

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ MODE BENCHMARK
def orchestrate(a: argparse.Namespace) -> None:
    """Chế độ benchmark: chạy lặp từng phương pháp discovery trong tiến trình riêng."""
    methods = [m.strip() for m in a.methods.split(",")]
    passthrough = [
        "--id-start",
        a.id_start,
        "--n",
        str(a.n),
        "--oai-n",
        str(a.oai_n),
        "--id-end",
        a.id_end,
        "--batch",
        str(a.batch),
        "--contact",
        a.contact,
        "--chunksize",
        str(a.chunksize),
    ]
    if a.kaggle_json:
        passthrough += ["--kaggle-json", a.kaggle_json]
    env = env_info(a)
    warnings = []
    exp_range = range_size(a.id_start, a.id_end)
    if exp_range is None:  # dai di qua nhieu thang: khong tinh duoc tu 2 dau mut
        exp_range = a.total_ids
        warnings.append(
            f"Dai [{a.id_start}, {a.id_end}] di qua nhieu thang: lay so ID ky vong = --total-ids ({a.total_ids}), "
            "chua tu kiem duoc. Che do full se dem so ID that tu snapshot."
        )
    elif exp_range != a.total_ids:
        warnings.append(
            f"Dai ID [{a.id_start}, {a.id_end}] co {exp_range} ID nhung --total-ids = {a.total_ids}."
        )
    if a.repeats < 3:
        warnings.append(
            f"Chi lap {a.repeats} lan: std va khoang tin cay khong dang tin (nen >= 3)."
        )

    runs = {m: [] for m in methods}
    failed = {m: 0 for m in methods}
    for r in range(a.repeats):
        for m in methods:
            logger.info("[lan %s/%s] %s ...", r + 1, a.repeats, m)
            p = subprocess.run(
                [sys.executable, "-m", "src.m1_crawling.discovery.cli", "--worker", m] + passthrough,
                capture_output=True,
                text=True,
            )
            line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
            if p.returncode != 0 or line is None:
                failed[m] += 1
                logger.info("  LOI (%s): %s", m, (p.stderr or p.stdout)[-400:])
                continue
            runs[m].append(json.loads(line[7:]))
            logger.info(
                "  xong: %.2fs, peak RAM %s MB", runs[m][-1]["seconds"], runs[m][-1]["peak_mb"]
            )
            if m in ("api", "oai"):
                time.sleep(DELAY)

    if a.hash_kaggle and "kaggle_file" in env:
        logger.info("Tinh SHA-256 file Kaggle ...")
        env["kaggle_file"]["sha256"] = sha256_file(a.kaggle_json)

    exp_sample = {"api": a.n, "oai": a.oai_n, "kaggle": a.n}
    S = {}
    for m, rs in runs.items():
        if not rs:
            continue
        S[m] = {
            "seconds": stats([x["seconds"] for x in rs]),
            "peak_mb": stats([x["peak_mb"] for x in rs]),
            "baseline_mb": stats([x["baseline_mb"] for x in rs]),
            "ok_runs": len(rs),
            "failed_runs": failed[m],
            "found": [x["found_in_sample"] if m == "kaggle" else x["found"] for x in rs],
            "errors": sum(x.get("errors", 0) for x in rs),
        }
        if m == "kaggle":
            S[m]["found_range"] = [x["found_full_range"] for x in rs]
        if m in ("api", "oai"):
            S[m]["req_seconds"] = stats([s for x in rs for s in x["req_seconds"]])
            S[m]["requests_per_run"] = rs[0]["requests"]

    est = {}
    if "api" in S:
        est["api"] = est_block(math.ceil(a.total_ids / a.batch), S["api"]["req_seconds"])
    if "oai" in S:
        est["oai"] = est_block(a.total_ids, S["oai"]["req_seconds"])
    if "kaggle" in S:
        s = S["kaggle"]["seconds"]
        dl = a.download_seconds or 0.0
        est["kaggle"] = {
            "requests": 0,
            "n_samples": s["n"],
            "mean": s["mean"],
            "low": s["min"],
            "high": s["max"],
            "download": dl,
            "end_to_end": s["mean"] + dl,
        }
        if s["ci95"] is not None:
            est["kaggle"]["ci_low"] = max(s["mean"] - s["ci95"], 0.0)
            est["kaggle"]["ci_high"] = s["mean"] + s["ci95"]

    votes = {}
    for m, rs in runs.items():
        for x in rs:
            for i, v in x["versions"].items():
                votes.setdefault(i, {}).setdefault(m, set()).add(v)
    common = {i: d for i, d in votes.items() if len(d) >= 2}
    mismatch = [i for i, d in common.items() if len({v for s in d.values() for v in s}) > 1]
    unstable = [i for i, d in votes.items() if any(len(s) > 1 for s in d.values())]

    cfg = vars(a).copy()
    cfg["contact"] = "<email>"
    result = {
        "config": cfg,
        "environment": env,
        "runs": runs,
        "summary": S,
        "estimate": est,
        "compared_ids": len(common),
        "mismatch_ids": mismatch,
        "unstable_ids": unstable,
        "warnings": warnings,
    }
    names = {"api": "arXiv API", "oai": "OAI-PMH GetRecord", "kaggle": "Kaggle (quet ca dai)"}
    L = []
    L.append(f"### Ket qua do ({a.repeats} lan lap, mau {a.n} ID API/Kaggle, {a.oai_n} ID OAI)\n")
    L.append(
        "| Phuong phap | Thoi gian mau, s (mean ± std) | Median | [min, max] | RAM dinh, MB (mean ± std) | "
        "RAM nen, MB | So request | Tim thay/mau | Lan OK |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in methods:
        if m not in S:
            continue
        t, r, b = S[m]["seconds"], S[m]["peak_mb"], S[m]["baseline_mb"]
        nreq = S[m].get("requests_per_run", 0)
        fo = S[m]["found"]
        found = (
            f"{fo[0]}/{exp_sample[m]}"
            if len(set(fo)) == 1
            else f"{min(fo)}-{max(fo)}/{exp_sample[m]}"
        )
        if S[m]["errors"]:
            found += f" ({S[m]['errors']} loi)"
        L.append(
            f"| {names[m]} | {fmt(t['mean'])} ± {fmt(t['std'])} | {fmt(t['median'])} | "
            f"[{fmt(t['min'])}, {fmt(t['max'])}] | "
            f"{fmt(r['mean'] if r else None, 1)} ± {fmt(r['std'] if r else None, 1)} | "
            f"{fmt(b['mean'] if b else None, 1)} | {nreq} | {found} | "
            f"{S[m]['ok_runs']}/{S[m]['ok_runs'] + S[m]['failed_runs']} |"
        )

    L.append(f"\n### Uoc luong cho {a.total_ids} ID\n")
    L.append(
        "| Phuong phap | So request | Trung binh | KTC 95% cua trung binh | [min, max] (cuc doan) | So mau |"
    )
    L.append("|---|---|---|---|---|---|")
    for m in methods:
        if m not in est:
            continue
        e = est[m]
        extra = (
            f" (+ tai {e['download']:.0f}s = {e['end_to_end']:.0f}s end-to-end)"
            if m == "kaggle"
            else ""
        )
        ci = f"{e['ci_low']:.0f} - {e['ci_high']:.0f} s" if "ci_low" in e else "n/a"
        unit = "lan do" if m == "kaggle" else "request"
        L.append(
            f"| {names[m]} | {e['requests']} | {e['mean']:.0f} s ({e['mean'] / 60:.1f} phut){extra} | "
            f"{ci} | {e['low']:.0f} - {e['high']:.0f} s | {e['n_samples']} {unit} |"
        )
    low_n = [names[m] for m in ("api", "oai") if m in est and est[m]["n_samples"] < 10]
    if low_n:
        warnings.append(
            "Qua it mau request de uoc luong dang tin: "
            + ", ".join(low_n)
            + " (< 10 request). Khoang [min, max] va KTC rat rong; can them --n hoac --repeats."
        )

    L.append(
        f"\n### Doi chieu so version\n\nSo ID duoc doi chieu giua >= 2 nguon: {len(common)}; so ID lech: "
        f"{len(mismatch)} {mismatch if mismatch else ''}\n"
        f"\nSo ID doi version giua cac lan lap cua cung 1 nguon: {len(unstable)} {unstable if unstable else ''}"
    )

    L.append("\n### Kiem tra quy quyet dinh\n")
    if {"api", "kaggle", "oai"} <= set(est):
        combo = est["api"]["mean"] + est["kaggle"]["mean"]
        L.append(
            f"- Phuong an ket hop (API toan dai + quet Kaggle), chua tinh tai: {combo:.0f} s ({combo / 60:.1f} phut); "
            f"tinh ca tai lan dau: {combo + est['kaggle']['download']:.0f} s."
        )
        L.append(
            f"- OAI GetRecord toan dai: {est['oai']['mean']:.0f} s ({est['oai']['mean'] / 3600:.1f} gio) "
            f"=> gap {est['oai']['mean'] / combo:.1f} lan (chua tinh tai), "
            f"{est['oai']['mean'] / (combo + est['kaggle']['download']):.1f} lan (tinh ca tai)."
        )
        be = 1 - combo / est["oai"]["mean"]
        be_dl = 1 - (combo + est["kaggle"]["download"]) / est["oai"]["mean"]
        L.append(
            f"- Diem hoa von ve thoi gian cua phuong an ket hop so voi OAI don le: ti le lech ≈ {be * 100:.0f}% "
            f"(chua tinh tai), ≈ {be_dl * 100:.0f}% (tinh ca tai)."
        )
    if "kaggle" in S:
        fr = S["kaggle"]["found_range"]
        ok = all(x == exp_range for x in fr)
        L.append(
            f"- Kaggle tim thay {fr} bai trong dai (ky vong {exp_range}) => {'DAT' if ok else 'KHONG DAT, snapshot thieu bai'}."
        )
        if S["kaggle"]["peak_mb"]:
            pk = S["kaggle"]["peak_mb"]["max"]
            ok = pk <= a.ram_limit_mb
            L.append(
                f"- RAM dinh Kaggle (max cac lan) = {pk:.0f} MB; nguong rang buoc = {a.ram_limit_mb:.0f} MB "
                f"(~50% RAM Colab CPU) => {'DAT (khong phai rang buoc)' if ok else 'VUOT (la rang buoc, can giam chunksize)'}."
            )
    for m in ("api", "oai"):
        if m in S:
            full = all(x == exp_sample[m] for x in S[m]["found"])
            L.append(
                f"- {names[m]} tim thay du {exp_sample[m]} ID moi lan => {'DAT' if full else 'KHONG DAT, thieu bai hoac loi request'}."
            )
    L.append(
        f"- Nhat quan version giua cac nguon: {'DAT' if not mismatch else 'KHONG DAT, xem danh sach lech'}."
    )

    L.append("\n### Thong tin tai lap\n")
    L.append(
        f"- Chay luc (UTC): {env['run_utc']}; Python {env['python']}; {env['platform']}; git: {env['git_commit'] or 'n/a'}"
    )
    L.append("- Thu vien: " + ", ".join(f"{k} {v or 'chua cai'}" for k, v in env["libs"].items()))
    L.append(f"- Lenh: python -m src.m1_crawling.discovery.cli {' '.join(shlex.quote(x) for x in env['argv'])}")
    kf = env.get("kaggle_file")
    if kf:
        L.append(
            f"- File Kaggle: {kf['name']}, {kf['size_bytes'] / 1e9:.2f} GB, mtime (UTC) {kf['mtime_utc']}, "
            f"dataset version: {kf['dataset_version'] or 'CHUA KHAI BAO (--kaggle-version)'}, "
            f"ngay snapshot: {kf['snapshot_date'] or 'CHUA KHAI BAO (--kaggle-snapshot-date)'}, "
            f"SHA-256: {kf['sha256'] or 'chua tinh (--hash-kaggle)'}"
        )
    if warnings:
        L.append("\n### Canh bao\n")
        L += [f"- {w}" for w in warnings]
    with open("discovery_benchmark_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    md = "\n".join(L)
    with open("discovery_results.md", "w", encoding="utf-8") as f:
        f.write(md + "\n")
    logger.info("%s", "\n" + md)
