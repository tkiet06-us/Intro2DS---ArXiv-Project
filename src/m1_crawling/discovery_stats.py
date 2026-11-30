"""Thống kê mô tả và thông tin môi trường phục vụ báo cáo benchmark discovery.
"""

import argparse
import hashlib
import math
import os
import platform
import statistics as st
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.m1_crawling.discovery_workers import DELAY

LIBS = ["pandas", "sickle", "psutil", "requests", "feedparser", "kaggle"]

# gia tri t hai phia 95% theo bac tu do (df = n - 1); df > 30 dung 1.96
T95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


# ------------------------------------------------------------------ thong ke
def fmt(x: float | None, d: int = 2) -> str:
    """Định dạng số thực, "n/a" khi thiếu."""
    return "n/a" if x is None else f"{x:.{d}f}"


def tcrit(df: int) -> float:
    """Giá trị t hai phía 95% theo bậc tự do."""
    return T95.get(df, 1.96)


def stats(v: list[float | None]) -> dict[str, Any] | None:
    """Thống kê mô tả (mean, median, std, min, max, KTC 95%); None nếu không có mẫu."""
    v = [x for x in v if x is not None]
    if not v:
        return None
    n = len(v)
    sd = st.stdev(v) if n > 1 else 0.0
    ci = tcrit(n - 1) * sd / math.sqrt(n) if n > 1 else None
    return {
        "mean": st.mean(v),
        "median": st.median(v),
        "std": sd,
        "min": min(v),
        "max": max(v),
        "n": n,
        "ci95": ci,
    }


def est_block(
    total_req: int, q: dict[str, Any], extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Ước lượng thời gian cho toàn bộ ID từ thống kê của mẫu request."""
    d = {
        "requests": total_req,
        "n_samples": q["n"],
        "mean": total_req * (q["mean"] + DELAY),
        "low": total_req * (q["min"] + DELAY),
        "high": total_req * (q["max"] + DELAY),
    }
    if q["ci95"] is not None:
        d["ci_low"] = total_req * (max(q["mean"] - q["ci95"], 0.0) + DELAY)
        d["ci_high"] = total_req * (q["mean"] + q["ci95"] + DELAY)
    if extra:
        d.update(extra)
    return d


# ------------------------------------------------------------------ thong tin tai lap
def lib_versions() -> dict[str, str | None]:
    """Phiên bản các thư viện dùng trong benchmark (phục vụ tái lập)."""
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for n in LIBS:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = None
    return out


def git_commit() -> str | None:
    """Mã commit ngắn của repo (phục vụ tái lập); None nếu không lấy được."""
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            timeout=5,
        )
        return (r.stdout.strip() or None) if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def sha256_file(path: str | Path, block: int = 8 * 1024 * 1024) -> str:
    """SHA-256 của file, đọc theo khối để không nạp cả file vào RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def masked_argv() -> list[str]:
    """argv đã che email để ghi vào báo cáo."""
    out, skip = [], False
    for tok in sys.argv[1:]:
        if skip:
            out.append("<email>")
            skip = False
        elif tok == "--contact":
            out.append(tok)
            skip = True
        else:
            out.append(tok)
    return out


def env_info(a: argparse.Namespace) -> dict[str, Any]:
    """Thông tin môi trường chạy (Python, nền tảng, thư viện, commit)."""
    info = {
        "run_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libs": lib_versions(),
        "git_commit": git_commit(),
        "argv": masked_argv(),
        "delay_s": DELAY,
    }
    if a.kaggle_json and os.path.exists(a.kaggle_json):
        fs = os.stat(a.kaggle_json)
        info["kaggle_file"] = {
            "name": os.path.basename(a.kaggle_json),
            "size_bytes": fs.st_size,
            "mtime_utc": datetime.fromtimestamp(fs.st_mtime, UTC).strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_version": a.kaggle_version,
            "snapshot_date": a.kaggle_snapshot_date,
            "sha256": None,
        }
    return info
