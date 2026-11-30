"""Worker benchmark cho ba phương pháp discovery (API, OAI-PMH, Kaggle), mỗi worker một tiến trình.
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from typing import Any

from src.m1_crawling.discovery.ids import iter_kaggle_rows, make_ids

logger = logging.getLogger(__name__)


DELAY = 3.0
OAI_URL = "https://oaipmh.arxiv.org/oai"
API_URL = "http://export.arxiv.org/api/query"


# ------------------------------------------------------------------ do RAM
def load_psutil() -> Any:
    try:
        import psutil

        return psutil
    except ImportError:
        return None


def rss_mb() -> float | None:
    """RAM hiện tại của tiến trình (MB); None nếu thiếu psutil."""
    ps = load_psutil()
    return round(ps.Process().memory_info().rss / 1e6, 1) if ps else None


def peak_ram_mb() -> float | None:
    """RAM dinh cua tien trinh (MB). Windows: psutil peak_wset; Linux/macOS: ru_maxrss."""
    ps = load_psutil()
    if sys.platform.startswith("win") and ps:
        mi = ps.Process().memory_info()
        return round((getattr(mi, "peak_wset", None) or mi.rss) / 1e6, 1)
    try:
        import resource

        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round((v / 1e6) if sys.platform == "darwin" else (v / 1024), 1)
    except ImportError:
        return rss_mb()


# ------------------------------------------------------------------ cac worker
def worker_api(a: argparse.Namespace, ids: list[str]) -> dict[str, Any]:
    """Worker benchmark: tra n_versions bằng arXiv API (id_list)."""
    import feedparser
    import requests

    base = rss_mb()
    ua = f"DS-Project-HCMUS-arXiv-crawler/0.1 (student project; contact: {a.contact})"
    out, req_s, nbytes = {}, [], 0
    t0 = time.perf_counter()
    for i in range(0, len(ids), a.batch):
        chunk = ids[i : i + a.batch]
        t1 = time.perf_counter()
        r = requests.get(
            API_URL,
            params={"id_list": ",".join(chunk), "max_results": len(chunk)},
            headers={"User-Agent": ua},
            timeout=60,
        )
        r.raise_for_status()
        nbytes += len(r.content)
        entries = feedparser.parse(r.text).entries
        req_s.append(time.perf_counter() - t1)
        for e in entries:
            m = re.search(r"arxiv\.org/abs/(.+?)v(\d+)$", e.id)
            if m:
                out[m.group(1)] = int(m.group(2))
        if i + a.batch < len(ids):
            time.sleep(DELAY)
    return {
        "seconds": time.perf_counter() - t0,
        "requests": len(req_s),
        "found": len(out),
        "req_seconds": req_s,
        "bytes": nbytes,
        "versions": out,
        "baseline_mb": base,
    }


def worker_oai(a: argparse.Namespace, ids: list[str]) -> dict[str, Any]:
    """Worker benchmark: tra n_versions bằng OAI-PMH GetRecord."""
    import xml.etree.ElementTree as ET

    from sickle import Sickle

    base = rss_mb()
    ua = f"DS-Project-HCMUS-arXiv-crawler/0.1 (student project; contact: {a.contact})"
    ns = "{http://arxiv.org/OAI/arXivRaw/}"
    sk = Sickle(OAI_URL, headers={"User-Agent": ua}, max_retries=3)
    out, req_s, errors = {}, [], 0
    t0 = time.perf_counter()
    for k, aid in enumerate(ids):
        t1 = time.perf_counter()
        try:
            rec = sk.GetRecord(identifier=f"oai:arXiv.org:{aid}", metadataPrefix="arXivRaw")
            root = ET.fromstring(rec.raw)
            out[aid] = len(list(root.iter(f"{ns}version")))
        except Exception:  # noqa: BLE001 - worker đếm mọi lỗi request/parse, không được dừng cả lượt đo
            errors += 1
        req_s.append(time.perf_counter() - t1)
        if k < len(ids) - 1:
            time.sleep(DELAY)
    return {
        "seconds": time.perf_counter() - t0,
        "requests": len(req_s),
        "found": len(out),
        "errors": errors,
        "req_seconds": req_s,
        "versions": out,
        "baseline_mb": base,
    }


def worker_kaggle(a: argparse.Namespace, ids: list[str]) -> dict[str, Any]:
    """Worker benchmark: tra n_versions bằng snapshot Kaggle."""
    base = rss_mb()
    wanted = set(ids)
    found, sample = 0, {}
    t0 = time.perf_counter()
    for aid, vs in iter_kaggle_rows(a.kaggle_json, [(a.id_start, a.id_end)]):
        found += 1
        if aid in wanted:
            sample[aid] = len(vs)
    return {
        "seconds": time.perf_counter() - t0,
        "found_full_range": found,
        "found_in_sample": len(sample),
        "versions": sample,
        "file_gb": round(os.path.getsize(a.kaggle_json) / 1e9, 2),
        "baseline_mb": base,
    }


WORKERS = {"api": worker_api, "oai": worker_oai, "kaggle": worker_kaggle}


def run_worker(a: argparse.Namespace) -> None:
    """Chạy một worker benchmark và in kết quả JSON ra stdout cho tiến trình cha đọc."""
    n = a.oai_n if a.worker == "oai" else a.n
    ids = make_ids(a.id_start, n)
    res = WORKERS[a.worker](a, ids)
    res["peak_mb"] = peak_ram_mb()
    sys.stdout.write("RESULT " + json.dumps(res) + "\n")
