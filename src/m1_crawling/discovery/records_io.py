"""Gọi arXiv API / OAI-PMH và đọc-ghi file jsonl discovery.
"""

import argparse
import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterable
from datetime import UTC
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from src.m1_crawling.discovery.workers import API_URL, DELAY

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ MODE FULL
def iso_utc(s: str) -> str:
    """Doi ngay RFC 2822 cua Kaggle ('Sun, 1 Jun 2025 12:00:00 GMT') sang ISO 8601 UTC giong API
    ('2025-06-01T12:00:00Z') de v1_date va version_dates cung dinh dang. Loi -> giu nguyen chuoi goc."""
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return s


def api_get(params: dict[str, Any], ua: str, retries: int = 4) -> tuple[Any, int]:
    """GET arXiv API. Loi mang / HTTP != 200 -> thu lai voi backoff. Tra ve (response, so lan thu)."""
    import requests

    last = None
    for k in range(retries):
        try:
            r = requests.get(API_URL, params=params, headers={"User-Agent": ua}, timeout=60)
            if r.status_code == 200:
                return r, k + 1
            last = f"HTTP {r.status_code}"
        except requests.RequestException as ex:
            last = repr(ex)
        if k < retries - 1:
            logger.info("   ! loi request (%s), thu lai %s/%s ...", last, k + 1, retries - 1)
            time.sleep(DELAY * (2 ** (k + 1)))
    raise RuntimeError(f"API that bai sau {retries} lan thu: {last}")


def api_fetch(
    ids: list[str],
    a: argparse.Namespace,
    ua: str,
    api: dict[str, dict],
    req_log: list[dict],
    label: str,
    sink: Callable[[dict[str, dict]], None] | None = None,
) -> None:
    """Goi API theo batch, ghi vao `api` va log tung request (de kiem tra duoc).
    `sink(batch_dict)` (neu co) duoc goi SAU MOI BATCH de ghi checkpoint ra dia."""
    import feedparser

    for i in range(0, len(ids), a.batch):
        new = {}
        chunk = ids[i : i + a.batch]
        t1 = time.perf_counter()
        r, attempts = api_get({"id_list": ",".join(chunk), "max_results": len(chunk)}, ua)
        entries = feedparser.parse(r.text).entries
        for e in entries:
            m = re.search(r"arxiv\.org/abs/(.+?)v(\d+)$", e.id)
            if m:
                new[m.group(1)] = api[m.group(1)] = {
                    "n_versions": int(m.group(2)),
                    "v1_date": e.get("published", ""),
                    "latest_version_date": e.get("updated", ""),
                    "title": " ".join(e.get("title", "").split()),
                    "authors": [x.name for x in e.get("authors", []) if "name" in x],
                    "venue": " ".join(e["arxiv_journal_ref"].split())
                    if e.get("arxiv_journal_ref")
                    else None,
                }
        if sink and new:
            sink(new)
        req_log.append(
            {
                "pass": label,
                "ids": len(chunk),
                "attempts": attempts,
                "entries": len(entries),
                "seconds": round(time.perf_counter() - t1, 3),
            }
        )
        logger.info(
            "   [%s] %s/%s ID (%ss)",
            label,
            min(i + a.batch, len(ids)),
            len(ids),
            req_log[-1]["seconds"],
        )
        if i + a.batch < len(ids):
            time.sleep(DELAY)


def load_jsonl(path: str | Path) -> dict[str, dict]:
    """Doc jsonl -> {arxiv_id: row}. Dong hong (vd dong cuoi bi cat khi crash) bi bo qua."""
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                rows[r["arxiv_id"]] = r
            except (json.JSONDecodeError, KeyError):
                continue
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    """Ghi atomically (tmp -> replace)."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------ MODE PATCH
def oai_version_dates(sk: Any, aid: str, retries: int = 3) -> dict[str, str]:
    """OAI GetRecord (arXivRaw) -> {'v1': ISO8601 UTC, 'v2': ...} theo dung thu tu version.
    Loi mang/parse -> thu lai toi da `retries` lan, het luot thi nem Exception."""
    import xml.etree.ElementTree as ET

    ns = "{http://arxiv.org/OAI/arXivRaw/}"
    last = None
    for k in range(retries):
        try:
            rec = sk.GetRecord(identifier=f"oai:arXiv.org:{aid}", metadataPrefix="arXivRaw")
            root = ET.fromstring(rec.raw)
            out = {}
            for v in root.iter(f"{ns}version"):
                d = v.find(f"{ns}date")
                if d is None or not d.text:
                    raise ValueError("version khong co <date>")
                out[v.get("version")] = iso_utc(d.text.strip())
            if not out:
                raise ValueError("khong co <version>")
            return out
        except Exception as ex:  # noqa: BLE001 - thử lại mọi lỗi mạng/XML, hết lượt thì raise RuntimeError
            last = ex
            time.sleep(DELAY * (k + 1))
    raise RuntimeError(f"OAI GetRecord {aid} that bai sau {retries} lan: {last}")
