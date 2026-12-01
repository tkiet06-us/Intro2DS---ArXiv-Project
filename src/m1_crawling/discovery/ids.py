"""Đọc dải ID và dựng tập ID cần hỏi API (hỗ trợ nhiều dải, nhiều tháng).
"""

import argparse
import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ID_RE = re.compile(r"^(\d{4})\.(\d{5})$")


def parse_id(s: str) -> tuple[str, int]:
    """ID day du dang YYMM.NNNNN -> (YYMM, so thu tu trong thang)."""
    m = ID_RE.match(s)
    if not m:
        sys.exit(f"ID khong hop le: {s!r} (can ID day du dang YYMM.NNNNN, VD: 2506.00788)")
    return m.group(1), int(m.group(2))


def range_size(id_start: str, id_end: str) -> int | None:
    """So ID trong [id_start, id_end] neu cung 1 thang. Dai di qua nhieu thang -> None
    (khong biet moi thang co bao nhieu bai chi tu 2 dau mut; so ID that lay tu snapshot Kaggle)."""
    (p1, n1), (p2, n2) = parse_id(id_start), parse_id(id_end)
    if (p1, n1) > (p2, n2):
        sys.exit(f"--id_start ({id_start}) phai <= --id_end ({id_end}).")
    return n2 - n1 + 1 if p1 == p2 else None


def make_ids(id_start: str, n: int) -> list[str]:
    """Sinh `n` ID liên tiếp bắt đầu từ `id_start` (cùng tháng)."""
    prefix, start = parse_id(id_start)
    return [f"{prefix}.{i:05d}" for i in range(start, start + n)]


def load_ranges(a: argparse.Namespace) -> list[tuple[str, str]]:
    """Doc danh sach dai ID: tu file --ranges (moi dong 'start end') hoac tu --id-start/--id-end.
    Kiem tra dinh dang, thu tu, chong lan. Tra ve list[(start, end)] da sap xep."""
    if a.ranges_file:
        if not os.path.exists(a.ranges_file):
            sys.exit(f"Khong thay file dai ID: {a.ranges_file}")
        ranges = []
        with open(a.ranges_file, encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                line = line.split("#")[0].strip()
                if not line:
                    continue
                parts = line.replace(",", " ").split()
                if len(parts) != 2:
                    sys.exit(
                        f"{a.ranges_file}, dong {ln}: can dung 2 ID ('start end'), gap: {line!r}"
                    )
                ranges.append((parts[0], parts[1]))
        if not ranges:
            sys.exit(f"{a.ranges_file} khong co dai nao.")
    else:
        ranges = [(a.id_start, a.id_end)]
    for s, e in ranges:
        range_size(s, e)  # kiem tra dinh dang + start <= end
    ranges.sort()
    for (s1, e1), (s2, e2) in zip(ranges, ranges[1:], strict=False):
        if s2 <= e1:
            sys.exit(f"Hai dai chong len nhau: [{s1}, {e1}] va [{s2}, {e2}].")
    return ranges


def month_prefixes(ranges: list[tuple[str, str]]) -> list[bytes]:
    """Tien to 'YYMM.' (bytes) cua MOI thang nam trong cac dai, vd [(2506.09000, 2508.00010)]
    -> [b'2506.', b'2507.', b'2508.']. Dung de loc nhanh dong Kaggle truoc khi json.loads."""
    out = set()
    for s, e in ranges:
        (p1, _), (p2, _) = parse_id(s), parse_id(e)
        yy, mm = int(p1[:2]), int(p1[2:])
        while True:
            out.add(f"{yy:02d}{mm:02d}.".encode("ascii"))
            if f"{yy:02d}{mm:02d}" >= p2 or len(out) > 1200:
                break
            mm += 1
            if mm > 12:
                yy, mm = (yy + 1) % 100, 1
    return sorted(out)


def iter_kaggle_rows(path: str | Path, ranges: list[tuple[str, str]]) -> Iterator[tuple[str, Any]]:
    """Doc snapshot Kaggle TUNG DONG (khong nap ca file / ca chunk vao RAM nhu pandas).
    Loc nhanh bang chuoi: chi dong co chua tien to 'YYMM.' cua dai moi duoc json.loads, roi kiem
    lai chinh xac theo ID (ID cung do rong YYMM.NNNNN => so sanh chuoi dung). Sinh (id, versions)."""
    prefixes = month_prefixes(ranges)
    with open(path, "rb") as f:
        for raw in f:
            if not any(p in raw for p in prefixes):
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                continue  # dong hong/cut ngang: bo qua
            if not isinstance(row, dict) or "id" not in row:
                continue
            aid = str(row["id"])
            if any(s <= aid <= e for s, e in ranges):
                yield aid, row.get("versions")


def in_ranges(ids_s: Any, ranges: list[tuple[str, str]]) -> Any:
    """Mask pandas: ID nam trong BAT KY dai nao (ID cung do rong YYMM.NNNNN => so sanh chuoi dung)."""
    mask = None
    for s, e in ranges:
        m = (ids_s >= s) & (ids_s <= e)
        mask = m if mask is None else (mask | m)
    return mask


def build_ids(
    ranges: list[tuple[str, str]], kaggle: dict[str, Any]
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Tap ID can hoi API. Dai trong 1 thang: sinh du ID (khong phu thuoc snapshot).
    Dai qua nhieu thang: lay ID tu snapshot Kaggle. Tra ve (ids da sap xep, ID thieu trong Kaggle, cac dai lay tu snapshot)."""
    ids, missing_kaggle, from_snapshot = [], [], []
    for s, e in ranges:
        n = range_size(s, e)
        if n is not None:
            part = make_ids(s, n)
            missing_kaggle += [i for i in part if i not in kaggle]
        else:
            part = [i for i in kaggle if s <= i <= e]
            from_snapshot.append((s, e))
        ids += part
    return sorted(set(ids)), missing_kaggle, from_snapshot
