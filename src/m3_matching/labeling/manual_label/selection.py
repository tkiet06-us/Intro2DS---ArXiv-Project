"""Chọn bài đủ điều kiện để gán tay trong dải của từng thành viên; đọc/ghi assignment.csv."""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Sequence

from src.common.ids import from_folder_name, to_folder_name
from src.m3_matching.data.corpus import PaperRecord, load_paper
from src.m3_matching.labeling.manual_label.constants import ASSIGN_FIELDS, ROLES, logger
from src.m3_matching.labeling.manual_label.ranges import _NEW_ID_RE, IdRange, in_range


def _read_title(paper_dir: Path) -> str:
    """Tên bài từ ``metadata.json``; rỗng nếu thiếu."""
    path = paper_dir / "metadata.json"
    if not path.is_file():
        return ""
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("title") or "")
    except (json.JSONDecodeError, OSError):
        return ""


def _load(root: Path, arxiv_id: str, processed_root: Path) -> PaperRecord:
    """Đọc một bài: ``references.json`` trong ``root`` (M1), ``refs.bib`` trong ``processed_root`` (M2)."""
    return load_paper(root / to_folder_name(arxiv_id), processed_root=processed_root)


def _eligible(paper: PaperRecord, *, min_entries: int, max_entries: int,
              min_candidates: int) -> bool:
    """Bài dùng được để gán tay: ``refs.bib`` của M2, số entry và số ứng viên trong ngưỡng."""
    return (paper.entry_source == "processed"
            and min_entries <= len(paper.entries) <= max_entries
            and len(paper.candidates) >= min_candidates)


def _pick_eligible(
    dirs: Sequence[Path], processed_root: Path, need: int, *, min_entries: int, max_entries: int,
    min_candidates: int, scan: int | None,
) -> tuple[list[tuple[PaperRecord, str]], int]:
    """Duyệt ``dirs`` theo thứ tự (đã xáo), lấy ``need`` bài đủ điều kiện đầu tiên."""
    picked: list[tuple[PaperRecord, str]] = []
    n_checked = 0
    if need <= 0:
        return picked, n_checked
    for d in dirs[:scan] if scan is not None else dirs:
        n_checked += 1
        # Lọc rẻ trước: đếm ứng viên trong references.json, chưa cần parse refs.bib.
        try:
            n_cand = len(json.loads((d / "references.json").read_text(encoding="utf-8")) or {})
        except (OSError, json.JSONDecodeError):
            continue
        if n_cand < min_candidates or not (processed_root / d.name / "refs.bib").is_file():
            continue
        paper = load_paper(d, processed_root=processed_root)
        if not _eligible(paper, min_entries=min_entries, max_entries=max_entries,
                         min_candidates=min_candidates):
            continue
        picked.append((paper, _read_title(d)))
        if len(picked) == need:
            break
    return picked, n_checked


def select_papers(
    root: Path, members: Sequence[str], *, processed_root: Path, per_member: int, cross: bool,
    min_entries: int, max_entries: int, min_candidates: int, scan: int | None, seed: int,
    ranges: dict[str, IdRange] | None = None, keep: dict[str, list[str]] | None = None,
    exclude: set[str] | None = None,
) -> list[dict]:
    """Chọn ngẫu nhiên bài đủ điều kiện và chia cho từng thành viên (``per_member`` bài mỗi người).

    ``root``: thư mục bài M1; ``processed_root``: thư mục bài M2 (``refs.bib``).
    Điều kiện: có ``refs.bib``, số entry trong [min_entries, max_entries], pool >= ``min_candidates``.
    ``ranges``: chỉ lấy trong dải ID của mỗi người; ``cross``: thêm 1 bài chéo (bài đầu của người kế);
    ``keep``: bài đã giao trước đó còn đạt điều kiện thì được giữ.
    """
    # Chỉ đọc TÊN thư mục một lần (không stat từng bài), lọc theo dải bằng tên, xáo ngẫu nhiên;
    # file của bài chỉ được mở khi tới lượt xét trong _pick_eligible (dừng ngay khi đủ bài).
    rng = random.Random(seed)
    dirs = [root / name for name in sorted(os.listdir(root)) if _NEW_ID_RE.fullmatch(name.replace("-", "."))]
    rng.shuffle(dirs)
    k = per_member
    crit = dict(min_entries=min_entries, max_entries=max_entries, min_candidates=min_candidates)
    keep = keep or {}
    if ranges:
        missing = [m for m in members if m not in ranges]
        if missing:
            raise SystemExit(f"Chưa khai báo dải ID cho {missing} trong config (m3_labeling.members)")

    # Một bài không giao cho hai người; bài đã gán TỰ ĐỘNG (exclude) không được gán tay.
    taken: set[str] = set(exclude or ())
    by_member: dict[str, list[tuple[PaperRecord, str]]] = {}
    for m in members:
        kept: list[tuple[PaperRecord, str]] = []
        for aid in keep.get(m, []):
            d = root / to_folder_name(aid)
            if aid in taken or len(kept) == k or not (processed_root / d.name / "refs.bib").is_file():
                continue
            if ranges and not in_range(aid, ranges[m]):
                continue
            paper = load_paper(d, processed_root=processed_root)
            if _eligible(paper, **crit):
                kept.append((paper, _read_title(d)))
                taken.add(aid)
        pool = [d for d in dirs if from_folder_name(d.name) not in taken
                and (not ranges or in_range(from_folder_name(d.name), ranges[m]))]
        new, n_checked = _pick_eligible(pool, processed_root, k - len(kept), scan=scan, **crit)
        taken.update(p.arxiv_id for p, _ in new)
        logger.info("%-8s giữ %d bài cũ, chọn mới %d (đã mở %d/%d bài trong dải)",
                    m, len(kept), len(new), n_checked, len(pool))
        if len(kept) + len(new) < k:
            raise SystemExit(f"{m}: chỉ có {len(kept) + len(new)} bài đủ điều kiện (cần {k})")
        by_member[m] = kept + new

    rows: list[dict] = []
    first_main: dict[str, dict] = {}
    for member in members:
        for paper, title in by_member[member]:
            row = {"arxiv_id": paper.arxiv_id, "member": member,
                   "role": "main",
                   "n_entries": len(paper.entries), "n_candidates": len(paper.candidates),
                   "title": title}
            rows.append(row)
            first_main.setdefault(member, row)
    if cross and len(members) > 1:
        for i, member in enumerate(members):
            src = first_main[members[(i + 1) % len(members)]]
            rows.append({**src, "member": member, "role": "cross"})
    return rows


def write_assignment(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel đọc đúng dấu
        writer = csv.DictWriter(f, fieldnames=ASSIGN_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_assignment(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["role"] not in ROLES:
            raise SystemExit(f"assignment: role '{r['role']}' không hợp lệ ({r['arxiv_id']})")
    return rows
