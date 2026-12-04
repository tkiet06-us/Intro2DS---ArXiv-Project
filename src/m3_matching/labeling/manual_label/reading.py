"""Đọc và kiểm tra phiếu đã điền; đo đồng thuận giữa hai người gán (Cohen's kappa)."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from openpyxl import load_workbook

from src.common.ids import from_folder_name
from src.m3_matching.data.corpus import PaperRecord
from src.m3_matching.data.labels import MATCHED, NO_MATCH
from src.m3_matching.labeling.manual_label.constants import (
    ARXIV_RE,
    MIN_PAIRS_PER_PAPER,
    SHEET_LABEL,
)
from src.m3_matching.labeling.manual_label.selection import _load
from src.m3_matching.labeling.manual_label.worksheet import find_sheet


@dataclass
class SheetResult:
    """Kết quả đọc một phiếu: các cặp khớp (= nhãn), số dòng NONE/trống, và lỗi."""

    arxiv_id: str
    member: str
    role: str
    labels: list[dict] = field(default_factory=list)  # CHỈ các cặp khớp (label_status matched)
    # Mọi record sẽ ghi ra file nhãn, theo thứ tự dòng của phiếu: matched + no_match_confirmed.
    records: list[dict] = field(default_factory=list)
    answers: dict[str, str | None] = field(default_factory=dict)  # key -> ID | None (NONE)
    n_rows: int = 0
    n_none: int = 0
    n_blank: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_answer(text: str) -> tuple[str, str | None]:
    """Đổi giá trị ô ``answer`` thành (loại, arXiv ID)."""
    t = (text or "").strip()
    t = re.sub(r"^\[[^\]]*\]\s*", "", t)  # copy nguyên từ cột gợi ý: bỏ "[0.97] " / "[ID trùng] "
    if not t:
        return "blank", None
    head = t.split("|", 1)[0].strip()
    # SKIP: phiếu tạo trước 29/11 còn lựa chọn này; nay coi như NONE (mỗi người tự quyết).
    if head.upper() in ("NONE", "SKIP"):
        return "none", None
    head = re.sub(r"^arxiv:\s*", "", head, flags=re.I)
    head = re.sub(r"v\d+$", "", head)  # bỏ hậu tố version: 2309.17219v2
    if re.fullmatch(r"\d{4}-\d{4,5}", head):  # dạng tên thư mục
        head = from_folder_name(head)
    m = ARXIV_RE.fullmatch(head)
    return ("id", m.group(1)) if m else ("bad", None)


def read_sheet(path: Path, paper: PaperRecord, member: str, role: str) -> SheetResult:
    """Đọc và kiểm tra một phiếu so với dữ liệu hiện tại của bài."""
    res = SheetResult(arxiv_id=paper.arxiv_id, member=member, role=role)
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
        ws = wb[SHEET_LABEL]
    except Exception as exc:  # file hỏng, thiếu sheet...
        res.errors.append(f"không đọc được phiếu: {exc}")
        return res
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        res.errors.append("sheet 'nhan' rỗng")
        return res
    header = [str(h or "").strip() for h in rows[0]]
    try:
        i_key, i_ans = header.index("citation_key"), header.index("answer")
        i_note = header.index("note")
    except ValueError:
        res.errors.append("thiếu cột citation_key/answer/note")
        return res

    pool = {c.ref_arxiv_id for c in paper.candidates}
    keys = {e.citation_key for e in paper.entries}
    seen: set[str] = set()
    used: dict[str, list[str]] = defaultdict(list)
    for r in rows[1:]:
        if r is None or all(v is None for v in r):
            continue
        key = str(r[i_key] or "").strip()
        if not key:
            continue
        res.n_rows += 1
        where = f"{key}"
        if key in seen:
            res.errors.append(f"{where}: citation_key lặp trong phiếu")
            continue
        seen.add(key)
        if key not in keys:
            res.errors.append(f"{where}: không còn trong refs.bib")
            continue
        kind, cid = parse_answer(str(r[i_ans] or ""))
        note = str(r[i_note] or "").strip() if i_note < len(r) else ""
        if kind == "blank":
            res.n_blank += 1
        elif kind == "bad":
            res.errors.append(f"{where}: answer '{r[i_ans]}' không đọc được")
        elif kind == "id" and cid not in pool:
            res.errors.append(f"{where}: {cid} không nằm trong danh sách ứng viên")
        elif kind == "none":  # không khớp: KHÔNG phải nhãn (không tính quota), chỉ ghi lại
            res.answers[key] = None
            res.n_none += 1
            res.records.append({
                "citation_key": key, "groundtruth_arxiv_id": None, "label_status": NO_MATCH,
                "annotator": member, "rule": None, "note": note,
            })
        else:
            res.answers[key] = cid
            used[cid].append(key)
            rec = {
                "citation_key": key, "groundtruth_arxiv_id": cid, "label_status": MATCHED,
                "annotator": member, "rule": None, "note": note,
            }
            res.labels.append(rec)
            res.records.append(rec)
    missing = keys - seen
    if missing:
        res.errors.append(f"phiếu thiếu {len(missing)} entry của refs.bib")
    for cid, ks in used.items():
        if len(ks) > 1:
            res.warnings.append(f"{cid} được gán cho {len(ks)} entry: {', '.join(ks)}")
    unmatched = len({c.ref_arxiv_id for c in paper.candidates} - set(used))
    if len(res.labels) < MIN_PAIRS_PER_PAPER:
        res.warnings.append(f"mới có {len(res.labels)} cặp khớp (cần >= {MIN_PAIRS_PER_PAPER}); "
                            f"còn {unmatched} ứng viên chưa tìm được entry")
    return res


def collect(assignment: list[dict], root: Path, processed_root: Path, sheets_dir: Path) -> list[SheetResult]:
    """Đọc mọi phiếu có trong ``sheets_dir`` theo assignment; bài đọc từ ``root`` (M1) và ``processed_root`` (M2)."""
    results = []
    cache: dict[str, PaperRecord] = {}
    for row in assignment:
        path = find_sheet(sheets_dir, row["member"], row["arxiv_id"])
        if path is None:
            continue
        aid = row["arxiv_id"]
        if aid not in cache:
            cache[aid] = _load(root, aid, processed_root)
        results.append(read_sheet(path, cache[aid], row["member"], row["role"]))
    return results


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa cho hai người gán trên cùng các entry (nhãn = ID hoặc 'NONE')."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
