"""Gán nhãn TAY cho M3 (task P3-04): chọn bài, xuất phiếu Excel, kiểm tra và nhập lại thành JSON.

Người điều phối chạy script này; các thành viên chỉ mở phiếu ``.xlsx`` và điền cột ``answer``.
Quy trình đầy đủ nằm trong tài liệu "Hướng dẫn gán nhãn thủ công – Milestone 3".

Các lệnh (chạy từ thư mục gốc repo):
    select    : chọn bài đủ điều kiện TRONG DẢI ID CÁ NHÂN của từng thành viên (khai báo ở
                ``configs/config.yaml`` -> ``m3_labeling.members``) -> ``assignment.csv``;
                ``--keep-existing`` giữ lại các bài của assignment cũ còn đạt điều kiện
    export    : tạo phiếu ``<thư mục>/<thành viên>/<yymm-id>.xlsx`` cho bài chưa có phiếu; phiếu
                của bài không còn trong assignment được dời vào ``<thư mục>/_khong_dung/``
    status    : đọc các phiếu đã thu về, in tiến độ và lỗi của từng người
    import    : phiếu đạt -> ``data/labels/m3_label_result/<yymm-id>.json``
                (``label_source = "manual"``)
    auto-pool : chọn 10% số bài (chưa gán tay) trong dải của từng người để gán TỰ ĐỘNG
    agree     : (tùy chọn, cần ``select --cross``) so hai người cùng gán một bài
    repair    : sửa danh sách thả xuống của phiếu tạo bởi bản cũ

Quy ước nhãn (theo phản hồi của giảng viên, 28/11/2026):
    - Một NHÃN là một cặp (entry BibTeX, reference) khớp nhau. Entry không khớp reference nào
      KHÔNG phải nhãn và không phải mẫu hợp lệ: không tính quota, không dùng để train, không vào
      |Q| của MRR@5 (Valid/Test).
    - Entry người gán chọn NONE vẫn được GHI LẠI với ``label_status = "no_match_confirmed"``
      (``groundtruth_arxiv_id = null``) để làm bộ chuẩn đo precision của luật gán tự động
      (``auto_label evaluate --gold-labels``, lỗi ``false_on_none``). ``train.py`` và
      ``split.py`` chỉ dùng record ``matched`` nên các record này không vào train/valid/test.
      Ô ``answer`` để TRỐNG thì không ghi gì (chưa ai xem, không biết khớp hay không).
    - Mỗi bài gán tay cần >= 20 cặp khớp; mỗi thành viên >= 5 bài và >= 100 cặp khớp.
    - Bài đã gán tay không được đưa qua gán tự động.
    - Bài tự động: 10% số bài chưa gán tay của TỪNG thành viên (tính theo số bài).

Dữ liệu mỗi bài ``<root>/<yymm-id>/``: ``refs.bib`` (M2), ``references.json`` (M1),
``metadata.json`` (M1). Chỉ bài CÓ ``refs.bib`` mới được chọn, để ``citation_key`` khớp bảng
``bibtex`` cuối cùng (xem ``corpus.py``).

Định dạng file nhãn tay ``data/labels/m3_label_result/<yymm-id>.json`` (theo thứ tự dòng
của phiếu; chỉ record ``matched`` là nhãn)::

    {"arxiv_id": "2410.14408", "label_source": "manual",
     "labels": [{"citation_key": "...", "groundtruth_arxiv_id": "2309.17219",
                 "label_status": "matched", "annotator": "kiet", "rule": null, "note": ""},
                {"citation_key": "...", "groundtruth_arxiv_id": null,
                 "label_status": "no_match_confirmed", "annotator": "kiet", "rule": null,
                 "note": ""}]}
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from src.common.ids import from_folder_name, to_folder_name
from src.m3_matching.auto_label import score_paper
from src.m3_matching.corpus import PaperRecord, load_paper

logger = logging.getLogger(__name__)

MATCHED = "matched"
NO_MATCH = "no_match_confirmed"  # người gán chọn NONE: không phải nhãn, chỉ để đo luật auto
NONE_CHOICE = "NONE | không khớp hoặc không chắc (không tính)"
SHEET_LABEL = "nhan"
SHEET_CANDS = "ung_vien"
SHEET_INFO = "thong_tin"
LABEL_HEADER = ["#", "citation_key", "title", "authors", "year", "journal", "doi_url",
                "goi_y_1", "goi_y_2", "goi_y_3", "answer", "note"]
ROLES = ("main", "cross")  # bài gán tay chính thức / bài chéo (đo đồng thuận)
MIN_PAIRS_PER_PAPER = 20  # đề + giảng viên: mỗi bài gán tay >= 20 CẶP khớp
MIN_PAIRS_PER_MEMBER = 100  # >= 100 cặp khớp mỗi thành viên
MIN_PAPERS_PER_MEMBER = 5  # >= 5 bài đạt mỗi thành viên
ARXIV_RE = re.compile(r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})")
ASSIGN_FIELDS = ["arxiv_id", "member", "role", "n_entries", "n_candidates", "title"]


# =============================================================================
# Đọc dữ liệu
# =============================================================================
def _read_title(paper_dir: Path) -> str:
    """Tên bài từ ``metadata.json``; rỗng nếu thiếu."""
    path = paper_dir / "metadata.json"
    if not path.is_file():
        return ""
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("title") or "")
    except (json.JSONDecodeError, OSError):
        return ""


def _load(root: Path, arxiv_id: str) -> PaperRecord:
    """Đọc một bài; ``refs.bib`` nằm ngay trong thư mục bài nên processed_root = root."""
    return load_paper(root / to_folder_name(arxiv_id), processed_root=root)


def _choice(cand_id: str, title: str | None) -> str:
    """Chuỗi hiện trong danh sách thả xuống: ``<arXiv ID> | <tiêu đề rút gọn>``."""
    short = (title or "(không có tiêu đề)").replace("\n", " ")
    return f"{cand_id} | {short[:90]}"


# =============================================================================
# select: chọn bài và phân công
# =============================================================================
#: Một dải ID: (đầu, cuối), mỗi đầu là (yymm, số thứ tự); hai đầu đều tính.
IdRange = tuple[tuple[int, int], tuple[int, int]]
_NEW_ID_RE = re.compile(r"(\d{4})\.(\d{4,5})")


def _id_key(arxiv_id: str) -> tuple[int, int] | None:
    """``"2502.18235"`` -> ``(2502, 18235)``; ID kiểu cũ (``hep-th/9901001``) -> ``None``."""
    m = _NEW_ID_RE.fullmatch(arxiv_id)
    return (int(m.group(1)), int(m.group(2))) if m else None


def parse_range(text: str) -> IdRange:
    """Đọc dải ``"2502.18235-2503.01913"``; dải được phép đi qua hai tháng (dải của Nhi).

    Raises:
        ValueError: Sai định dạng hoặc đầu > cuối.
    """
    parts = [p.strip() for p in str(text).split("-")]
    keys = [_id_key(p) for p in parts] if len(parts) == 2 else [None]
    if None in keys:
        raise ValueError(f"dải ID '{text}' sai dạng, cần 'yymm.nnnnn-yymm.nnnnn'")
    lo, hi = keys
    if lo > hi:
        raise ValueError(f"dải ID '{text}': đầu lớn hơn cuối")
    return lo, hi


def in_range(arxiv_id: str, id_range: IdRange) -> bool:
    key = _id_key(arxiv_id)
    return key is not None and id_range[0] <= key <= id_range[1]


def load_member_ranges(config_path: Path) -> dict[str, IdRange]:
    """Đọc ``m3_labeling.members`` trong ``configs/config.yaml`` (dải ID cá nhân, README mục 4)."""
    import yaml  # chỉ cần khi chọn bài theo dải

    if not config_path.is_file():
        return {}
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    raw = (cfg.get("m3_labeling") or {}).get("members") or {}
    ranges = {str(name): parse_range(text) for name, text in raw.items()}
    names = list(ranges)
    for i, a in enumerate(names):  # hai dải chồng nhau thì một bài có thể bị giao cho 2 người
        for b in names[i + 1:]:
            (lo1, hi1), (lo2, hi2) = ranges[a], ranges[b]
            if lo1 <= hi2 and lo2 <= hi1:
                raise SystemExit(f"config: dải ID của {a} và {b} chồng nhau")
    return ranges


def _eligible(paper: PaperRecord, *, min_entries: int, max_entries: int,
              min_candidates: int) -> bool:
    """Bài dùng được để gán tay: ``refs.bib`` của M2, số entry và số ứng viên trong ngưỡng."""
    return (paper.entry_source == "processed"
            and min_entries <= len(paper.entries) <= max_entries
            and len(paper.candidates) >= min_candidates)


def _pick_eligible(
    dirs: Sequence[Path], root: Path, need: int, *, min_entries: int, max_entries: int,
    min_candidates: int, scan: int | None,
) -> tuple[list[tuple[PaperRecord, str]], int]:
    """Duyệt ``dirs`` theo thứ tự (đã xáo), lấy ``need`` bài đủ điều kiện đầu tiên.

    Returns:
        (danh sách (bài, tên bài), số bài đã xét).
    """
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
        if n_cand < min_candidates or not (d / "refs.bib").is_file():
            continue
        paper = load_paper(d, processed_root=root)
        if not _eligible(paper, min_entries=min_entries, max_entries=max_entries,
                         min_candidates=min_candidates):
            continue
        picked.append((paper, _read_title(d)))
        if len(picked) == need:
            break
    return picked, n_checked


def select_papers(
    root: Path, members: Sequence[str], *, per_member: int, cross: bool,
    min_entries: int, max_entries: int, min_candidates: int, scan: int | None, seed: int,
    ranges: dict[str, IdRange] | None = None, keep: dict[str, list[str]] | None = None,
    exclude: set[str] | None = None,
) -> list[dict]:
    """Chọn ngẫu nhiên các bài đủ điều kiện và chia cho từng thành viên.

    Điều kiện: có ``refs.bib`` (M2), ``min_entries <= số entry <= max_entries`` và pool
    ``>= min_candidates`` ứng viên (cần nhiều ứng viên vì mỗi bài phải có >= 20 CẶP khớp).
    Mỗi người nhận ``per_member`` bài gán tay chính thức; nếu ``cross`` thì thêm 1
    bài "chéo" = bài chính đầu tiên của người kế tiếp.

    Có ``ranges`` thì bài của mỗi người chỉ lấy trong dải ID cá nhân của người đó (dải đã
    crawl ở M1, README mục 4); ``scan`` khi đó tính riêng cho từng người.

    ``keep`` (thành viên -> các arXiv ID theo thứ tự ưu tiên) là các bài đã giao trước đó: bài
    nào vẫn đạt điều kiện (và nằm trong dải) thì được giữ, để không mất phần đã gán; chỗ còn
    thiếu mới chọn bài mới.

    Returns:
        Danh sách dòng assignment (dict theo ``ASSIGN_FIELDS``).
    """
    # Chỉ đọc TÊN thư mục một lần (không stat từng bài), lọc theo dải bằng tên, xáo ngẫu nhiên;
    # file của bài chỉ được mở khi tới lượt xét trong _pick_eligible (dừng ngay khi đủ bài).
    rng = random.Random(seed)
    dirs = [root / name for name in sorted(os.listdir(root)) if _NEW_ID_RE.fullmatch(name.replace("-", "."))]
    rng.shuffle(dirs)
    k = per_member
    crit = dict(min_entries=min_entries, max_entries=max_entries, min_candidates=min_candidates)
    keep = keep or {}
    hint = "Nới --min-entries/--max-entries/--min-candidates hoặc tăng --scan."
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
            if aid in taken or len(kept) == k or not (d / "refs.bib").is_file():
                continue
            if ranges and not in_range(aid, ranges[m]):
                continue
            paper = load_paper(d, processed_root=root)
            if _eligible(paper, **crit):
                kept.append((paper, _read_title(d)))
                taken.add(aid)
        pool = [d for d in dirs if from_folder_name(d.name) not in taken
                and (not ranges or in_range(from_folder_name(d.name), ranges[m]))]
        new, n_checked = _pick_eligible(pool, root, k - len(kept), scan=scan, **crit)
        taken.update(p.arxiv_id for p, _ in new)
        logger.info("%-8s giữ %d bài cũ, chọn mới %d (đã mở %d/%d bài trong dải)",
                    m, len(kept), len(new), n_checked, len(pool))
        if len(kept) + len(new) < k:
            raise SystemExit(f"{m}: chỉ có {len(kept) + len(new)} bài đủ điều kiện (cần {k}). {hint}")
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


# =============================================================================
# export: tạo phiếu Excel
# =============================================================================
def _suggestions(paper: PaperRecord, k: int = 3) -> list[list[str]]:
    """Top-k ứng viên gợi ý cho mỗi entry: trùng arXiv ID trước, rồi theo độ giống tiêu đề.

    Gợi ý chỉ để tìm nhanh; người gán phải tự kiểm tra (xem quy tắc Bước 4).
    """
    if not paper.candidates:
        return [[""] * k for _ in paper.entries]
    sc = score_paper(paper.entries, paper.candidates)
    lev = np.nan_to_num(sc.lev, nan=0.0)
    score = lev + sc.id_match.astype(float)  # ID trùng luôn đứng đầu
    titles = {c.ref_arxiv_id: c.ref_title for c in paper.candidates}
    out = []
    for i in range(len(paper.entries)):
        order = np.argsort(-score[i], kind="stable")[:k]
        row = []
        for j in order:
            if score[i, j] < 0.3:  # quá khác: không gợi ý cho đỡ nhiễu
                row.append("")
                continue
            cid = sc.candidate_ids[j]
            tag = "ID trùng" if sc.id_match[i, j] else f"{lev[i, j]:.2f}"
            row.append(f"[{tag}] {_choice(cid, titles.get(cid))}")
        out.append(row + [""] * (k - len(row)))
    return out


def build_worksheet(paper: PaperRecord, title: str, member: str, role: str, path: Path) -> None:
    """Ghi phiếu gán nhãn của một bài (3 sheet: nhan, ung_vien, thong_tin)."""
    wb = Workbook()
    ws = wb.active
    ws.title = SHEET_LABEL
    ws.append(LABEL_HEADER)
    sugg = _suggestions(paper)
    for i, (e, s) in enumerate(zip(paper.entries, sugg), 1):
        ids_text = " ; ".join(x for x in (e.doi, e.url) if x)
        ws.append([i, e.citation_key, e.title or "", "; ".join(e.authors), e.year,
                   e.journal or "", ids_text, *s, "", ""])

    wc = wb.create_sheet(SHEET_CANDS)
    wc.append(["arxiv_id", "title", "authors", "date", "lua_chon", "so_dong_da_chon"])
    wc.append(["", "", "", "", NONE_CHOICE, ""])
    ans_letter = ws.cell(row=1, column=LABEL_HEADER.index("answer") + 1).column_letter
    n_lab = ws.max_row
    for c in sorted(paper.candidates, key=lambda c: (c.ref_title or "").lower()):
        r = wc.max_row + 1
        # Đếm số dòng của sheet nhan đã chọn ứng viên này (ô answer có chứa arXiv ID của nó):
        # 0 = chưa tìm được entry của nó. Gán từ phía ứng viên: làm cho tới khi mọi số >= 1.
        count = (f'=COUNTIF({SHEET_LABEL}!${ans_letter}$2:${ans_letter}${max(n_lab, 2)},'
                 f'"*"&A{r}&"*")')
        wc.append([c.ref_arxiv_id, c.ref_title or "", "; ".join(c.ref_authors),
                   c.ref_submission_date or "", _choice(c.ref_arxiv_id, c.ref_title), count])

    # Danh sách thả xuống cho cột answer; errorStyle=warning vẫn cho gõ tay một arXiv ID.
    last = wc.max_row
    # Trong XML của .xlsx công thức KHÔNG có dấu "=" ở đầu; có "=" thì Google Sheets/Excel bỏ
    # qua danh sách thả xuống.
    dv = DataValidation(type="list", formula1=f"{SHEET_CANDS}!$E$2:$E${last}",
                        allow_blank=True, errorStyle="warning", showErrorMessage=True,
                        errorTitle="Giá trị lạ", error="Nên chọn từ danh sách (hoặc gõ đúng arXiv ID).")
    ws.add_data_validation(dv)
    ans_col = LABEL_HEADER.index("answer") + 1
    col_letter = ws.cell(row=1, column=ans_col).column_letter
    if ws.max_row >= 2:
        dv.add(f"{col_letter}2:{col_letter}{ws.max_row}")

    wi = wb.create_sheet(SHEET_INFO)
    info = [
        ("arxiv_id", paper.arxiv_id), ("tên bài", title),
        ("link", f"https://arxiv.org/abs/{paper.arxiv_id}"),
        ("người gán", member), ("vai trò", role),
        ("số entry", len(paper.entries)), ("số ứng viên", len(paper.candidates)),
        ("", ""),
        ("cách làm", "Chỉ CẶP KHỚP mới được tính: dòng ở sheet 'nhan' chọn được một ứng viên. "
                     "Mỗi bài cần >= 20 cặp khớp."),
        ("", "Cách nhanh: đi theo sheet 'ung_vien'. Với mỗi ứng viên, tìm dòng của nó ở sheet 'nhan' "
             "và chọn ứng viên đó ở cột 'answer'. Cột 'so_dong_da_chon' = 0 là ứng viên chưa tìm được."),
        ("", "Dòng không khớp, hoặc không chắc: để trống hoặc chọn NONE (đều không tính). Bạn tự quyết."),
        ("", "Gợi ý chỉ để tìm nhanh, phải tự kiểm tra tác giả và năm."),
        ("", "Chỉ sửa cột 'answer' và 'note'. Không thêm/xóa dòng, không đổi tên sheet."),
        ("", "Quy tắc chi tiết: tài liệu Hướng dẫn gán nhãn cho thành viên – M3."),
    ]
    for k, v in info:
        wi.append([k, v])

    _style(ws, widths=[5, 22, 50, 30, 7, 22, 28, 45, 45, 45, 50, 25], key_col=ans_col)
    _style(wc, widths=[14, 70, 40, 12, 60, 16])
    wi.column_dimensions["A"].width = 14
    wi.column_dimensions["B"].width = 100
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def _style(ws, widths: Sequence[int], key_col: int | None = None) -> None:
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "C2"
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    if key_col:
        fill = PatternFill("solid", fgColor="FFF2CC")  # tô vàng cột cần điền
        for row in ws.iter_rows(min_row=1, min_col=key_col, max_col=key_col):
            row[0].fill = fill


def worksheet_path(out_dir: Path, member: str, arxiv_id: str) -> Path:
    return out_dir / member / f"{to_folder_name(arxiv_id)}.xlsx"


def find_sheet(sheets_dir: Path, member: str, arxiv_id: str) -> Path | None:
    """Tìm phiếu đã thu về: ``<sheets>/<member>/`` (mặc định ``data/labels/manual/_xong``),
    rồi ``<sheets>/_xong/``, rồi thẳng trong ``<sheets>/``."""
    name = f"{to_folder_name(arxiv_id)}.xlsx"
    for path in (sheets_dir / member / name, sheets_dir / "_xong" / name, sheets_dir / name):
        if path.is_file():
            return path
    return None


# =============================================================================
# Đọc phiếu đã điền + kiểm tra
# =============================================================================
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
    """Đổi giá trị ô ``answer`` thành (loại, arXiv ID).

    Returns:
        ("blank", None) | ("none", None) | ("id", "<ID chuẩn>") | ("bad", None).
    """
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
        res.errors.append("thiếu cột citation_key/answer/note (có ai đổi tiêu đề cột?)")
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
            res.errors.append(f"{where}: không còn trong refs.bib (M2 bị chạy lại?)")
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
        res.errors.append(f"phiếu thiếu {len(missing)} entry của refs.bib (bị xóa dòng?)")
    for cid, ks in used.items():
        if len(ks) > 1:
            res.warnings.append(f"{cid} được gán cho {len(ks)} entry: {', '.join(ks)} (trùng thật?)")
    unmatched = len({c.ref_arxiv_id for c in paper.candidates} - set(used))
    if len(res.labels) < MIN_PAIRS_PER_PAPER:
        res.warnings.append(f"mới có {len(res.labels)} cặp khớp (cần >= {MIN_PAIRS_PER_PAPER}); "
                            f"còn {unmatched} ứng viên chưa tìm được entry")
    return res


def collect(assignment: list[dict], root: Path, sheets_dir: Path) -> list[SheetResult]:
    """Đọc mọi phiếu có trong ``sheets_dir`` theo assignment."""
    results = []
    cache: dict[str, PaperRecord] = {}
    for row in assignment:
        path = find_sheet(sheets_dir, row["member"], row["arxiv_id"])
        if path is None:
            continue
        aid = row["arxiv_id"]
        if aid not in cache:
            cache[aid] = _load(root, aid)
        results.append(read_sheet(path, cache[aid], row["member"], row["role"]))
    return results


# =============================================================================
# Các lệnh
# =============================================================================
def _cmd_select(args: argparse.Namespace) -> int:
    old_rows: list[dict] = []
    if args.out.exists():
        if not (args.force or args.keep_existing):
            raise SystemExit(f"{args.out} đã có; dùng --keep-existing (giữ bài cũ còn đạt) "
                             "hoặc --force (chọn lại từ đầu)")
        old_rows = read_assignment(args.out)
        backup = args.out.with_name(args.out.stem + "_cu.csv")
        write_assignment(old_rows, backup)
        logger.info("Đã sao lưu assignment cũ -> %s", backup)
    keep: dict[str, list[str]] = defaultdict(list)
    if args.keep_existing:
        for r in old_rows:  # giữ các bài gán tay chính thức cũ (không tính bài chéo)
            if r["role"] == "main":
                keep[r["member"]].append(r["arxiv_id"])

    ranges = {} if args.no_ranges else load_member_ranges(args.config)
    members = args.members or list(ranges)
    if not members:
        raise SystemExit("Không có thành viên: khai báo m3_labeling.members trong config hoặc dùng --members")
    if not ranges:
        logger.warning("Không dùng dải ID cá nhân: bài được chọn từ toàn bộ kho")
    auto_ids: set[str] = set()
    if args.auto_ids.is_file():
        auto_ids = {x.strip() for x in args.auto_ids.read_text(encoding="utf-8").splitlines() if x.strip()}
        logger.info("Loại %d bài đã chọn gán tự động (%s)", len(auto_ids), args.auto_ids)
    rows = select_papers(
        args.root, members, per_member=args.per_member,
        cross=args.cross, min_entries=args.min_entries, max_entries=args.max_entries,
        min_candidates=args.min_candidates, scan=args.scan, seed=args.seed,
        ranges=ranges or None, keep=keep, exclude=auto_ids)
    write_assignment(rows, args.out)
    old_ids = {(r["member"], r["arxiv_id"]) for r in old_rows}
    new_ids = {(r["member"], r["arxiv_id"]) for r in rows}
    for m in members:
        mine = [r for r in rows if r["member"] == m and r["role"] == "main"]
        logger.info("  %-8s %d bài chính, %d entry, %d ứng viên", m, len(mine),
                    sum(int(r["n_entries"]) for r in mine), sum(int(r["n_candidates"]) for r in mine))
        if old_rows:
            kept = sorted(a for mm, a in old_ids & new_ids if mm == m)
            dropped = sorted(a for mm, a in old_ids - new_ids if mm == m)
            added = sorted(a for mm, a in new_ids - old_ids if mm == m)
            logger.info("           giữ %s | bỏ %s | mới %s", kept or "-", dropped or "-", added or "-")
    logger.info("Đã ghi %s (%d dòng, seed=%d)", args.out, len(rows), args.seed)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    rows = read_assignment(args.assignment)
    n_new = n_skip = 0
    cache: dict[str, PaperRecord] = {}
    for row in rows:
        path = worksheet_path(args.out_dir, row["member"], row["arxiv_id"])
        if path.exists() and not args.force:  # không ghi đè phiếu có thể đã được điền
            n_skip += 1
            continue
        aid = row["arxiv_id"]
        if aid not in cache:
            cache[aid] = _load(args.root, aid)
        build_worksheet(cache[aid], row.get("title", ""), row["member"], row["role"], path)
        n_new += 1
    logger.info("Đã tạo %d phiếu trong %s (bỏ qua %d phiếu đã có)", n_new, args.out_dir, n_skip)

    # Phiếu của bài không còn trong assignment: dời sang _khong_dung/ (không xóa) để không ai
    # gán nhầm, và để còn lấy lại nếu cần.
    wanted = {worksheet_path(args.out_dir, r["member"], r["arxiv_id"]).resolve() for r in rows}
    moved = []
    for member_dir in sorted(p for p in args.out_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for path in sorted(member_dir.glob("*.xlsx")):
            if path.resolve() not in wanted:
                dest = args.out_dir / "_khong_dung" / member_dir.name / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.replace(dest)
                moved.append(f"{member_dir.name}/{path.name}")
    if moved:
        logger.info("Đã dời %d phiếu không còn dùng sang %s: %s", len(moved),
                    args.out_dir / "_khong_dung", ", ".join(moved))
    return 0


def _print_status(results: list[SheetResult], assignment: list[dict]) -> bool:
    """In tiến độ; trả về True nếu đủ quota và không có lỗi."""
    by_member: dict[str, list[SheetResult]] = defaultdict(list)
    for r in results:
        by_member[r.member].append(r)
    members = list(dict.fromkeys(a["member"] for a in assignment))
    ok = True
    print(f"{'người':8} {'phiếu':>5} {'bài đạt':>7} {'cặp khớp':>8} {'NONE':>5} "
          f"{'trống':>5} {'lỗi':>4}")
    for m in members:
        rs = [r for r in by_member.get(m, []) if r.role != "cross"]
        good = [r for r in rs if not r.errors and len(r.labels) >= MIN_PAIRS_PER_PAPER]
        n_pairs = sum(len(r.labels) for r in good)
        print(f"{m:8} {len(rs):>5} {len(good):>7} {n_pairs:>8} {sum(r.n_none for r in rs):>5} "
              f"{sum(r.n_blank for r in rs):>5} "
              f"{sum(len(r.errors) for r in rs):>4}")
        if len(good) < MIN_PAPERS_PER_MEMBER or n_pairs < MIN_PAIRS_PER_MEMBER:
            ok = False
    for r in results:
        for e in r.errors:
            print(f"  LỖI   {r.member}/{to_folder_name(r.arxiv_id)}: {e}")
            ok = False
        for w in r.warnings:
            print(f"  CHÚ Ý {r.member}/{to_folder_name(r.arxiv_id)}: {w}")
    print("(bài đạt = không lỗi và >= 20 cặp khớp; chỉ cặp khớp mới là nhãn, NONE/trống không tính)")
    print("=> ĐỦ quota, không lỗi" if ok else
          f"=> CHƯA ĐẠT (mỗi người cần >= {MIN_PAPERS_PER_MEMBER} bài đạt và >= {MIN_PAIRS_PER_MEMBER} cặp khớp)")
    return ok


def _cmd_status(args: argparse.Namespace) -> int:
    assignment = read_assignment(args.assignment)
    results = collect(assignment, args.root, args.sheets)
    return 0 if _print_status(results, assignment) else 1


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa cho hai người gán trên cùng các entry (nhãn = ID hoặc 'NONE')."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def _cmd_agree(args: argparse.Namespace) -> int:
    assignment = read_assignment(args.assignment)
    results = collect(assignment, args.root, args.sheets)
    main = {(r.arxiv_id): r for r in results if r.role == "main"}
    all_a, all_b, rows_out = [], [], []
    for r in results:
        if r.role != "cross" or r.arxiv_id not in main:
            continue
        m = main[r.arxiv_id]
        common = sorted(set(m.answers) & set(r.answers))
        a = [m.answers[k] or "NONE" for k in common]
        b = [r.answers[k] or "NONE" for k in common]
        agree = sum(x == y for x, y in zip(a, b))
        print(f"{to_folder_name(r.arxiv_id)}: {m.member} vs {r.member}: {agree}/{len(common)} "
              f"đồng ý, kappa={cohen_kappa(a, b):.3f}")
        for k, x, y in zip(common, a, b):
            if x != y:
                rows_out.append({"arxiv_id": r.arxiv_id, "citation_key": k,
                                 "nguoi_chinh": m.member, "dap_an_chinh": x,
                                 "nguoi_cheo": r.member, "dap_an_cheo": y})
        all_a += a
        all_b += b
    if not all_a:
        print("Chưa có cặp phiếu chính + chéo nào để so.")
        return 1
    print(f"TỔNG: {sum(x == y for x, y in zip(all_a, all_b))}/{len(all_a)} đồng ý "
          f"({sum(x == y for x, y in zip(all_a, all_b)) / len(all_a):.1%}), "
          f"kappa={cohen_kappa(all_a, all_b):.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["arxiv_id", "citation_key", "nguoi_chinh", "dap_an_chinh", "nguoi_cheo", "dap_an_cheo"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)
    print(f"{len(rows_out)} chỗ bất đồng -> {args.out} (họp chốt, người gán chính sửa phiếu)")
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    assignment = read_assignment(args.assignment)
    results = collect(assignment, args.root, args.sheets)
    ok = _print_status(results, assignment)
    if not ok and not args.allow_partial:
        print("Chưa nhập: sửa hết lỗi/đủ quota trước, hoặc thêm --allow-partial để nhập các bài đã đạt.")
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = n_matched = n_no_match = 0
    for r in results:
        if r.role == "cross" or r.errors or len(r.labels) < MIN_PAIRS_PER_PAPER:
            continue
        path = args.out_dir / f"{to_folder_name(r.arxiv_id)}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("label_source") != "manual":  # không đè nhãn auto bằng nhầm lẫn
                print(f"  BỎ QUA {path}: đang là nhãn {old.get('label_source')}, xóa tay nếu chắc chắn")
                continue
        # Ghi cả matched lẫn no_match_confirmed (NONE); quota ở trên chỉ đếm matched.
        doc = {"arxiv_id": r.arxiv_id, "label_source": "manual", "labels": r.records}
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        n += 1
        n_matched += len(r.labels)
        n_no_match += len(r.records) - len(r.labels)
    print(f"Đã ghi {n} file nhãn tay vào {args.out_dir}: {n_matched} cặp matched (nhãn), "
          f"{n_no_match} entry no_match_confirmed (chỉ để đo luật auto, không train/đánh giá)")
    return 0


def _cmd_auto_pool(args: argparse.Namespace) -> int:
    """Chọn bài cho gán TỰ ĐỘNG: ``fraction`` số bài chưa gán tay trong dải của từng người.

    Theo giảng viên: tỉ lệ tính theo số bài, trên phần bài chưa gán tay của mỗi thành viên;
    bài đã gán tay không được đưa qua gán tự động. Mọi bài đã có trong assignment (chính, dự
    phòng) đều bị loại. Chỉ lấy bài có ``refs.bib`` không rỗng và ``references.json`` có ít nhất
    một ứng viên, vì bài không thể có cặp khớp thì không tạo ra nhãn nào.
    """
    ranges = load_member_ranges(args.config)
    if not ranges:
        raise SystemExit("Chưa khai báo dải ID (m3_labeling.members trong config)")
    manual = {r["arxiv_id"] for r in read_assignment(args.assignment)} if args.assignment.is_file() else set()
    if not manual:
        logger.warning("Không có assignment gán tay: không loại được bài nào")
    by_id: dict[str, Path] = {}
    for name in sorted(os.listdir(args.root)):  # chỉ đọc tên, không stat từng thư mục
        if _NEW_ID_RE.fullmatch(name.replace("-", ".")):
            by_id[from_folder_name(name)] = args.root / name

    picked_all: list[str] = []
    summary = []
    for m, id_range in ranges.items():
        mine = [a for a in by_id if in_range(a, id_range)]
        base = [a for a in mine if a not in manual]
        target = math.ceil(args.fraction * len(base))
        pool = list(base)
        random.Random(f"{args.seed}-{m}").shuffle(pool)
        picked = []
        for aid in pool:
            d = by_id[aid]
            bib, refs = d / "refs.bib", d / "references.json"
            if not (bib.is_file() and refs.is_file()) or "@" not in bib.read_text(encoding="utf-8", errors="ignore"):
                continue
            try:
                if not json.loads(refs.read_text(encoding="utf-8")):
                    continue
            except (json.JSONDecodeError, OSError):
                continue
            picked.append(aid)
            if len(picked) == target:
                break
        if len(picked) < target:
            raise SystemExit(f"{m}: chỉ có {len(picked)} bài dùng được cho gán tự động (cần {target})")
        logger.info("%-8s dải có %d bài, %d đã giao gán tay -> chọn %d bài (%.0f%%) gán tự động",
                    m, len(mine), len(mine) - len(base), len(picked), 100 * args.fraction)
        summary.append({"member": m, "so_bai_trong_dai": len(mine), "so_bai_gan_tay": len(mine) - len(base),
                        "muc_tieu": target, "da_chon": len(picked)})
        picked_all += picked
    assert not set(picked_all) & manual
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(picked_all) + "\n", encoding="utf-8")
    with args.out.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    logger.info("Đã ghi %d ID vào %s (tóm tắt: %s)", len(picked_all), args.out, args.out.with_suffix(".csv"))
    logger.info("Tiếp theo: python -m src.m3_matching.auto_label label --raw-root %s --processed-root %s "
                "--ids-file %s --one-to-one", args.root, args.root, args.out)
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    """Sửa danh sách thả xuống của phiếu tạo bởi bản cũ (công thức có "=" thừa); giữ nguyên đáp án."""
    n_fixed = 0
    for path in sorted(args.dir.rglob("*.xlsx")):
        wb = load_workbook(path)
        if SHEET_LABEL not in wb.sheetnames:
            continue
        changed = False
        for dv in wb[SHEET_LABEL].data_validations.dataValidation:
            if dv.formula1 and dv.formula1.startswith("="):
                dv.formula1 = dv.formula1[1:]
                changed = True
        if changed:
            wb.save(path)
            n_fixed += 1
    print(f"Đã sửa danh sách thả xuống của {n_fixed} phiếu trong {args.dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--root", type=Path, required=True,
                        help="thư mục chứa các thư mục bài <yymm-id>/ (refs.bib, references.json, metadata.json)")

    sp = sub.add_parser("select", help="chọn bài và phân công")
    common(sp)
    sp.add_argument("--members", nargs="+", default=None,
                    help="chỉ chọn cho những người này; mặc định = mọi người trong config")
    sp.add_argument("--config", type=Path, default=Path("configs/config.yaml"),
                    help="đọc dải ID cá nhân ở m3_labeling.members (README mục 4)")
    sp.add_argument("--no-ranges", action="store_true",
                    help="bỏ qua dải ID, chọn từ toàn bộ kho (khi đó phải có --members)")
    sp.add_argument("--per-member", type=int, default=5,
                    help="số bài gán tay chính thức mỗi người (đề: >= 5)")
    sp.add_argument("--cross", action="store_true",
                    help="(tùy chọn) thêm 1 bài chéo/người để đo đồng thuận bằng lệnh agree")
    sp.add_argument("--min-entries", type=int, default=25)
    sp.add_argument("--max-entries", type=int, default=40)
    sp.add_argument("--min-candidates", type=int, default=25,
                    help="ít nhất N ứng viên (mặc định: hơn 20 reference, vì mỗi bài cần >= 20 cặp khớp)")
    sp.add_argument("--scan", type=int, default=None, help="chỉ xét N bài ngẫu nhiên đầu (cho nhanh)")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out", type=Path, default=Path("data/labels/manual/assignment.csv"))
    sp.add_argument("--keep-existing", action="store_true",
                    help="giữ các bài của assignment cũ còn đạt điều kiện, chỉ chọn mới phần thiếu")
    sp.add_argument("--force", action="store_true", help="chọn lại từ đầu, bỏ assignment cũ")
    sp.add_argument("--auto-ids", type=Path, default=Path("data/labels/auto_ids.txt"),
                    help="danh sách bài gán tự động; các bài này không được chọn để gán tay")
    sp.set_defaults(func=_cmd_select)

    sp = sub.add_parser("auto-pool", help="chọn 10%% bài/người để gán tự động")
    common(sp)
    sp.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    sp.add_argument("--assignment", type=Path, default=Path("data/labels/manual/assignment.csv"))
    sp.add_argument("--fraction", type=float, default=0.10)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out", type=Path, default=Path("data/labels/auto_ids.txt"))
    sp.set_defaults(func=_cmd_auto_pool)

    sp = sub.add_parser("export", help="tạo phiếu Excel")
    common(sp)
    sp.add_argument("--assignment", type=Path, default=Path("data/labels/manual/assignment.csv"))
    sp.add_argument("--out-dir", type=Path, default=Path("data/labels/manual/phieu"))
    sp.add_argument("--force", action="store_true", help="ghi đè phiếu đã có (MẤT phần đã điền)")
    sp.set_defaults(func=_cmd_export)

    sp = sub.add_parser("repair", help="sửa danh sách thả xuống của phiếu tạo bởi bản cũ")
    sp.add_argument("--dir", type=Path, default=Path("data/labels/manual/phieu"))
    sp.set_defaults(func=_cmd_repair)

    for name, func, help_ in (("status", _cmd_status, "tiến độ + lỗi"),
                              ("agree", _cmd_agree, "đồng thuận bài chéo"),
                              ("import", _cmd_import, "phiếu -> JSON")):
        sp = sub.add_parser(name, help=help_)
        common(sp)
        sp.add_argument("--assignment", type=Path, default=Path("data/labels/manual/assignment.csv"))
        sp.add_argument("--sheets", type=Path, default=Path("data/labels/manual/_xong"),
                        help="thư mục phiếu đã thu về, dạng <sheets>/<thành viên>/<yymm-id>.xlsx "
                             "(mặc định: data/labels/manual/_xong)")
        if name == "agree":
            sp.add_argument("--out", type=Path, default=Path("data/labels/manual/bat_dong.csv"))
        if name == "import":
            sp.add_argument("--out-dir", type=Path, default=Path("data/labels/m3_label_result"),
                            help="thư mục ghi file nhãn tay <yymm-id>.json "
                                 "(mặc định: data/labels/m3_label_result)")
            sp.add_argument("--allow-partial", action="store_true")
        sp.set_defaults(func=func)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
