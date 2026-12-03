"""Phiếu Excel gán nhãn: một dòng mỗi mục BibTeX, danh sách thả xuống các ứng viên."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from src.common.ids import to_folder_name
from src.m3_matching.data.corpus import PaperRecord
from src.m3_matching.labeling.auto_label import score_paper
from src.m3_matching.labeling.manual_label.constants import (
    LABEL_HEADER,
    NONE_CHOICE,
    SHEET_CANDS,
    SHEET_INFO,
    SHEET_LABEL,
)


def _choice(cand_id: str, title: str | None) -> str:
    """Chuỗi hiện trong danh sách thả xuống: ``<arXiv ID> | <tiêu đề rút gọn>``."""
    short = (title or "(không có tiêu đề)").replace("\n", " ")
    return f"{cand_id} | {short[:90]}"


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
