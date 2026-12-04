"""Hằng số dùng chung của quy trình gán nhãn tay (tên sheet, cột phiếu, ngưỡng)."""

from __future__ import annotations

import logging
import re

logger = logging.getLogger("src.m3_matching.labeling.manual_label")
NONE_CHOICE = "NONE | không khớp hoặc không chắc (không tính)"
SHEET_LABEL = "nhan"
SHEET_CANDS = "ung_vien"
SHEET_INFO = "thong_tin"
LABEL_HEADER = ["#", "citation_key", "title", "authors", "year", "journal", "doi_url",
                "goi_y_1", "goi_y_2", "goi_y_3", "answer", "note"]
ROLES = ("main", "cross")  # bài gán tay chính thức / bài chéo (đo đồng thuận)
MIN_PAIRS_PER_PAPER = 20  # mỗi bài gán tay >= 20 CẶP khớp
MIN_PAIRS_PER_MEMBER = 100  # >= 100 cặp khớp mỗi thành viên
MIN_PAPERS_PER_MEMBER = 5  # >= 5 bài đạt mỗi thành viên
ARXIV_RE = re.compile(r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})")
ASSIGN_FIELDS = ["arxiv_id", "member", "role", "n_entries", "n_candidates", "title"]
