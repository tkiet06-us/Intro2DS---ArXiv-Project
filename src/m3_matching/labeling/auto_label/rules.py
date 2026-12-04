"""Luật gán nhãn tự động (regex arXiv ID, độ giống tiêu đề) và chuỗi luật đã chốt."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.m3_matching.labeling.auto_label.scoring import PaperScores

ARXIV_RULE = "arxiv_in_url"  # tên luật mà policies.RULE_MASK_FEATURES che feature tương ứng
METRICS = ("lev", "lev_compact", "token_set", "partial")
AUTHOR_MODES = ("none", "first", "any")

# Chuỗi luật CHỐT CỨNG cho lệnh ``label`` (khảo sát 14/11 và 29/11/2026 trên dải 2410.13025-18024:
# precision ~0,999 trên nhãn bạc). Chỉ sửa khi khảo sát lại bằng ``evaluate --gold-labels``, không dùng Test.
RULES_NAME: tuple[str, ...] = (
    ARXIV_RULE,
    "title_lev_compact>=1.00|any",
    "title_lev>=0.90|m0.05|any|mutual",
)
# Nhãn auto vào train như nhãn thật, nên nhãn sai hại hơn nhãn thiếu.
TARGET_PRECISION = 0.98


@dataclass(frozen=True)
class Rule:
    """Một luật: ``kind="arxiv_id"`` là regex; còn lại chọn ứng viên có ``metric`` cao nhất hàng.

    Khớp khi ``best >= threshold``, ``best - nhì >= margin``, tác giả thỏa ``author``, chênh năm
    ``<= max_year_diff``, tiêu đề ngắn hơn dài ``>= min_title_len``; ``mutual``: khớp cả hai chiều.
    """

    kind: str = "title"
    metric: str = "lev"
    threshold: float = 1.0
    margin: float = 0.0
    author: str = "none"
    max_year_diff: int | None = None
    min_title_len: int = 0
    mutual: bool = False

    @property
    def name(self) -> str:
        if self.kind == "arxiv_id":
            return ARXIV_RULE
        parts = [f"title_{self.metric}>={self.threshold:.2f}"]
        if self.margin:
            parts.append(f"m{self.margin:g}")
        if self.author != "none":
            parts.append(self.author)
        if self.max_year_diff is not None:
            parts.append(f"y{self.max_year_diff}")
        if self.min_title_len:
            parts.append(f"len{self.min_title_len}")
        if self.mutual:
            parts.append("mutual")
        return "|".join(parts)

    @classmethod
    def from_name(cls, name: str) -> Rule:
        """Dựng lại luật từ tên (ví dụ ``"title_lev>=0.90|m0.05|first|y1"``)."""
        if name == ARXIV_RULE:
            return cls(kind="arxiv_id")
        head, *opts = name.split("|")
        if not head.startswith("title_") or ">=" not in head:
            raise ValueError(f"tên luật không hợp lệ: {name!r}")
        metric, threshold = head[len("title_"):].split(">=")
        kwargs: dict = {"metric": metric, "threshold": float(threshold)}
        for opt in opts:
            if opt in AUTHOR_MODES:
                kwargs["author"] = opt
            elif opt == "mutual":  # kiểm tra trước "m<x>" (margin) vì cùng bắt đầu bằng "m"
                kwargs["mutual"] = True
            elif opt.startswith("len"):
                kwargs["min_title_len"] = int(opt[3:])
            elif opt.startswith("m"):
                kwargs["margin"] = float(opt[1:])
            elif opt.startswith("y"):
                kwargs["max_year_diff"] = int(opt[1:])
            else:
                raise ValueError(f"tùy chọn luật không hợp lệ {opt!r} trong {name!r}")
        rule = cls(**kwargs)
        if rule.metric not in METRICS:
            raise ValueError(f"metric phải thuộc {METRICS}: {name!r}")
        return rule

    def apply(self, scores: PaperScores, i: int) -> tuple[int, float] | None:
        """Ứng viên (chỉ số cột, điểm) mà luật chọn cho mục ``i``, hoặc ``None``."""
        if not scores.candidate_ids:
            return None
        if self.kind == "arxiv_id":
            hits = np.flatnonzero(scores.id_match[i])
            # Mục ghi hai ID cùng nằm trong pool: không đoán, để luật sau hoặc unresolved.
            return (int(hits[0]), 1.0) if hits.size == 1 else None
        row = scores.metric(self.metric)[i]
        if np.all(np.isnan(row)):
            return None
        order = np.argsort(-np.nan_to_num(row, nan=-1.0), kind="stable")
        j = int(order[0])
        best = row[j]
        second = row[order[1]] if row.size > 1 and not np.isnan(row[order[1]]) else 0.0
        if best < self.threshold - 1e-9 or best - second < self.margin - 1e-9:
            return None
        if scores.short_len[i, j] < self.min_title_len:
            return None
        if self.author == "first" and scores.first_author[i, j] != 1.0:
            return None
        if self.author == "any" and scores.any_author[i, j] != 1.0:
            return None
        if self.max_year_diff is not None:
            diff = scores.year_diff[i, j]
            if not np.isnan(diff) and diff > self.max_year_diff:
                return None
        if self.mutual:
            col = np.nan_to_num(scores.metric(self.metric)[:, j], nan=-1.0)
            top = np.flatnonzero(col >= col.max() - 1e-9)
            if top.size != 1 or int(top[0]) != i:  # có mục khác giống bằng hoặc hơn: không đoán
                return None
        return j, float(best)


def default_rules() -> list[Rule]:
    """Chuỗi luật mặc định (thứ tự = ưu tiên)."""
    return [Rule.from_name(n) for n in RULES_NAME]


def rule_grid() -> list[Rule]:
    """Lưới luật tiêu đề để khảo sát (cộng luật ID arXiv đứng đầu)."""
    rules = [Rule(kind="arxiv_id")]
    for metric in METRICS:
        thresholds = (1.0, 0.98, 0.95, 0.92, 0.90, 0.85, 0.80)
        for t in thresholds:
            for author in ("none", "first", "any"):
                for year in (None, 1):
                    for margin in (0.0, 0.05):
                        for mutual in (False, True):
                            # partial_ratio = 1 cho mọi tiêu đề là chuỗi con: cần độ dài tối thiểu.
                            min_len = 20 if metric == "partial" else 0
                            rules.append(Rule(metric=metric, threshold=t, margin=margin,
                                              author=author, max_year_diff=year,
                                              min_title_len=min_len, mutual=mutual))
    return rules
