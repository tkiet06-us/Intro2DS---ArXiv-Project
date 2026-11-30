"""P4-01 (Owner: Kiệt) – Đánh giá MRR trên tập Test."""

from __future__ import annotations


def mrr(ranked: list[list[str]], truth: list[str]) -> float:
    """MRR@k: trung bình 1/hạng của đáp án đúng; không có trong danh sách thì 0.

    Args:
        ranked: Danh sách ứng viên đã xếp hạng của từng BibTeX entry.
        truth: Đáp án đúng của từng entry.

    Returns:
        Điểm MRR trong [0, 1].
    """
    total = 0.0
    for cands, t in zip(ranked, truth, strict=False):
        for i, c in enumerate(cands, 1):
            if c == t:
                total += 1 / i
                break
    return total / max(len(truth), 1)
