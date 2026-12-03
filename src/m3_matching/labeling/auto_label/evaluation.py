"""Đo precision/recall của luật trên nhãn bạc (ID ghi trong mục) hoặc nhãn tay."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.m3_matching.data.corpus import PaperRecord
from src.m3_matching.data.labels import MANUAL, MATCHED, NO_MATCH, iter_label_docs
from src.m3_matching.labeling.auto_label.predict import predict_paper
from src.m3_matching.labeling.auto_label.rules import TARGET_PRECISION, Rule
from src.m3_matching.labeling.auto_label.scoring import PaperScores
Gold = dict[tuple[str, str], str | None]  # (arxiv_id, citation_key) -> ID đúng hoặc None


def silver_gold(papers: Iterable[tuple[PaperRecord, PaperScores]]) -> Gold:
    """"Nhãn bạc" suy từ ID arXiv mà mục ghi trong url/journal/doi.

    Đúng một ID trong pool -> đáp án là ID đó; có ID nhưng không ID nào trong pool -> ``None``;
    không ghi ID -> không thuộc bộ nhãn. Chỉ dùng để đo các luật KHÔNG dựa vào ID.
    """
    gold: Gold = {}
    for paper, sc in papers:
        for i, key in enumerate(sc.entry_keys):
            if not sc.entry_has_id[i]:
                continue
            hits = np.flatnonzero(sc.id_match[i])
            if hits.size == 1:
                gold[(paper.arxiv_id, key)] = sc.candidate_ids[int(hits[0])]
            elif hits.size == 0:
                gold[(paper.arxiv_id, key)] = None
    return gold


def gold_from_labels(labels_dir: Path, source: str = MANUAL) -> Gold:
    """Đọc nhãn tay (``matched`` và ``no_match_confirmed``) từ các file ``<id>.json``."""
    gold: Gold = {}
    for _, doc in iter_label_docs(labels_dir):
        if doc.get("label_source") != source:
            continue
        for rec in doc.get("labels", []):
            status = rec.get("label_status")
            if status == MATCHED:
                gold[(doc["arxiv_id"], rec["citation_key"])] = rec.get("groundtruth_arxiv_id")
            elif status == NO_MATCH:
                gold[(doc["arxiv_id"], rec["citation_key"])] = None
    return gold


@dataclass
class RuleReport:
    """Kết quả của một luật (hoặc chuỗi luật) trên bộ nhãn chuẩn và trên toàn bộ mục."""

    rule: str
    n_gold: int  # số mục có trong bộ nhãn chuẩn
    n_answerable: int  # trong đó có đáp án nằm trong pool
    fired: int  # số mục (thuộc bộ chuẩn) mà luật đưa ra dự đoán
    correct: int
    wrong_ref: int  # đoán một ứng viên nhưng sai ứng viên
    false_on_none: int  # đoán một ứng viên trong khi thật ra không có đáp án
    precision: float
    recall: float
    f1: float
    coverage_all: float  # tỉ lệ mục (trên TẤT CẢ mục) mà luật gán được

    @staticmethod
    def build(rule: str, pairs: Sequence[tuple[str | None, str | None]],
              fired_all: int, n_all: int) -> RuleReport:
        """``pairs``: (dự đoán, đáp án) cho các mục thuộc bộ chuẩn."""
        fired = sum(p is not None for p, _ in pairs)
        correct = sum(p is not None and p == g for p, g in pairs)
        wrong_ref = sum(p is not None and g is not None and p != g for p, g in pairs)
        false_none = sum(p is not None and g is None for p, g in pairs)
        n_ans = sum(g is not None for _, g in pairs)
        prec = correct / fired if fired else math.nan
        rec = correct / n_ans if n_ans else math.nan
        f1 = 2 * prec * rec / (prec + rec) if fired and n_ans and prec + rec else math.nan
        return RuleReport(rule, len(pairs), n_ans, fired, correct, wrong_ref, false_none,
                          prec, rec, f1, fired_all / n_all if n_all else math.nan)


def evaluate_rules(
    scored: Sequence[tuple[PaperRecord, PaperScores]],
    gold: Gold,
    rules: Sequence[Rule],
    cascades: Mapping[str, Sequence[Rule]] | None = None,
    one_to_one: bool = False,
) -> list[RuleReport]:
    """Precision/recall từng luật đứng một mình, rồi của từng chuỗi luật trong ``cascades``.

    Precision = đúng / số mục luật đưa ra dự đoán; recall = đúng / số mục có đáp án trong pool
    (cả hai chỉ tính trên mục thuộc ``gold``). ``coverage_all`` tính trên mọi mục của mọi bài.
    """
    todo: list[tuple[str, Sequence[Rule]]] = [(r.name, [r]) for r in rules]
    todo += [(f"cascade:{name}", seq) for name, seq in (cascades or {}).items()]
    n_all = sum(len(sc.entry_keys) for _, sc in scored)
    reports = []
    for name, seq in todo:
        pairs: list[tuple[str | None, str | None]] = []
        fired_all = 0
        for paper, sc in scored:
            preds = predict_paper(sc, seq, one_to_one)
            for key, (pred, _) in zip(sc.entry_keys, preds):
                fired_all += pred is not None
                k = (paper.arxiv_id, key)
                if k in gold:
                    pairs.append((pred, gold[k]))
        reports.append(RuleReport.build(name, pairs, fired_all, n_all))
    return reports


def select_rules(reports: Sequence[RuleReport], target: float = TARGET_PRECISION,
                 min_support: int = 30) -> list[RuleReport]:
    """Các luật đạt precision >= ``target`` với ít nhất ``min_support`` dự đoán, xếp theo recall."""
    ok = [r for r in reports if not r.rule.startswith("cascade:") and r.fired >= min_support
          and not math.isnan(r.precision) and r.precision >= target]
    return sorted(ok, key=lambda r: (-r.recall, -r.precision))
