"""Áp chuỗi luật lên một bài và sinh nội dung file nhãn auto."""

from __future__ import annotations

from collections.abc import Sequence

from src.m3_matching.data.corpus import PaperRecord
from src.m3_matching.data.labels import AUTO, MATCHED, UNRESOLVED
from src.m3_matching.labeling.auto_label.rules import Rule
from src.m3_matching.labeling.auto_label.scoring import PaperScores, score_paper


def predict_paper(
    scores: PaperScores, rules: Sequence[Rule], one_to_one: bool = False
) -> list[tuple[str | None, str | None]]:
    """Áp chuỗi luật: mỗi mục lấy kết quả của luật ĐẦU TIÊN khớp."""
    picks: list[tuple[int, int, float] | None] = []
    for i in range(len(scores.entry_keys)):
        chosen = None
        for r_idx, rule in enumerate(rules):
            hit = rule.apply(scores, i)
            if hit is not None:
                chosen = (hit[0], r_idx, hit[1])
                break
        picks.append(chosen)
    if one_to_one:
        best_for: dict[int, int] = {}
        for i, pick in enumerate(picks):
            if pick is None:
                continue
            other = best_for.get(pick[0])
            if other is None or (pick[1], -pick[2]) < (picks[other][1], -picks[other][2]):
                best_for[pick[0]] = i
        picks = [p if p is not None and best_for.get(p[0]) == i else None
                 for i, p in enumerate(picks)]
    return [(None, None) if p is None else (scores.candidate_ids[p[0]], rules[p[1]].name)
            for p in picks]


def label_paper(paper: PaperRecord, rules: Sequence[Rule], one_to_one: bool = False) -> dict:
    """Sinh nội dung file nhãn auto của một bài.

    Mọi mục BibTeX đều có record: khớp thì ``matched`` + ``rule``,
    không luật nào khớp thì ``unresolved`` (KHÔNG phải no-match).
    """
    preds = predict_paper(score_paper(paper.entries, paper.candidates), rules, one_to_one)
    labels = []
    for entry, (pred, rule) in zip(paper.entries, preds):
        labels.append({
            "citation_key": entry.citation_key,
            "groundtruth_arxiv_id": pred,
            "label_status": MATCHED if pred is not None else UNRESOLVED,
            "annotator": None,
            "rule": rule,
            "note": "",
        })
    return {"arxiv_id": paper.arxiv_id, "label_source": AUTO, "labels": labels}
