"""Gán nhãn tự động bằng luật cổ điển (regex arXiv ID, độ giống tiêu đề) và đo precision/recall của luật.

Chạy: ``python -m src.m3_matching.labeling.auto_label {evaluate,label,audit}``.
"""

from src.m3_matching.labeling.auto_label.cli import (
    _cmd_audit,
    _cmd_evaluate,
    _cmd_label,
    _paper_dirs,
    _read_ids,
    _rule_counts,
    build_parser,
    load_scored,
    logger,
    main,
    write_report,
)
from src.m3_matching.labeling.auto_label.evaluation import (
    Gold,
    RuleReport,
    evaluate_rules,
    gold_from_labels,
    select_rules,
    silver_gold,
)
from src.m3_matching.labeling.auto_label.predict import label_paper, predict_paper
from src.m3_matching.labeling.auto_label.rules import (
    ARXIV_RULE,
    AUTHOR_MODES,
    METRICS,
    RULES_NAME,
    TARGET_PRECISION,
    Rule,
    default_rules,
    rule_grid,
)
from src.m3_matching.labeling.auto_label.scoring import (
    PaperScores,
    _compact,
    _entry_ids,
    _similarity,
    _title,
    score_paper,
)

__all__ = [
    "ARXIV_RULE",
    "AUTHOR_MODES",
    "METRICS",
    "RULES_NAME",
    "TARGET_PRECISION",
    "Gold",
    "PaperScores",
    "Rule",
    "RuleReport",
    "build_parser",
    "default_rules",
    "evaluate_rules",
    "gold_from_labels",
    "label_paper",
    "load_scored",
    "main",
    "predict_paper",
    "rule_grid",
    "score_paper",
    "select_rules",
    "silver_gold",
    "write_report",
    "_cmd_audit",
    "_cmd_evaluate",
    "_cmd_label",
    "_paper_dirs",
    "_read_ids",
    "_rule_counts",
    "logger",
    "_compact",
    "_entry_ids",
    "_similarity",
    "_title",
]
