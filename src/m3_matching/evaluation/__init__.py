"""Đánh giá M3: MRR@5 (``metrics``) và bảng ``predictions`` (``predictions``)."""
from src.m3_matching.evaluation.metrics import (
    PARTITIONS,
    SOURCES,
    BaselineNotBeatenError,
    K,
    bootstrap_mrr_delta,
    compare_with_baseline,
    evaluate_ranking,
    format_results_table,
    is_valid_arxiv_id,
    mrr,
    mrr_at_k,
    mrr_report,
    reciprocal_ranks,
)
from src.m3_matching.evaluation.predictions import (
    CAND_COLUMNS,
    PREDICTIONS_SCHEMA,
    make_prediction,
    prediction_candidates,
    predictions_table,
    read_predictions,
    read_predictions_json,
    validate_predictions,
    write_predictions,
    write_predictions_json,
)
from src.schemas import Prediction

__all__ = [
    "K", "PARTITIONS", "SOURCES", "PREDICTIONS_SCHEMA", "CAND_COLUMNS", "Prediction",
    "make_prediction", "prediction_candidates",
    "BaselineNotBeatenError", "bootstrap_mrr_delta", "reciprocal_ranks", "mrr_at_k", "mrr", "mrr_report",
    "evaluate_ranking", "compare_with_baseline", "format_results_table",
    "predictions_table", "validate_predictions", "write_predictions", "read_predictions",
    "write_predictions_json", "read_predictions_json",
    "is_valid_arxiv_id",
]
