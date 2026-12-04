"""Các bước giữa của pipeline M3: chia tập, lọc nhãn, tiền xử lý, dựng đặc trưng, lưới mô hình, đánh giá, xuất predictions.

``run_m3.main`` và notebook gọi lần lượt các hàm này.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.m3_matching.data.labels import MATCHED
from src.m3_matching.data.papers import Paper
from src.m3_matching.evaluation import K, write_predictions
from src.m3_matching.labeling import split as SP
from src.m3_matching.modeling.batches import (
    EvalCache,
    build_tensors,
    evaluate_with_stress,
)
from src.m3_matching.modeling.matching_model import MatchingModel
from src.m3_matching.modeling.models import NAIVE_NAME, ModelSpec
from src.m3_matching.modeling.policies import TrainPolicy
from src.m3_matching.modeling.selection import (
    DEFAULT_CV_FOLDS,
    DEFAULT_N_BOOT,
    SelectionResult,
    run_selection,
)
from src.m3_matching.pipeline.run_stats import REPORT_GROUPS, group_metrics
from src.m3_matching.pipeline.runlog import Progress
from src.m3_matching.pipeline.train import predict_rows
from src.m3_matching.preprocessing import prepare_papers, preprocess_stats

log = logging.getLogger("m3.run")

#: ``{tên: (mô hình, spec, nhãn chính sách)}`` của các mô hình đem đánh giá.
CandidateModels = dict[str, tuple[MatchingModel, ModelSpec, str]]


def make_run_split(
    label_files: Mapping[str, Mapping[str, Any]],
    ranges: Sequence[SP.MemberRange],
    *,
    seed: int = 42,
    min_auto_matched: int = 5,
    allow_missing_manual: bool = False,
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Split theo bài: manual/auto từ ``label_source``, thành viên từ dải ID trong config."""
    files = {aid: {"label_source": f["label_source"],
                   "n_matched": sum(r.status == MATCHED for r in f["records"])}
             for aid, f in label_files.items()}
    return SP.make_split(files, ranges=ranges, seed=seed, min_auto_matched=min_auto_matched,
                         allow_missing=allow_missing_manual)


def drop_unusable_labels(papers: Sequence[Paper]) -> pd.DataFrame:
    """Bỏ tại chỗ nhãn có ``citation_key`` ngoài bảng bibtex hoặc đáp án ngoài pool; trả bảng nhãn bị bỏ.

    Entry vẫn có dòng trong predictions, chỉ không có đáp án.
    """
    rows = []
    for p in papers:
        keys, pool = set(p.keys), set(p.candidate_ids)
        kept = []
        for r in p.label_records:
            if r.citation_key not in keys:
                reason = "citation_key không có trong bảng bibtex"
            elif r.groundtruth is not None and r.groundtruth not in pool:
                reason = "groundtruth ngoài pool references"
            else:
                kept.append(r)
                continue
            rows.append(dict(arxiv_id=p.arxiv_id, citation_key=r.citation_key, label_status=r.status,
                             groundtruth=r.groundtruth, reason=reason))
        p.label_records = kept
    return pd.DataFrame(rows, columns=["arxiv_id", "citation_key", "label_status", "groundtruth", "reason"])


def preprocess_papers(papers: Sequence[Paper], *, workers: int = 1, every_s: float = 30.0,
                      chunk: int = 100) -> pd.DataFrame:
    """Làm sạch entry và ứng viên của mọi bài theo từng lô, log tiến độ; trả bảng thống kê sau làm sạch."""
    prog = Progress(len(papers), "tiền xử lý văn bản (bài)", every_s)
    for i in range(0, len(papers), chunk):
        part = list(papers[i:i + chunk])
        prepare_papers(part, workers=workers)
        prog.tick(len(part))
    return preprocess_stats(papers)


def build_features(papers: Sequence[Paper], *, workers: int = 1, cache_dir: str | Path | None = None,
                   every_s: float = 30.0, chunk: int = 100) -> int:
    """Dựng tensor (m, n, 11) cho mọi bài theo từng lô, log tiến độ; trả về tổng số cặp."""
    prog = Progress(len(papers), "dựng tensor đặc trưng (bài)", every_s)
    n_pairs = 0
    for i in range(0, len(papers), chunk):
        part = list(papers[i:i + chunk])
        build_tensors(part, workers=workers, cache_dir=cache_dir)
        n_pairs += sum(p.tensor.shape[0] * p.tensor.shape[1] for p in part)
        prog.tick(len(part), f"{n_pairs:,} cặp")
    return n_pairs


def run_grid(
    specs: Mapping[str, ModelSpec],
    papers: Sequence[Paper],
    policies: Sequence[TrainPolicy],
    *,
    cv_folds: int = DEFAULT_CV_FOLDS,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 42,
    every_s: float = 30.0,
) -> tuple[pd.DataFrame, SelectionResult]:
    """Fit mọi (mô hình, chính sách) trên Train, chấm trên tập chọn (CV Train-manual + Valid) rồi chọn.

    Trả bảng lưới (kèm MRR từng nhóm trên Valid) và :class:`SelectionResult`; không dùng Test.
    """
    cache = EvalCache(papers)
    trainable = [s for s in specs.values() if s.trainable]
    prog = Progress(len(trainable) * len(policies), "lưới mô hình x chính sách (lần fit + CV)", every_s)

    def on_config(row: dict[str, Any]) -> None:
        log.info("  fit %-9s %-9s %s | fit %.1fs, CV %.1fs | MRR chọn=%s (CV=%s, Valid=%s, %s entry/%s bài)",
                 row["model"], row["policy"], "OK " if row["fitted"] else "BỎ", row["fit_s"], row.get("cv_s", 0.0),
                 _f(row.get("sel_mrr")), _f(row.get("sel_cv_mrr")), _f(row.get("sel_valid_mrr")),
                 row.get("sel_n_entries", "-"), row.get("sel_n_papers", "-"))
        prog.tick()

    sel = run_selection(specs, papers, policies, cv_folds=cv_folds, n_boot=n_boot, seed=seed, on_config=on_config)
    rows = []
    for row in sel.grid:
        r = dict(row)
        model = sel.fitted.get((row["model"], row["policy"]))
        if model is not None:
            r.update(group_metrics(evaluate_with_stress(model, specs[row["model"]].filled, cache, "valid"), "valid"))
        rows.append(r)
    return pd.DataFrame(rows), sel


def _f(x: Any) -> str:
    return "N/A" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def selection_table(sel: SelectionResult) -> pd.DataFrame:
    """Một dòng mỗi mô hình ML: chính sách được chọn, so với baseline trên tập chọn, mô hình cuối."""
    rows = [dict(model=n, primary=sel.primary, n_folds=sel.n_folds, **c, final=n == sel.final)
            for n, c in sel.comparison.items()]
    cols = ["model", "policy", "primary", "n_folds", "sel_mrr", "baseline_sel_mrr", "delta", "ci90_lo", "ci90_hi",
            "p_delta_le_0", "beats_baseline", "significant", "within_1se_of_best", "final"]
    return pd.DataFrame(rows, columns=cols)


def candidate_models(
    specs: Mapping[str, ModelSpec], sel: SelectionResult,
) -> CandidateModels:
    """Naive baseline và mỗi mô hình ML với chính sách đã chọn."""
    models: CandidateModels = {
        NAIVE_NAME: (specs[NAIVE_NAME].factory(), specs[NAIVE_NAME], "-")}
    for name, label in sel.chosen.items():
        models[name] = (sel.fitted[(name, label)], specs[name], label)
    return models


def evaluate_models(
    models: Mapping[str, tuple[MatchingModel, ModelSpec, str]],
    papers: Sequence[Paper],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """MRR Valid/Test theo ``REPORT_GROUPS``: ``(bảng theo nhóm, bảng theo bài, báo cáo thô)``."""
    cache = EvalCache(papers)
    rows, pubs = [], []
    reports: dict[str, dict[str, Any]] = {"valid": {}, "test": {}}
    for name, (model, spec, label) in models.items():
        for part in ("valid", "test"):
            rep = evaluate_with_stress(model, spec.filled, cache, part)
            reports[part][name] = rep
            for g in REPORT_GROUPS:
                r = rep.get(g, {})
                rows.append(dict(model=name, policy=label, partition=part, group=g, mrr=r.get("mrr"),
                                 n=r.get("n"), n_no_answer=r.get("n_no_answer"),
                                 hit1=r.get("hit@1"), **{f"hit{K}": r.get(f"hit@{K}")}))
            for pid, r in rep.get("by_publication", {}).items():
                pubs.append(dict(model=name, partition=part, arxiv_id=pid, source=r.get("source"),
                                 mrr=r.get("mrr"), n=r.get("n"), hit1=r.get("hit@1")))
    return pd.DataFrame(rows), pd.DataFrame(pubs), reports


def export_predictions(model: MatchingModel, spec: ModelSpec, papers: Sequence[Paper],
                       path: str | Path) -> pd.DataFrame:
    """Dự đoán top-5 cho MỌI entry của mọi bài, kiểm tra schema và đủ dòng, ghi Parquet; trả DataFrame."""
    rows = predict_rows(model, spec.filled, papers)
    table = write_predictions(path, rows, {p.arxiv_id: p.candidate_ids for p in papers},
                              {p.arxiv_id: p.partition for p in papers},
                              expected_keys={p.arxiv_id: p.keys for p in papers})
    return table.to_pandas()
