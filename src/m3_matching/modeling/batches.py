"""Dựng tensor đặc trưng của từng bài và các ``RankingBatch`` cho huấn luyện, đánh giá."""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.m3_matching.data.labels import MANUAL, MATCHED
from src.m3_matching.data.papers import Paper
from src.m3_matching.evaluation import K, evaluate_ranking, mrr_report
from src.m3_matching.modeling import features as feat
from src.m3_matching.modeling.matching_model import MatchingModel, RankingBatch
from src.m3_matching.modeling.policies import RULE_MASK_FEATURES, TrainPolicy
from src.schemas import Bibtex, Reference

# Giữ tên logger cũ của train.py để log không đổi.
log = logging.getLogger("m3.train")


def _features_fingerprint() -> str:
    return hashlib.sha1(Path(feat.__file__).read_bytes()).hexdigest()[:12]


def _tensor_job(job: tuple[str, list[Bibtex], list[Reference], list[str | None] | None]):
    aid, entries, cands, raws = job
    return aid, feat.build_feature_matrix(entries, cands, raws, fill_missing=False)


def build_tensors(
    papers: Sequence[Paper], workers: int = 1, cache_dir: str | Path | None = None
) -> None:
    """Điền ``paper.tensor`` = ``build_feature_matrix`` trên TOÀN BỘ entry và pool của bài.

    Hạng theo cột (``composite_col_rank_in_paper``) so entry với mọi entry khác của bài, nên phải
    dùng cả entry chưa gán nhãn. Cache theo nội dung + mã nguồn features.py,
    nên đổi features.py tự vô hiệu cache cũ.
    """
    fp = _features_fingerprint()
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    def key_of(p: Paper) -> str:
        blob = repr((fp, feat.FEATURE_NAMES, p.entries, p.candidates, p.raw_texts)).encode()
        return hashlib.sha1(blob).hexdigest()

    todo: list[Paper] = []
    for p in papers:
        f = cache / f"{key_of(p)}.npy" if cache else None
        if f is not None and f.exists():
            p.tensor = np.load(f)
        else:
            todo.append(p)
    jobs = [(p.arxiv_id, p.entries, p.candidates, p.raw_texts) for p in todo]
    by_id = {p.arxiv_id: p for p in todo}
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = pool.map(_tensor_job, jobs, chunksize=max(1, len(jobs) // (workers * 4)))
            for aid, t in results:
                by_id[aid].tensor = t
    else:
        for job in jobs:
            aid, t = _tensor_job(job)
            by_id[aid].tensor = t
    if cache:
        for p in todo:
            np.save(cache / f"{key_of(p)}.npy", p.tensor)
    log.info("đã dựng ma trận đặc trưng cho %d bài (%d tính mới)", len(papers), len(todo))


def _view(paper: Paper, filled: bool) -> np.ndarray:
    if paper.tensor is None:
        raise RuntimeError(f"bài {paper.arxiv_id} chưa có tensor; gọi build_tensors trước")
    return feat.fill_missing_features(paper.tensor) if filled else paper.tensor


def rows_batch(
    paper: Paper,
    rows: Sequence[int],
    filled: bool,
    y_gold: Sequence[str | None] | None = None,
    weights: Sequence[float] | None = None,
) -> RankingBatch:
    """Batch của các hàng entry ``rows`` trong bài: mỗi hàng một query, pool là cả bài."""
    ids = paper.candidate_ids
    n, r = len(ids), len(rows)
    T = _view(paper, filled)[list(rows)]
    X = T.reshape(r * n, T.shape[-1])
    y = None
    if y_gold is not None:
        pool = np.array(ids, dtype=object)
        y = np.concatenate([(pool == g).astype(float) if g is not None else np.zeros(n)
                            for g in y_gold]) if r else np.zeros(0)
    w = None if weights is None else np.repeat(np.asarray(weights, dtype=float), n)
    return RankingBatch(
        X=X, groups=np.full(r, n, dtype=np.intp), y=y, sample_weight=w,
        candidate_ids=np.tile(np.array(ids, dtype=object), r),
        query_ids=[(paper.arxiv_id, paper.keys[i]) for i in rows],
        feature_names=feat.FEATURE_NAMES,
    )


@dataclass
class EvalSet:
    """Các entry matched của một nhóm bài (tập |Q| khi tính MRR). ``truth`` luôn là một arXiv ID."""

    batch: RankingBatch | None
    truth: list[str | None]
    sources: list[str]
    arxiv_ids: list[str]


def build_eval_set(papers: Sequence[Paper], filled: bool) -> EvalSet:
    batches: list[RankingBatch] = []
    truth: list[str | None] = []
    sources: list[str] = []
    ids: list[str] = []
    for p in papers:
        index = {k: i for i, k in enumerate(p.keys)}
        rows, gold = [], []
        for rec in p.label_records:
            # Chỉ nhãn matching là sample hợp lệ; no-match / unresolved không vào |Q|.
            if rec.status == MATCHED and rec.citation_key in index:
                rows.append(index[rec.citation_key])
                gold.append(rec.groundtruth)
        if not rows:
            continue
        batches.append(rows_batch(p, rows, filled, y_gold=gold))
        truth += gold
        sources += [p.source] * len(rows)
        ids += [p.arxiv_id] * len(rows)
    return EvalSet(RankingBatch.concat(batches) if batches else None, truth, sources, ids)


class EvalCache:
    """Dựng EvalSet theo (partition, view) một lần."""

    def __init__(self, papers: Sequence[Paper]) -> None:
        self.papers = list(papers)
        self._cache: dict[tuple[str, bool], EvalSet] = {}

    def get(self, partition: str, filled: bool) -> EvalSet:
        key = (partition, filled)
        if key not in self._cache:
            self._cache[key] = build_eval_set([p for p in self.papers if p.partition == partition], filled)
        return self._cache[key]


def evaluate_partition(model: MatchingModel, filled: bool, cache: EvalCache,
                       partition: str, k: int = K) -> dict[str, Any]:
    es = cache.get(partition, filled)
    if es.batch is None:
        return mrr_report([], [], sources=[], arxiv_ids=[], k=k)
    return evaluate_ranking(model, es.batch, es.truth, sources=es.sources,
                            arxiv_ids=es.arxiv_ids, k=k)


def build_train_batch(papers: Sequence[Paper], policy: TrainPolicy, filled: bool) -> RankingBatch | None:
    """Batch huấn luyện: chỉ các cặp matched của bài Train; ``None`` nếu không có hàng nào.

    Manual matched trọng số 1.0; auto matched (khi ``include_auto_matched``) trọng số
    ``policy.w_auto``. Entry no-match / unresolved không phải nhãn nên bị bỏ qua.
    """
    batches: list[RankingBatch] = []
    rules: list[str | None] = []
    for p in papers:
        if p.partition != "train":  # chốt chặn rò rỉ: Valid/Test không bao giờ vào huấn luyện
            continue
        if not p.candidates:  # pool rỗng: không có cặp nào để học
            continue
        index = {k: i for i, k in enumerate(p.keys)}
        rows, gold, weights, row_rules = [], [], [], []
        for rec in p.label_records:
            i = index.get(rec.citation_key)
            if i is None:
                continue
            if rec.status != MATCHED:  # no-match / unresolved: không phải nhãn
                continue
            if p.source == MANUAL:
                w, rule = 1.0, None
            elif policy.include_auto_matched:
                w, rule = policy.w_auto, rec.rule
            else:
                continue
            rows.append(i)
            gold.append(rec.groundtruth)
            weights.append(w)
            row_rules.append(rule)
        if rows:
            batches.append(rows_batch(p, rows, filled, y_gold=gold, weights=weights))
            rules += row_rules
    if not batches:
        return None
    batch = RankingBatch.concat(batches)
    if policy.mask_rule_features:
        arr = np.array(rules, dtype=object)
        for rule, cols in RULE_MASK_FEATURES.items():
            sel = arr == rule
            if sel.any():
                batch = batch.with_features_masked(sel, feat.columns_to_mask(cols))
    return batch
