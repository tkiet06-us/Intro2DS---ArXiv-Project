"""Dựng tensor đặc trưng của từng bài và các ``RankingBatch`` cho huấn luyện, đánh giá."""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.m3_matching.data.labels import MANUAL, MATCHED
from src.m3_matching.data.papers import Paper
from src.m3_matching.evaluation import K, evaluate_ranking, mrr_report, reciprocal_ranks
from src.m3_matching.modeling import features as feat
from src.m3_matching.modeling.matching_model import MatchingModel, RankingBatch
from src.m3_matching.modeling.policies import TrainPolicy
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


#: Tầng của entry khi báo cáo: có ghi arXiv ID trong url/journal/doi/chuỗi thô hay không.
ID, NO_ID = "id", "no_id"
STRATA: tuple[str, ...] = (ID, NO_ID)
_ARXIV_COL = feat.FEATURE_NAMES.index("arxiv_id_in_fields")


def entry_has_arxiv_id(paper: Paper, row: int) -> bool:
    """Entry ``row`` có ghi arXiv ID: ``arxiv_id_in_fields`` thô khác NaN ở ít nhất một ứng viên."""
    if paper.tensor is None or paper.tensor.shape[1] == 0:
        return False
    return bool(np.any(~np.isnan(paper.tensor[row, :, _ARXIV_COL])))


@dataclass
class EvalSet:
    """Các entry matched của một nhóm bài (tập |Q| khi tính MRR). ``truth`` luôn là một arXiv ID.

    ``strata``: ``"id"`` nếu entry có ghi arXiv ID (feature ``arxiv_id_in_fields`` gần như giải
    quyết hộ), ``"no_id"`` nếu không (phản ánh khả năng khớp mờ thật).
    """

    batch: RankingBatch | None
    truth: list[str | None]
    sources: list[str]
    arxiv_ids: list[str]
    strata: list[str] = field(default_factory=list)


def build_eval_set(papers: Sequence[Paper], filled: bool) -> EvalSet:
    batches: list[RankingBatch] = []
    truth: list[str | None] = []
    sources: list[str] = []
    ids: list[str] = []
    strata: list[str] = []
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
        strata += [ID if entry_has_arxiv_id(p, i) else NO_ID for i in rows]
    return EvalSet(RankingBatch.concat(batches) if batches else None, truth, sources, ids, strata)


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


def mask_eval_batch(batch: RankingBatch, features: Sequence[str]) -> RankingBatch:
    """Che ``features`` (và cột ``composite_*`` phụ thuộc) ở MỌI query: dùng cho stress test."""
    cols = feat.columns_to_mask(list(features))
    return batch.with_features_masked(np.ones(batch.n_queries, dtype=bool), cols)


def evaluate_partition(model: MatchingModel, filled: bool, cache: EvalCache,
                       partition: str, k: int = K,
                       mask_features: Sequence[str] | None = None) -> dict[str, Any]:
    """MRR@k của ``partition``, tách theo nguồn nhãn, tầng id/no_id và theo bài.

    ``mask_features``: đặt NaN các feature này lúc đánh giá (stress test, ví dụ
    ``["arxiv_id_in_fields"]`` để đo khả năng khớp khi không dựa vào ID ghi sẵn).
    """
    es = cache.get(partition, filled)
    if es.batch is None:
        return mrr_report([], [], sources=[], arxiv_ids=[], strata=[], k=k)
    batch = mask_eval_batch(es.batch, mask_features) if mask_features else es.batch
    return evaluate_ranking(model, batch, es.truth, sources=es.sources,
                            arxiv_ids=es.arxiv_ids, strata=es.strata, k=k)


#: Feature bị che trong stress test lúc đánh giá (review PR #17, mục 2).
STRESS_MASK: tuple[str, ...] = ("arxiv_id_in_fields",)


def evaluate_with_stress(model: MatchingModel, filled: bool, cache: EvalCache,
                         partition: str, k: int = K) -> dict[str, Any]:
    """:func:`evaluate_partition` + nhóm ``masked_<nhóm>``: cùng tập entry nhưng che ``STRESS_MASK``.

    Stress test, không phải chỉ số chính: LightGBM đưa NaN vào nhánh "thiếu" đã học, nên kết
    quả xấp xỉ việc coi mọi entry như entry không ghi ID. Chỉ số tự nhiên là nhóm ``no_id``.
    """
    rep = evaluate_partition(model, filled, cache, partition, k)
    masked = evaluate_partition(model, filled, cache, partition, k, mask_features=STRESS_MASK)
    for g in ("overall", MANUAL, "auto"):
        if g in masked:
            rep[f"masked_{g}"] = masked[g]
    return rep


def entry_reciprocal_ranks(model: MatchingModel, es: EvalSet, k: int = K) -> np.ndarray:
    """Reciprocal rank của từng entry trong ``es`` (cùng thứ tự ``es.truth``)."""
    if es.batch is None:
        return np.zeros(0)
    return reciprocal_ranks([list(r) for r in model.rank_ids(es.batch, k)], es.truth, k)


def auto_row_weight(n_manual: int, n_auto: int, auto_share: float) -> float:
    """Trọng số một entry auto để tổng trọng số auto = ``auto_share`` × tổng trọng số manual.

    Manual mỗi entry 1.0. Không có entry manual (chế độ chỉ có nhãn auto) thì auto nhận 1.0.
    """
    if n_auto == 0:
        return 0.0
    if n_manual == 0:
        return 1.0
    return float(auto_share) * n_manual / n_auto


def build_train_batch(papers: Sequence[Paper], policy: TrainPolicy, filled: bool) -> RankingBatch | None:
    """Batch huấn luyện: chỉ các cặp matched của bài Train; ``None`` nếu không có hàng nào.

    Manual matched trọng số 1.0 mỗi entry. Auto matched (khi ``include_auto_matched``) trọng số
    :func:`auto_row_weight`, tức tổng trọng số auto = ``policy.auto_share`` × tổng manual, tính
    trên chính các bài được đưa vào (mỗi fold CV tự tính lại). Entry no-match / unresolved
    không phải nhãn nên bị bỏ qua. Feature trùng luật được che theo ``policy.mask_columns``.
    """
    per_paper: list[tuple[Paper, list[int], list[str | None], list[bool], list[str | None]]] = []
    n_manual = n_auto = 0
    for p in papers:
        if p.partition != "train":  # chốt chặn rò rỉ: Valid/Test không bao giờ vào huấn luyện
            continue
        if not p.candidates:  # pool rỗng: không có cặp nào để học
            continue
        index = {k: i for i, k in enumerate(p.keys)}
        rows, gold, is_auto, row_rules = [], [], [], []
        for rec in p.label_records:
            i = index.get(rec.citation_key)
            if i is None:
                continue
            if rec.status != MATCHED:  # no-match / unresolved: không phải nhãn
                continue
            if p.source == MANUAL:
                auto, rule = False, None
            elif policy.include_auto_matched:
                auto, rule = True, rec.rule
            else:
                continue
            rows.append(i)
            gold.append(rec.groundtruth)
            is_auto.append(auto)
            row_rules.append(rule)
        if rows:
            per_paper.append((p, rows, gold, is_auto, row_rules))
            n_auto += sum(is_auto)
            n_manual += len(is_auto) - sum(is_auto)
    if not per_paper:
        return None
    w_auto = auto_row_weight(n_manual, n_auto, policy.auto_share)
    batches: list[RankingBatch] = []
    rules: list[str | None] = []
    for p, rows, gold, is_auto, row_rules in per_paper:
        weights = [w_auto if a else 1.0 for a in is_auto]
        batches.append(rows_batch(p, rows, filled, y_gold=gold, weights=weights))
        rules += row_rules
    batch = RankingBatch.concat(batches)
    groups: dict[tuple[str, ...], list[int]] = {}
    for q, rule in enumerate(rules):
        cols = feat.columns_to_mask(policy.mask_columns(rule)) if policy.mask_columns(rule) else []
        if cols:
            groups.setdefault(tuple(cols), []).append(q)
    for cols, qs in groups.items():
        sel = np.zeros(batch.n_queries, dtype=bool)
        sel[qs] = True
        batch = batch.with_features_masked(sel, list(cols))
    return batch
