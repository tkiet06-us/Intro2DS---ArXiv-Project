"""Chọn chính sách và mô hình M3 sao cho ít bị nhiễu (khắc phục winner's curse, review PR #17).

Valid-manual chỉ có khoảng 5 bài (~130 entry): mỗi entry đổi hạng làm MRR lệch ~0,008, nên thử
nhiều cấu hình rồi lấy cấu hình cao nhất dễ chọn nhầm cấu hình "may mắn". Module này:

1. **Gộp bằng chứng**: điểm chọn của một cấu hình là MRR@k trên *mọi entry* của
   (các bài Train-manual được giữ lại trong GroupKFold theo bài) ∪ (Valid-manual). Mỗi fold fit
   trên phần Train còn lại (bài auto luôn nằm trong phần fit), Valid dùng mô hình fit trên cả
   Train. Mọi cấu hình được chấm trên đúng cùng một tập entry nên so sánh theo cặp được.
2. **Bootstrap theo bài** (:func:`~src.m3_matching.evaluation.bootstrap_mrr_delta`): ước lượng
   sai số của hiệu MRR giữa hai cấu hình, lấy mẫu lại theo bài vì entry trong bài tương quan.
3. **Quy tắc 1-SE**: trong các cấu hình có điểm ``>= điểm cao nhất − SE(hiệu)``, chọn cấu
   hình *đơn giản nhất* (thứ tự chính sách A < B < C < D; mô hình logreg < lgbm < lgbm_rank).
4. **So với Naive baseline** trên cùng tập entry: mô hình phải thắng baseline (điểm) mới được
   chọn; khoảng tin cậy 90% của hiệu số cho biết mức thắng có ý nghĩa hay không.

Test không bao giờ được dùng ở đây.
"""
from __future__ import annotations

import hashlib
import logging
import math
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.m3_matching.data.labels import AUTO, MANUAL
from src.m3_matching.data.papers import Paper
from src.m3_matching.evaluation import K, bootstrap_mrr_delta
from src.m3_matching.modeling.batches import (
    EvalSet,
    build_eval_set,
    build_train_batch,
    entry_reciprocal_ranks,
)
from src.m3_matching.modeling.matching_model import MatchingModel
from src.m3_matching.modeling.models import NAIVE_NAME, ModelSpec
from src.m3_matching.modeling.policies import TrainPolicy

log = logging.getLogger("m3.train")

DEFAULT_CV_FOLDS = 5
DEFAULT_N_BOOT = 2000
#: Thứ tự độ phức tạp của mô hình (đơn giản trước) cho quy tắc 1-SE.
MODEL_ORDER: tuple[str, ...] = ("logreg", "lgbm", "lgbm_rank")


def fit_policy(spec: ModelSpec, papers: Sequence[Paper], policy: TrainPolicy) -> MatchingModel | None:
    """Fit ``spec`` trên ``papers`` với ``policy``; ``None`` nếu không đủ dữ liệu (thiếu dương/âm)."""
    batch = build_train_batch(papers, policy, spec.filled)
    if batch is None:
        return None
    model = spec.factory()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(batch)
    except ValueError as exc:  # ví dụ chỉ có một lớp nhãn
        log.warning("%s/%s: không fit được (%s)", spec.name, policy.label, exc)
        return None
    return model


def primary_group(papers: Sequence[Paper]) -> str:
    """Nhóm dùng để chọn: ``manual`` nếu Valid có bài manual, ngược lại ``auto``."""
    return MANUAL if any(p.partition == "valid" and p.source == MANUAL for p in papers) else AUTO


def manual_folds(train: Sequence[Paper], n_folds: int, seed: int = 0) -> list[list[Paper]]:
    """GroupKFold theo bài trên các bài manual của Train, chia ổn định theo ``sha1(seed:id)``.

    Trả ``[]`` nếu ``n_folds < 2`` hoặc có ít hơn 2 bài manual.
    """
    manual = sorted((p for p in train if p.partition == "train" and p.source == MANUAL),
                    key=lambda p: hashlib.sha1(f"{seed}:{p.arxiv_id}".encode()).hexdigest())
    n = min(n_folds, len(manual))
    if n < 2:
        return []
    return [manual[i::n] for i in range(n)]


@dataclass
class Evidence:
    """Reciprocal rank của từng entry trên tập chọn (``groups``: bài; ``parts``: ``cv`` | ``valid``)."""

    rr: np.ndarray
    groups: np.ndarray
    parts: np.ndarray

    @property
    def mrr(self) -> float:
        return float(self.rr.mean()) if self.rr.size else float("nan")

    def part_mrr(self, part: str) -> float:
        sel = self.parts == part
        return float(self.rr[sel].mean()) if sel.any() else float("nan")

    @property
    def n_groups(self) -> int:
        return int(np.unique(self.groups).size)


class SelectionPool:
    """Tập entry dùng để chọn: các fold CV trên Train-manual + Valid thuộc nhóm ``primary``."""

    def __init__(self, papers: Sequence[Paper], primary: str, cv_folds: int, seed: int) -> None:
        self.primary = primary
        self.train = [p for p in papers if p.partition == "train"]
        self.folds = manual_folds(self.train, cv_folds, seed) if primary == MANUAL else []
        self.valid = [p for p in papers if p.partition == "valid" and p.source == primary]
        self._cache: dict[tuple[int, bool], EvalSet] = {}

    def eval_set(self, i: int, filled: bool) -> EvalSet:
        """``i`` = chỉ số fold; ``-1`` = Valid."""
        key = (i, filled)
        if key not in self._cache:
            self._cache[key] = build_eval_set(self.valid if i < 0 else self.folds[i], filled)
        return self._cache[key]

    def _collect(self, parts: list[tuple[str, EvalSet, MatchingModel | None]], k: int) -> Evidence:
        rr, groups, tags = [], [], []
        for tag, es, model in parts:
            if es.batch is None:
                continue
            rr.append(entry_reciprocal_ranks(model, es, k))
            groups += es.arxiv_ids
            tags += [tag] * len(es.truth)
        return Evidence(np.concatenate(rr) if rr else np.zeros(0),
                        np.asarray(groups, dtype=object), np.asarray(tags, dtype=object))

    def evidence(self, spec: ModelSpec, policy: TrainPolicy, full_model: MatchingModel,
                 k: int = K) -> Evidence | None:
        """Bằng chứng của một cấu hình đã fit; ``None`` nếu một fold không fit được."""
        parts: list[tuple[str, EvalSet, MatchingModel | None]] = []
        for i, fold in enumerate(self.folds):
            es = self.eval_set(i, spec.filled)
            if es.batch is None:
                continue
            held = {p.arxiv_id for p in fold}
            model = fit_policy(spec, [p for p in self.train if p.arxiv_id not in held], policy)
            if model is None:
                return None
            parts.append(("cv", es, model))
        parts.append(("valid", self.eval_set(-1, spec.filled), full_model))
        return self._collect(parts, k)

    def fixed_evidence(self, model: MatchingModel, filled: bool, k: int = K) -> Evidence:
        """Bằng chứng của mô hình không huấn luyện (Naive baseline): cùng mô hình cho mọi phần."""
        parts = [("cv", self.eval_set(i, filled), model) for i in range(len(self.folds))]
        parts.append(("valid", self.eval_set(-1, filled), model))
        return self._collect(parts, k)


def _key(x: float) -> float:
    return float("-inf") if x is None or math.isnan(x) else x


def one_se_choice(cands: Sequence[tuple[str, Evidence]], *, n_boot: int = DEFAULT_N_BOOT,
                  seed: int = 0) -> tuple[str | None, list[dict[str, Any]]]:
    """Quy tắc 1-SE trên các ứng viên đã xếp *đơn giản trước*.

    Tìm ứng viên điểm cao nhất (hòa thì ứng viên đứng trước), tính SE bootstrap theo bài của hiệu
    (tốt nhất − ứng viên), rồi chọn ứng viên đứng trước nhất có ``điểm >= tốt nhất − SE``.
    Trả về ``(tên được chọn, bảng từng ứng viên)``.
    """
    if not cands:
        return None, []
    scores = [_key(ev.mrr) for _, ev in cands]
    b = int(np.argmax(scores))
    best_name, best_ev = cands[b]
    rows, chosen = [], None
    for name, ev in cands:
        if not np.array_equal(ev.groups, best_ev.groups):
            raise ValueError(f"{name} và {best_name} không được chấm trên cùng tập entry")
        if name == best_name or ev.rr.size == 0:
            d = dict(delta=0.0, se=0.0) if name == best_name else dict(delta=float("nan"), se=float("nan"))
        else:
            d = bootstrap_mrr_delta(best_ev.rr, ev.rr, ev.groups, n_boot=n_boot, seed=seed)
        within = name == best_name or (not math.isnan(d["se"]) and _key(ev.mrr) >= _key(best_ev.mrr) - d["se"])
        if within and chosen is None:
            chosen = name
        rows.append(dict(candidate=name, sel_mrr=ev.mrr, gap_to_best=d["delta"], se_gap=d["se"],
                         is_best=name == best_name, within_1se=bool(within)))
    for r in rows:
        r["chosen"] = r["candidate"] == chosen
    return chosen, rows


@dataclass
class SelectionResult:
    """Kết quả chọn: lưới cấu hình, mô hình đã fit trên cả Train, chính sách và mô hình cuối."""

    primary: str
    n_folds: int
    grid: list[dict[str, Any]] = field(default_factory=list)
    fitted: dict[tuple[str, str], MatchingModel] = field(default_factory=dict)
    evidence: dict[tuple[str, str], Evidence] = field(default_factory=dict)
    policy_table: list[dict[str, Any]] = field(default_factory=list)
    chosen: dict[str, str] = field(default_factory=dict)  # mô hình -> nhãn chính sách
    comparison: dict[str, dict[str, Any]] = field(default_factory=dict)  # mô hình -> so với baseline
    final: str = NAIVE_NAME
    baseline_evidence: Evidence | None = None


def run_selection(
    specs: Mapping[str, ModelSpec],
    papers: Sequence[Paper],
    policies: Sequence[TrainPolicy],
    *,
    cv_folds: int = DEFAULT_CV_FOLDS,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    k: int = K,
    on_config: Callable[[dict[str, Any]], None] | None = None,
) -> SelectionResult:
    """Fit lưới (mô hình × chính sách) trên Train, gom bằng chứng, chọn chính sách và mô hình cuối."""
    primary = primary_group(papers)
    pool = SelectionPool(papers, primary, cv_folds, seed)
    res = SelectionResult(primary=primary, n_folds=len(pool.folds))
    base_spec = specs[NAIVE_NAME]
    res.baseline_evidence = pool.fixed_evidence(base_spec.factory(), base_spec.filled, k)

    for spec in specs.values():
        if not spec.trainable:
            continue
        for pol in policies:
            t0 = time.perf_counter()
            model = fit_policy(spec, pool.train, pol)
            fit_s = time.perf_counter() - t0
            row: dict[str, Any] = dict(model=spec.name, policy=pol.label, auto_share=pol.auto_share,
                                       fitted=model is not None, fit_s=round(fit_s, 2))
            if model is not None:
                t1 = time.perf_counter()
                ev = pool.evidence(spec, pol, model, k)
                row["cv_s"] = round(time.perf_counter() - t1, 2)
                if ev is None:
                    row["fitted"] = False
                    log.warning("%s/%s: một fold CV không fit được, bỏ cấu hình", spec.name, pol.label)
                else:
                    res.fitted[(spec.name, pol.label)] = model
                    res.evidence[(spec.name, pol.label)] = ev
                    row.update(sel_mrr=ev.mrr, sel_cv_mrr=ev.part_mrr("cv"),
                               sel_valid_mrr=ev.part_mrr("valid"), sel_n_entries=int(ev.rr.size),
                               sel_n_papers=ev.n_groups)
            res.grid.append(row)
            if on_config is not None:
                on_config(row)

    # 1) Chính sách của từng mô hình: 1-SE theo thứ tự lưới (A < B < C < D).
    for spec in specs.values():
        cands = [(p.label, res.evidence[(spec.name, p.label)]) for p in policies
                 if (spec.name, p.label) in res.evidence]
        chosen, rows = one_se_choice(cands, n_boot=n_boot, seed=seed)
        if chosen is not None:
            res.chosen[spec.name] = chosen
        res.policy_table += [dict(model=spec.name, policy=r.pop("candidate"), **r) for r in rows]

    # 2) So từng mô hình (với chính sách đã chọn) với Naive baseline trên cùng tập entry.
    base = res.baseline_evidence
    for name, label in res.chosen.items():
        ev = res.evidence[(name, label)]
        d = bootstrap_mrr_delta(ev.rr, base.rr, ev.groups, n_boot=n_boot, seed=seed)
        beats = not math.isnan(d["delta"]) and d["delta"] > 0
        res.comparison[name] = dict(
            policy=label, sel_mrr=ev.mrr, baseline_sel_mrr=base.mrr, delta=d["delta"],
            ci90_lo=d["lo"], ci90_hi=d["hi"], p_delta_le_0=d["p_le_0"],
            beats_baseline=beats, significant=bool(beats and d["lo"] > 0),
        )

    # 3) Mô hình cuối: trong các mô hình thắng baseline, 1-SE theo độ phức tạp.
    winners = [n for n in sorted(res.comparison, key=lambda n: (MODEL_ORDER.index(n)
                                                                if n in MODEL_ORDER else len(MODEL_ORDER), n))
               if res.comparison[n]["beats_baseline"]]
    final, rows = one_se_choice([(n, res.evidence[(n, res.chosen[n])]) for n in winners],
                                n_boot=n_boot, seed=seed)
    within = {r["candidate"]: r["within_1se"] for r in rows}
    for n, c in res.comparison.items():
        c["within_1se_of_best"] = within.get(n, False)
    res.final = final or NAIVE_NAME
    return res
