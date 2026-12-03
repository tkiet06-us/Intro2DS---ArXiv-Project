"""MRR@k: |Q| chỉ gồm entry có đáp án (matched); so sánh với Naive baseline.

Chỉ đo, không chọn mô hình; Test không được dùng để chọn.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.m3_matching.data.labels import AUTO, MANUAL

K = 5
PARTITIONS: tuple[str, ...] = ("train", "valid", "test")
SOURCES: tuple[str, ...] = (MANUAL, AUTO)

# ID chuẩn: dạng mới 2310.12345 hoặc cũ hep-th/9901001 (không hậu tố version).
_NEW_ID = re.compile(r"^\d{4}\.\d{4,5}$")
_OLD_ID = re.compile(r"^[a-z][a-z\-]*(\.[A-Za-z]{2})?/\d{7}$")


def is_valid_arxiv_id(value: object) -> bool:
    """True nếu ``value`` là arXiv ID chuẩn (không có tiền tố ``arXiv:`` hay hậu tố ``vN``)."""
    return isinstance(value, str) and bool(_NEW_ID.match(value) or _OLD_ID.match(value))


def reciprocal_ranks(
    predicted: Sequence[Sequence[str | None]], truth: Sequence[str | None], k: int = K
) -> np.ndarray:
    """Reciprocal rank của từng entry: ``1/hạng`` trong top-k, ngược lại 0.

    ``truth[i] is None`` (không có đáp án) luôn cho 0, kể cả khi ``predicted[i]`` có ô ``None``
    (hai ``None`` không được coi là khớp nhau).
    """
    if len(predicted) != len(truth):
        raise ValueError(f"predicted ({len(predicted)}) và truth ({len(truth)}) khác độ dài")
    if k < 1:
        raise ValueError("k phải >= 1")
    out = np.zeros(len(truth), dtype=np.float64)
    for i, (cands, gold) in enumerate(zip(predicted, truth)):
        if gold is None:
            continue
        for rank, cand in enumerate(list(cands)[:k], start=1):
            if cand is not None and str(cand) == str(gold):
                out[i] = 1.0 / rank
                break
    return out


def mrr_at_k(
    predicted: Sequence[Sequence[str | None]],
    truth: Sequence[str | None],
    k: int = K,
    select: Sequence[bool] | None = None,
) -> float:
    """MRR@k trên các entry được chọn **có đáp án** (``truth`` khác ``None``).

    Entry ``truth is None`` không thuộc |Q| nên bị bỏ khỏi cả tử lẫn mẫu số. Trả ``nan`` (N/A)
    nếu không còn entry nào.
    """
    rr = reciprocal_ranks(predicted, truth, k)
    keep = np.array([t is not None for t in truth], dtype=bool)
    if select is not None:
        sel = np.asarray(select, dtype=bool)
        if sel.shape != rr.shape:
            raise ValueError("select phải có một phần tử cho mỗi entry")
        keep &= sel
    rr = rr[keep]
    return float(rr.mean()) if rr.size else float("nan")


def mrr(ranked: Sequence[Sequence[str | None]], truth: Sequence[str | None], k: int = K) -> float:
    """Tương thích bản cũ: ``mrr(ranked, truth)``. Entry ``None`` không thuộc |Q|."""
    return mrr_at_k(ranked, truth, k)


def _summary(rr: np.ndarray, answerable: np.ndarray, k: int) -> dict[str, Any]:
    """Chỉ số của một nhóm entry. ``n`` = |Q| = số entry có đáp án; entry không có đáp án chỉ
    được đếm ở ``n_no_answer``, không ảnh hưởng ``mrr``/``hit@*``."""
    q = rr[answerable]
    n = int(q.size)
    nan = float("nan")
    return {
        "mrr": float(q.mean()) if n else nan,
        "n": n,
        "n_no_answer": int(rr.size - n),
        f"hit@{k}": float((q > 0).mean()) if n else nan,
        "hit@1": float((q == 1.0).mean()) if n else nan,
    }


def mrr_report(
    predicted: Sequence[Sequence[str | None]],
    truth: Sequence[str | None],
    *,
    sources: Sequence[str] | None = None,
    arxiv_ids: Sequence[str] | None = None,
    strata: Sequence[str] | None = None,
    k: int = K,
) -> dict[str, Any]:
    """Báo cáo MRR@k: chung, theo nguồn nhãn (manual/auto), theo tầng và theo từng bài.

    ``strata`` (ví dụ ``"id"`` / ``"no_id"``: entry có ghi arXiv ID hay không) thêm các nhóm
    ``<tầng>`` và ``<nguồn>_<tầng>`` (``manual_no_id``...). Entry có ID gần như được feature
    ``arxiv_id_in_fields`` giải hộ, nên ``manual_no_id`` phản ánh khả năng khớp mờ thật.
    """
    rr = reciprocal_ranks(predicted, truth, k)
    answerable = np.array([t is not None for t in truth], dtype=bool)
    report: dict[str, Any] = {"k": k, "overall": _summary(rr, answerable, k)}

    if sources is not None:
        src = np.asarray(list(sources))
        if src.shape != rr.shape:
            raise ValueError("sources phải có một phần tử cho mỗi entry")
        unknown = set(src.tolist()) - set(SOURCES)
        if unknown:
            raise ValueError(f"sources chỉ nhận {SOURCES}, nhận được {sorted(unknown)}")
        for name in SOURCES:
            sel = src == name
            report[name] = _summary(rr[sel], answerable[sel], k)

    if arxiv_ids is not None:
        ids = np.asarray(list(arxiv_ids), dtype=object)
        if ids.shape != rr.shape:
            raise ValueError("arxiv_ids phải có một phần tử cho mỗi entry")
        by_pub: dict[str, Any] = {}
        for pid in dict.fromkeys(ids.tolist()):
            sel = ids == pid
            row = _summary(rr[sel], answerable[sel], k)
            if sources is not None:
                row["source"] = str(np.asarray(list(sources))[sel][0])
            by_pub[str(pid)] = row
        report["by_publication"] = by_pub

    if strata is not None:
        st = np.asarray(list(strata), dtype=object)
        if st.shape != rr.shape:
            raise ValueError("strata phải có một phần tử cho mỗi entry")
        names = list(dict.fromkeys(st.tolist()))
        for name in names:
            sel = st == name
            report[str(name)] = _summary(rr[sel], answerable[sel], k)
            if sources is not None:
                src = np.asarray(list(sources))
                for s_name in SOURCES:
                    both = sel & (src == s_name)
                    report[f"{s_name}_{name}"] = _summary(rr[both], answerable[both], k)
    return report


def evaluate_ranking(
    model: Any,
    batch: Any,
    truth: Sequence[str | None],
    *,
    sources: Sequence[str] | None = None,
    arxiv_ids: Sequence[str] | None = None,
    strata: Sequence[str] | None = None,
    k: int = K,
) -> dict[str, Any]:
    """Xếp hạng ``batch`` bằng ``model.rank_ids`` rồi tính :func:`mrr_report`.

    ``batch`` là ``RankingBatch`` có ``candidate_ids`` (mỗi query là một entry có đáp án,
    pool là toàn bộ reference của bài; **không** lấy mẫu). ``truth`` cùng thứ tự query.
    """
    if batch.n_queries != len(truth):
        raise ValueError(f"batch có {batch.n_queries} query nhưng truth có {len(truth)}")
    predicted = [list(row) for row in model.rank_ids(batch, k)]
    return mrr_report(predicted, truth, sources=sources, arxiv_ids=arxiv_ids, strata=strata, k=k)


def bootstrap_mrr_delta(
    rr_a: Sequence[float],
    rr_b: Sequence[float],
    groups: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.10,
) -> dict[str, float]:
    """Bootstrap theo cặp, lấy mẫu lại theo NHÓM (bài báo): MRR(a) − MRR(b) trên cùng các entry.

    Các entry trong một bài tương quan với nhau, nên đơn vị lấy mẫu là bài chứ không phải entry.
    Mỗi lần lấy mẫu: chọn có hoàn lại ``n_bai`` bài, MRR = tổng rr / tổng số entry của các bài đó.
    Trả về ``delta`` (trên dữ liệu gốc), ``se`` (độ lệch chuẩn bootstrap), ``lo``/``hi`` (khoảng
    tin cậy ``1 − alpha``) và ``p_le_0`` (tỉ lệ lần lấy mẫu có delta <= 0).
    """
    a = np.asarray(rr_a, dtype=np.float64)
    b = np.asarray(rr_b, dtype=np.float64)
    g = np.asarray(list(groups), dtype=object)
    if not (a.shape == b.shape == g.shape):
        raise ValueError("rr_a, rr_b, groups phải cùng độ dài")
    nan = float("nan")
    if a.size == 0:
        return dict(delta=nan, se=nan, lo=nan, hi=nan, p_le_0=nan, n_groups=0)
    names, inv = np.unique(g, return_inverse=True)
    d_sum = np.bincount(inv, weights=a - b, minlength=names.size)
    cnt = np.bincount(inv, minlength=names.size).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, names.size, size=(n_boot, names.size))
    deltas = d_sum[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    return dict(
        delta=float((a - b).mean()),
        se=float(deltas.std(ddof=1)) if n_boot > 1 else 0.0,
        lo=float(np.quantile(deltas, alpha / 2)),
        hi=float(np.quantile(deltas, 1 - alpha / 2)),
        p_le_0=float((deltas <= 0).mean()),
        n_groups=int(names.size),
    )


class BaselineNotBeatenError(RuntimeError):
    """Mô hình không thắng Naive baseline trên nhóm chính."""


def compare_with_baseline(
    reports: Mapping[str, Mapping[str, Any]],
    baseline: str = "baseline",
    *,
    primary: str = "manual",
    margin: float = 0.0,
    raise_if_not: bool = False,
) -> dict[str, dict[str, Any]]:
    """Mỗi mô hình có thắng Naive baseline không?

    Mô hình ML chỉ có giá trị nếu MRR@k của nó **lớn hơn** baseline (hơn ít nhất ``margin``)
    trên nhóm ``primary`` (mặc định bài manual). Chỉ gọi trên báo cáo Valid hoặc
    cross-validation khi *chọn* mô hình; báo cáo Test chỉ để công bố kết quả.
    """
    if baseline not in reports:
        raise KeyError(f"thiếu báo cáo của baseline '{baseline}'")
    base = reports[baseline].get(primary, {}).get("mrr", float("nan"))
    out: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    for name, rep in reports.items():
        if name == baseline:
            continue
        cur = rep.get(primary, {}).get("mrr", float("nan"))
        row: dict[str, Any] = {"mrr": cur, "baseline_mrr": base}
        if math.isnan(cur) or math.isnan(base):
            row.update(delta=float("nan"), beats_baseline=None,
                       verdict=f"{name}: chưa kết luận (nhóm '{primary}' là N/A)")
        else:
            beats = bool(cur > base + margin)
            row.update(
                delta=cur - base, beats_baseline=beats,
                verdict=(f"{name}: {'THẮNG' if beats else 'KHÔNG thắng'} Naive baseline trên "
                         f"'{primary}' (MRR {cur:.4f} so với {base:.4f}, chênh {cur - base:+.4f})"),
            )
            if not beats:
                failed.append(row["verdict"])
        out[name] = row
    if raise_if_not and failed:
        raise BaselineNotBeatenError("; ".join(failed))
    return out


def _fmt(x: float) -> str:
    return "N/A" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def format_results_table(
    reports: Mapping[str, Mapping[str, Any]],
    groups: Sequence[str] = ("overall", "manual", "auto"),
    metric: str = "mrr",
) -> str:
    """Bảng markdown: mỗi hàng một mô hình, mỗi cột một nhóm (kèm |Q|)."""
    first = next(iter(reports.values()), {})
    groups = [g for g in groups if g in first]
    head = "| Mô hình | " + " | ".join(f"{g} (|Q|={first[g]['n']})" for g in groups) + " |"
    sep = "|---|" + "---|" * len(groups)
    rows = [f"| {name} | " + " | ".join(_fmt(rep[g][metric]) for g in groups) + " |"
            for name, rep in reports.items()]
    return "\n".join([head, sep, *rows])
