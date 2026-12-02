"""Bảng thống kê xuất ra CSV ở từng bước của ``run_m3`` (dữ liệu, split, nhãn, feature, lỗi)."""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.m3_matching.data.labels import AUTO, MANUAL, MATCHED
from src.m3_matching.data.papers import Paper
from src.m3_matching.evaluation import K
from src.m3_matching.labeling.label_checks import check_labels
from src.m3_matching.modeling import features as feat
from src.m3_matching.modeling.batches import build_train_batch
from src.m3_matching.modeling.matching_model import MatchingModel
from src.m3_matching.modeling.models import ModelSpec
from src.m3_matching.modeling.policies import RULE_MASK_FEATURES, TrainPolicy

#: Nhóm entry trong báo cáo MRR: tất cả, bài gán tay, bài gán tự động.
REPORT_GROUPS: tuple[str, ...] = ("overall", MANUAL, AUTO)


def _missing_rate(col: pd.Series) -> float:
    def empty(v: Any) -> bool:
        if v is None:
            return True
        if isinstance(v, float) and math.isnan(v):
            return True
        if isinstance(v, str):
            return not v.strip()
        if isinstance(v, (list, tuple, np.ndarray)):
            return len(v) == 0
        try:
            return bool(pd.isna(v))
        except (TypeError, ValueError):
            return False
    return float(col.map(empty).mean()) if len(col) else float("nan")


def data_stats(bib: pd.DataFrame, ref: pd.DataFrame,
               label_files: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """Bảng dài (nhóm, chỉ số, giá trị): kích thước bảng, tỉ lệ thiếu từng cột, thống kê nhãn."""
    rows: list[dict[str, Any]] = []
    for name, df, cols in (("bibtex", bib, ["title", "authors", "year", "doi", "journal", "url"]),
                           ("references", ref, ["ref_title", "ref_authors", "ref_submission_date"])):
        rows.append(dict(group=name, metric="so_dong", value=len(df)))
        rows.append(dict(group=name, metric="so_bai", value=int(df["arxiv_id"].nunique()) if len(df) else 0))
        per_paper = df.groupby("arxiv_id").size() if len(df) else pd.Series(dtype=float)
        rows.append(dict(group=name, metric="trung_binh_moi_bai", value=round(float(per_paper.mean()), 2)
                         if len(per_paper) else float("nan")))
        rows.append(dict(group=name, metric="lon_nhat_moi_bai", value=int(per_paper.max()) if len(per_paper) else 0))
        for c in cols:
            if c in df.columns:
                rows.append(dict(group=name, metric=f"ti_le_thieu_{c}", value=round(_missing_rate(df[c]), 4)))
    for src in (MANUAL, AUTO):
        files = [f for f in label_files.values() if f["label_source"] == src]
        rows.append(dict(group=f"nhan_{src}", metric="so_bai", value=len(files)))
        status: dict[str, int] = {}
        for f in files:
            for r in f["records"]:
                status[r.status] = status.get(r.status, 0) + 1
        for st, n in sorted(status.items()):
            rows.append(dict(group=f"nhan_{src}", metric=f"so_entry_{st}", value=n))
    return pd.DataFrame(rows)


def split_summary(split: Mapping[str, Mapping[str, str]]) -> pd.DataFrame:
    """Số bài theo thành viên x partition x nguồn nhãn (dạng bảng rộng)."""
    df = pd.DataFrame([dict(member=v["member"], partition=v["partition"], source=v["label_source"])
                       for v in split.values()])
    if df.empty:
        return df
    wide = (df.groupby(["member", "partition", "source"]).size()
              .unstack(["partition", "source"], fill_value=0))
    order = [(p, s) for p in ("train", "valid", "test") for s in (MANUAL, AUTO)]
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(order), fill_value=0)
    wide.columns = [f"{p}_{s}" for p, s in wide.columns]
    wide.loc["TONG"] = wide.sum()
    return wide.reset_index()


def label_issues(papers: Sequence[Paper], members: int, *,
                 allow_missing_manual: bool = False) -> pd.DataFrame:
    """Phân loại lỗi của ``train.check_labels``.

    Cột ``kind``: ``thieu_manual`` (split/quota vì chưa đủ bài manual; được bỏ qua khi
    ``allow_missing_manual``), ``split`` (lỗi chia tập khác), ``du_lieu`` (nhãn trỏ tới entry hay
    reference không có trong bảng...). Cột ``fatal`` cho biết lỗi có làm dừng lệnh không
    (``du_lieu`` chỉ dừng khi chạy ``--strict``, xem :func:`main`).
    """
    errors = check_labels(papers, members=members, enforce_quota=not allow_missing_manual)
    rows = []
    for e in errors:
        if e.startswith(("split:", "quota:")):
            kind = "thieu_manual" if "manual" in e else "split"
            fatal = not (kind == "thieu_manual" and allow_missing_manual)
        else:
            kind, fatal = "du_lieu", False
        rows.append(dict(kind=kind, fatal=fatal, message=e))
    return pd.DataFrame(rows, columns=["kind", "fatal", "message"])


def _train_pair_features(papers: Sequence[Paper]) -> tuple[np.ndarray, np.ndarray]:
    """Vector feature thô của cặp đúng và cặp sai, chỉ lấy hàng entry matched của bài Train."""
    pos, neg = [], []
    for p in papers:
        if p.partition != "train" or p.tensor is None or not p.candidates:
            continue
        index = {k: i for i, k in enumerate(p.keys)}
        ids = np.array(p.candidate_ids, dtype=object)
        for r in p.label_records:
            i = index.get(r.citation_key)
            if r.status != MATCHED or i is None:
                continue
            hit = ids == r.groundtruth
            pos.append(p.tensor[i][hit])
            neg.append(p.tensor[i][~hit])
    nf = len(feat.FEATURE_NAMES)
    P = np.concatenate(pos) if pos else np.empty((0, nf))
    N = np.concatenate(neg) if neg else np.empty((0, nf))
    return P, N


def _feature_row(name: str, pos: np.ndarray, neg: np.ndarray) -> dict[str, Any]:
    pm = np.nanmean(pos) if len(pos) else np.nan
    nm = np.nanmean(neg) if len(neg) else np.nan
    both = np.concatenate([pos, neg])
    return dict(
        feature=name, so_cap_dung=len(pos), so_cap_sai=len(neg),
        tb_cap_dung=pm, tb_cap_sai=nm, chenh_lech=pm - nm,
        trung_vi_cap_dung=np.nanmedian(pos) if len(pos) else np.nan,
        trung_vi_cap_sai=np.nanmedian(neg) if len(neg) else np.nan,
        ti_le_nan=float(np.isnan(both).mean()) if len(both) else np.nan,
    )


def feature_stats(papers: Sequence[Paper]) -> pd.DataFrame:
    """Thống kê 17 feature CHỈ trên Train, trên các hàng entry matched: cặp đúng vs cặp sai.

    Dùng tensor thô (còn NaN) nên ``ti_le_nan`` là tỉ lệ thiếu thật; trung bình bỏ qua NaN.
    ``chenh_lech`` = trung bình cặp đúng - trung bình cặp sai (dương lớn = feature tách tốt).
    """
    P, N = _train_pair_features(papers)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rows = [_feature_row(name, P[:, j], N[:, j]) for j, name in enumerate(feat.FEATURE_NAMES)]
    return pd.DataFrame(rows).round(4)


def policy_stats(papers: Sequence[Paper], policies: Sequence[TrainPolicy]) -> pd.DataFrame:
    """Với mỗi chính sách: số nhóm (entry), số cặp, số nhóm manual/auto, tổng trọng số, số nhóm bị che."""
    source = {p.arxiv_id: p.source for p in papers}
    masked_rules = set(RULE_MASK_FEATURES)
    rule_of = {(p.arxiv_id, r.citation_key): r.rule for p in papers for r in p.label_records}
    rows = []
    for pol in policies:
        w_auto = pol.w_auto if pol.include_auto_matched else None
        b = build_train_batch(papers, pol, filled=False)
        if b is None:
            rows.append(dict(policy=pol.label, w_auto=w_auto, so_nhom=0, so_cap=0, nhom_manual=0,
                             nhom_auto=0, tong_trong_so=0.0, nhom_bi_che=0))
            continue
        q = [tuple(x) for x in b.query_ids]
        n_auto = sum(source[a] == AUTO for a, _ in q)
        total_weight = float(b.sample_weight.sum()) if b.sample_weight is not None else float(b.n_pairs)
        rows.append(dict(
            policy=pol.label, w_auto=w_auto,
            so_nhom=b.n_queries, so_cap=b.n_pairs, nhom_manual=b.n_queries - n_auto, nhom_auto=n_auto,
            tong_trong_so=round(total_weight, 1),
            nhom_bi_che=sum(1 for k in q if pol.mask_rule_features and rule_of.get(k) in masked_rules),
        ))
    return pd.DataFrame(rows)


def group_metrics(report: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    out = {}
    for g in REPORT_GROUPS:
        r = report.get(g, {})
        out[f"{prefix}_{g}_mrr"] = r.get("mrr", float("nan"))
        out[f"{prefix}_{g}_n"] = r.get("n", 0)
        out[f"{prefix}_{g}_hit1"] = r.get("hit@1", float("nan"))
        out[f"{prefix}_{g}_hit{K}"] = r.get(f"hit@{K}", float("nan"))
    return out


def feature_importance(models: Mapping[str, tuple[MatchingModel, ModelSpec, str]]) -> pd.DataFrame:
    """Bảng rộng: hàng = feature, cột = mô hình (độ quan trọng / |hệ số|)."""
    cols = {name: m.feature_importance() for name, (m, _, _) in models.items()}
    cols = {k: v for k, v in cols.items() if v}
    return pd.DataFrame(cols).reindex(list(feat.FEATURE_NAMES)).reset_index(names="feature")


def error_table(pred: pd.DataFrame, papers: Sequence[Paper]) -> pd.DataFrame:
    """Entry Valid/Test có đáp án nhưng đáp án KHÔNG ở hạng 1 (hạng 6 = ngoài top-5)."""
    source = {p.arxiv_id: p.source for p in papers}
    cand_cols = [f"cand_{k}" for k in range(1, K + 1)]
    df = pred[pred["partition"].astype(str).isin(["valid", "test"]) & pred["groundtruth_arxiv_id"].notna()].copy()
    if df.empty:
        return df.assign(rank=[], source=[])
    cands = df[cand_cols].to_numpy(dtype=object)
    gold = df["groundtruth_arxiv_id"].to_numpy(dtype=object)
    df["rank"] = [next((k + 1 for k, c in enumerate(row) if c == g), K + 1) for row, g in zip(cands, gold, strict=True)]
    df["source"] = df["arxiv_id"].map(source)
    df["partition"] = df["partition"].astype(str)
    return df[df["rank"] != 1].sort_values(["partition", "rank", "arxiv_id"]).reset_index(drop=True)
