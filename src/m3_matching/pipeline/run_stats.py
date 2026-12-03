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
from src.m3_matching.modeling.batches import auto_row_weight, build_train_batch
from src.m3_matching.modeling.matching_model import MatchingModel
from src.m3_matching.modeling.models import ModelSpec
from src.m3_matching.modeling.policies import (
    RULE_MASK_FEATURES,
    TrainPolicy,
    is_title_rule,
)

#: Nhóm entry trong báo cáo MRR: tất cả, bài gán tay, bài gán tự động; entry KHÔNG ghi arXiv ID
#: (chỉ số khớp mờ thật, review PR #17 mục 2); và stress test che ``arxiv_id_in_fields`` trên bài manual.
REPORT_GROUPS: tuple[str, ...] = ("overall", MANUAL, AUTO, "no_id", "manual_no_id", "masked_manual")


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
    """Mỗi chính sách: số nhóm (entry) manual/auto, trọng số một entry auto, tổng trọng số từng nguồn,
    số nhóm bị che theo luật URL và theo luật tiêu đề."""
    source = {p.arxiv_id: p.source for p in papers}
    rule_of = {(p.arxiv_id, r.citation_key): r.rule for p in papers for r in p.label_records}
    rows = []
    for pol in policies:
        share = pol.auto_share if pol.include_auto_matched else None
        b = build_train_batch(papers, pol, filled=False)
        if b is None:
            rows.append(dict(policy=pol.label, auto_share=share, so_nhom=0, so_cap=0, nhom_manual=0,
                             nhom_auto=0, w_moi_entry_auto=0.0, tong_trong_so_manual=0.0,
                             tong_trong_so_auto=0.0, nhom_che_url=0, nhom_che_tieu_de=0))
            continue
        q = [tuple(x) for x in b.query_ids]
        n_auto = sum(source[a] == AUTO for a, _ in q)
        n_manual = b.n_queries - n_auto
        w = auto_row_weight(n_manual, n_auto, pol.auto_share) if n_auto else 0.0
        rules = [rule_of.get(k) for k in q if source[k[0]] == AUTO]
        rows.append(dict(
            policy=pol.label, auto_share=share,
            so_nhom=b.n_queries, so_cap=b.n_pairs, nhom_manual=n_manual, nhom_auto=n_auto,
            w_moi_entry_auto=round(w, 6), tong_trong_so_manual=float(n_manual),
            tong_trong_so_auto=round(w * n_auto, 1),
            nhom_che_url=sum(1 for r in rules if pol.mask_rule_features and r in RULE_MASK_FEATURES),
            nhom_che_tieu_de=sum(1 for r in rules if pol.mask_rule_features and pol.mask_title_rules
                                 and is_title_rule(r)),
        ))
    return pd.DataFrame(rows)


def positive_by_source(papers: Sequence[Paper], feature: str = "title_lev_sim") -> pd.DataFrame:
    """Phân phối ``feature`` của CẶP ĐÚNG trên Train, tách manual / auto (và theo luật auto).

    Minh họa thiên lệch "ca dễ" của nhãn auto (review PR #17 mục 3): luật tiêu đề chỉ bắt được cặp
    có tiêu đề gần như trùng, nên cặp đúng của auto dồn về ``title_lev_sim`` ~ 1.
    """
    j = feat.FEATURE_NAMES.index(feature)
    vals: dict[str, list[float]] = {}
    for p in papers:
        if p.partition != "train" or p.tensor is None or not p.candidates:
            continue
        index = {k: i for i, k in enumerate(p.keys)}
        ids = list(p.candidate_ids)
        for r in p.label_records:
            i = index.get(r.citation_key)
            if r.status != MATCHED or i is None or r.groundtruth not in ids:
                continue
            v = float(p.tensor[i, ids.index(r.groundtruth), j])
            vals.setdefault(p.source, []).append(v)
            if p.source == AUTO:
                vals.setdefault(f"auto:{r.rule}", []).append(v)
    rows = []
    for name, v in vals.items():
        a = np.asarray(v, dtype=float)
        ok = a[~np.isnan(a)]
        q = np.quantile(ok, [0.05, 0.25, 0.5, 0.75]) if ok.size else [np.nan] * 4
        rows.append(dict(nhom=name, feature=feature, so_cap_dung=int(a.size), ti_le_nan=float(np.isnan(a).mean()),
                         p05=q[0], p25=q[1], trung_vi=q[2], p75=q[3],
                         ti_le_tu_095=float((ok >= 0.95).mean()) if ok.size else np.nan))
    order = {MANUAL: 0, AUTO: 1}
    rows.sort(key=lambda r: (order.get(r["nhom"], 2), r["nhom"]))
    return pd.DataFrame(rows, columns=["nhom", "feature", "so_cap_dung", "ti_le_nan", "p05", "p25", "trung_vi",
                                       "p75", "ti_le_tu_095"]).round(4)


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
