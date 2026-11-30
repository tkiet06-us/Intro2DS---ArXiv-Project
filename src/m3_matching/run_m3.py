"""P4-01 (Owner: Kiệt) – Chạy trọn Milestone 3 bằng MỘT lệnh: bảng + nhãn -> predictions + thống kê.

Đầu vào (chỉ 3 thứ):
    1. bảng ``bibtex``      : ``<processed-dir>/bibtex.parquet`` (hoặc thư mục ``bibtex/*.parquet``),
                              hoặc ``--raw-dir`` để đọc ``refs.bib`` của từng bài khi chưa có Parquet;
    2. bảng ``references``  : ``<processed-dir>/references.parquet`` (hoặc ``references.json`` qua ``--raw-dir``);
    3. file gán nhãn        : ``<labels>/<id>.json`` (``label_source`` = manual | auto).
Dải ID của từng thành viên lấy từ ``configs/config.yaml`` (``m3_labeling.members``); split được tạo
trong lúc chạy (mỗi thành viên 1 manual + 1 auto vào Valid và 1 + 1 vào Test), ổn định theo ``--seed``.

Các bước (mỗi bước ghi log có mốc thời gian, vòng lặp dài log tiến độ định kỳ):
    1. Nạp dữ liệu và thống kê            -> data_stats.csv
    2. Chia tập theo bài và thành viên    -> split.json, split_summary.csv
    3. Ghép bài + kiểm tra nhãn           -> label_issues.csv, dropped_labels.csv
    4. Feature engineering (17 đặc trưng) -> feature_stats.csv (chỉ trên Train)
    5. Batch huấn luyện theo chính sách   -> policy_stats.csv
    6. Lưới mô hình x chính sách trên Valid -> ablation_valid.csv
    7. Chọn chính sách và mô hình (Valid) -> selection.csv
    8. Đánh giá Valid/Test                -> results.csv, per_publication.csv, feature_importance.csv
    9. Xuất predictions + phân tích lỗi   -> predictions.parquet, errors.csv
   10. Tổng hợp                           -> metrics.json, config.json, run.log

Chạy::

    python -m src.m3_matching.run_m3 --processed-dir data/processed --labels data/labels \\
        --out-dir outputs/m3 --models logreg lgbm lgbm_rank --seed 42

    # chưa có Parquet, mới có nhãn auto:
    python -m src.m3_matching.run_m3 --raw-dir data/raw/papers_all --labels data/labels \\
        --out-dir outputs/m3 --allow-missing-manual --workers 2

Các hàm bên dưới dùng lại được từng bước (notebook ``notebooks/m3_pipeline.ipynb`` gọi chúng).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from src.m3_matching import features as feat
from src.m3_matching import split as SP
from src.m3_matching import train as T
from src.m3_matching.evaluate import K, compare_with_baseline, write_predictions
from src.m3_matching.matching_model import MatchingModel

log = logging.getLogger("m3.run")

#: Thời gian (giây) của từng bước đã chạy, ghi vào metrics.json.
STEP_SECONDS: dict[str, float] = {}
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-9s | %(message)s"


# =============================================================================
# Log
# =============================================================================
def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> None:
    """Log ra màn hình và (nếu có) ra file; gọi lại thì thay handler cũ, không nhân đôi dòng log."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(level)
    fmt = logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    root.addHandler(stream)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        root.addHandler(fh)
    for noisy in ("lightgbm", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@contextmanager
def step(name: str) -> Iterator[None]:
    """Đánh dấu một bước: log lúc bắt đầu, lúc xong kèm thời gian; lưu vào ``STEP_SECONDS``."""
    log.info("=" * 72)
    log.info("BƯỚC: %s", name)
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    STEP_SECONDS[name] = round(dt, 2)
    log.info("XONG: %s (%.1f s)", name, dt)


def _fmt_s(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


class Progress:
    """Log tiến độ của vòng lặp dài sau mỗi ``every_s`` giây (và ở phần tử cuối), kèm ước tính còn lại."""

    def __init__(self, total: int, label: str, every_s: float = 30.0) -> None:
        self.total, self.label, self.every_s = max(1, total), label, every_s
        self.done, self.t0 = 0, time.perf_counter()
        self._last = self.t0

    def tick(self, n: int = 1, extra: str = "") -> None:
        self.done += n
        now = time.perf_counter()
        if now - self._last < self.every_s and self.done < self.total:
            return
        self._last = now
        elapsed = now - self.t0
        eta = elapsed / self.done * (self.total - self.done) if self.done else float("nan")
        log.info("  %s: %d/%d (%.0f%%) | đã chạy %s | còn ~%s%s", self.label, self.done, self.total,
                 100 * self.done / self.total, _fmt_s(elapsed), _fmt_s(eta), f" | {extra}" if extra else "")


# =============================================================================
# Bước 1 – Nạp dữ liệu
# =============================================================================
def _read_any(base: Path, name: str) -> pd.DataFrame | None:
    """``base/name.parquet`` | ``base/name/*.parquet`` (dạng shard trên HF) | ``.csv`` | ``.jsonl``."""
    if (base / name).is_dir() and any((base / name).glob("*.parquet")):
        return pd.read_parquet(base / name)
    for ext in (".parquet", ".csv", ".jsonl"):
        if (base / f"{name}{ext}").exists():
            return T.read_table(base / f"{name}{ext}")
    return None


def load_tables(
    arxiv_ids: Sequence[str],
    processed_dir: str | Path | None = None,
    raw_dir: str | Path | None = None,
    every_s: float = 30.0,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Đọc bảng ``bibtex`` và ``references`` của các bài ``arxiv_ids``.

    Ưu tiên Parquet trong ``processed_dir``; không có thì đọc thô từ ``raw_dir`` (``raw_loader``).

    Returns:
        ``(bibtex_df, references_df, nguồn)`` với nguồn là ``"parquet"`` hoặc ``"raw"``.
    """
    ids = list(arxiv_ids)
    if processed_dir is not None:
        base = Path(processed_dir)
        bib, ref = _read_any(base, "bibtex"), _read_any(base, "references")
        if bib is not None and ref is not None:
            keep = set(ids)
            bib = bib[bib["arxiv_id"].isin(keep)].reset_index(drop=True)
            ref = ref[ref["arxiv_id"].isin(keep)].reset_index(drop=True)
            log.info("Đọc Parquet từ %s", base)
            return bib, ref, "parquet"
        log.warning("Không thấy bibtex/references trong %s", base)
    if raw_dir is None:
        raise FileNotFoundError("không có bảng bibtex/references: truyền --processed-dir chứa Parquet "
                                "hoặc --raw-dir data/raw/papers_all")
    from src.m3_matching.raw_loader import load_raw_tables

    log.info("Đọc thô refs.bib + references.json từ %s", raw_dir)
    bibs, refs = [], []
    prog = Progress(len(ids), "đọc dữ liệu thô (bài)", every_s)
    chunk = 100
    for i in range(0, len(ids), chunk):
        b, r = load_raw_tables(raw_dir, ids[i:i + chunk])
        bibs.append(b)
        refs.append(r)
        prog.tick(len(ids[i:i + chunk]))
    return pd.concat(bibs, ignore_index=True), pd.concat(refs, ignore_index=True), "raw"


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
    for src in ("manual", "auto"):
        files = [f for f in label_files.values() if f["label_source"] == src]
        rows.append(dict(group=f"nhan_{src}", metric="so_bai", value=len(files)))
        status: dict[str, int] = {}
        for f in files:
            for r in f["records"]:
                status[r.status] = status.get(r.status, 0) + 1
        for st, n in sorted(status.items()):
            rows.append(dict(group=f"nhan_{src}", metric=f"so_entry_{st}", value=n))
    return pd.DataFrame(rows)


# =============================================================================
# Bước 2 – Chia tập
# =============================================================================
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
                   "n_matched": sum(r.status == T.MATCHED for r in f["records"])}
             for aid, f in label_files.items()}
    return SP.make_split(files, ranges=ranges, seed=seed, min_auto_matched=min_auto_matched,
                         allow_missing=allow_missing_manual)


def split_summary(split: Mapping[str, Mapping[str, str]]) -> pd.DataFrame:
    """Số bài theo thành viên x partition x nguồn nhãn (dạng bảng rộng)."""
    df = pd.DataFrame([dict(member=v["member"], partition=v["partition"], source=v["label_source"])
                       for v in split.values()])
    if df.empty:
        return df
    wide = (df.groupby(["member", "partition", "source"]).size()
              .unstack(["partition", "source"], fill_value=0))
    order = [(p, s) for p in ("train", "valid", "test") for s in ("manual", "auto")]
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(order), fill_value=0)
    wide.columns = [f"{p}_{s}" for p, s in wide.columns]
    wide.loc["TONG"] = wide.sum()
    return wide.reset_index()


# =============================================================================
# Bước 3 – Ghép bài và kiểm tra nhãn
# =============================================================================
def label_issues(papers: Sequence[T.Paper], members: int, *,
                 allow_missing_manual: bool = False) -> pd.DataFrame:
    """Phân loại lỗi của ``train.check_labels``.

    Cột ``kind``: ``thieu_manual`` (split/quota vì chưa đủ bài manual; được bỏ qua khi
    ``allow_missing_manual``), ``split`` (lỗi chia tập khác), ``du_lieu`` (nhãn trỏ tới entry hay
    reference không có trong bảng...). Cột ``fatal`` cho biết lỗi có làm dừng lệnh không
    (``du_lieu`` chỉ dừng khi chạy ``--strict``, xem :func:`main`).
    """
    errors = T.check_labels(papers, members=members, enforce_quota=not allow_missing_manual)
    rows = []
    for e in errors:
        if e.startswith(("split:", "quota:")):
            kind = "thieu_manual" if "manual" in e else "split"
            fatal = not (kind == "thieu_manual" and allow_missing_manual)
        else:
            kind, fatal = "du_lieu", False
        rows.append(dict(kind=kind, fatal=fatal, message=e))
    return pd.DataFrame(rows, columns=["kind", "fatal", "message"])


def drop_unusable_labels(papers: Sequence[T.Paper]) -> pd.DataFrame:
    """Loại (tại chỗ) các nhãn không dùng được để train/đánh giá/xuất predictions nhất quán.

    Một nhãn bị loại khi ``citation_key`` không có trong bảng bibtex của bài, hoặc khi
    ``groundtruth_arxiv_id`` không nằm trong pool references của bài (ví dụ bài thiếu
    ``references.json``). Entry vẫn còn trong ``predictions`` (nếu có trong bảng bibtex), chỉ là
    không có đáp án.

    Returns:
        Bảng các nhãn đã loại: ``arxiv_id, citation_key, label_status, groundtruth, reason``.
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


# =============================================================================
# Bước 4 – Feature engineering
# =============================================================================
def build_features(papers: Sequence[T.Paper], *, workers: int = 1, cache_dir: str | Path | None = None,
                   every_s: float = 30.0, chunk: int = 100) -> int:
    """Dựng tensor (m, n, 17) cho mọi bài theo từng lô, log tiến độ; trả về tổng số cặp."""
    prog = Progress(len(papers), "dựng tensor đặc trưng (bài)", every_s)
    n_pairs = 0
    for i in range(0, len(papers), chunk):
        part = list(papers[i:i + chunk])
        T.build_tensors(part, workers=workers, cache_dir=cache_dir)
        n_pairs += sum(p.tensor.shape[0] * p.tensor.shape[1] for p in part)
        prog.tick(len(part), f"{n_pairs:,} cặp")
    return n_pairs


def feature_stats(papers: Sequence[T.Paper]) -> pd.DataFrame:
    """Thống kê 17 feature CHỈ trên Train, trên các hàng entry matched: cặp đúng vs cặp sai.

    Dùng tensor thô (còn NaN) nên ``ti_le_nan`` là tỉ lệ thiếu thật; trung bình bỏ qua NaN.
    ``chenh_lech`` = trung bình cặp đúng - trung bình cặp sai (dương lớn = feature tách tốt).
    """
    pos, neg = [], []
    for p in papers:
        if p.partition != "train" or p.tensor is None or not p.candidates:
            continue
        index = {k: i for i, k in enumerate(p.keys)}
        ids = np.array(p.candidate_ids, dtype=object)
        for r in p.label_records:
            i = index.get(r.citation_key)
            if r.status != T.MATCHED or i is None:
                continue
            hit = ids == r.groundtruth
            pos.append(p.tensor[i][hit])
            neg.append(p.tensor[i][~hit])
    nf = len(feat.FEATURE_NAMES)
    P = np.concatenate(pos) if pos else np.empty((0, nf))
    N = np.concatenate(neg) if neg else np.empty((0, nf))
    rows = []
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for j, name in enumerate(feat.FEATURE_NAMES):
                pm, nm = np.nanmean(P[:, j]) if len(P) else np.nan, np.nanmean(N[:, j]) if len(N) else np.nan
                rows.append(dict(
                    feature=name, so_cap_dung=len(P), so_cap_sai=len(N),
                    tb_cap_dung=pm, tb_cap_sai=nm, chenh_lech=pm - nm,
                    trung_vi_cap_dung=np.nanmedian(P[:, j]) if len(P) else np.nan,
                    trung_vi_cap_sai=np.nanmedian(N[:, j]) if len(N) else np.nan,
                    ti_le_nan=float(np.isnan(np.concatenate([P[:, j], N[:, j]])).mean()) if len(P) + len(N) else np.nan,
                ))
    return pd.DataFrame(rows).round(4)


# =============================================================================
# Bước 5 – Chính sách nhãn
# =============================================================================
def policy_stats(papers: Sequence[T.Paper], policies: Sequence[T.TrainPolicy]) -> pd.DataFrame:
    """Với mỗi chính sách: số nhóm (entry), số cặp, số nhóm manual/auto, tổng trọng số, số nhóm bị che."""
    source = {p.arxiv_id: p.source for p in papers}
    masked_rules = set(T.RULE_MASK_FEATURES)
    rule_of = {(p.arxiv_id, r.citation_key): r.rule for p in papers for r in p.label_records}
    rows = []
    for pol in policies:
        b = T.build_train_batch(papers, pol, filled=False)
        if b is None:
            rows.append(dict(policy=pol.label, w_auto=pol.w_auto if pol.include_auto_matched else None, so_nhom=0, so_cap=0, nhom_manual=0,
                             nhom_auto=0, tong_trong_so=0.0, nhom_bi_che=0))
            continue
        q = [tuple(x) for x in b.query_ids]
        n_auto = sum(source[a] == "auto" for a, _ in q)
        rows.append(dict(
            policy=pol.label, w_auto=pol.w_auto if pol.include_auto_matched else None,
            so_nhom=b.n_queries, so_cap=b.n_pairs, nhom_manual=b.n_queries - n_auto, nhom_auto=n_auto,
            tong_trong_so=round(float(b.sample_weight.sum()) if b.sample_weight is not None else float(b.n_pairs), 1),
            nhom_bi_che=sum(1 for k in q if pol.mask_rule_features and rule_of.get(k) in masked_rules),
        ))
    return pd.DataFrame(rows)


# =============================================================================
# Bước 6 – Lưới mô hình x chính sách
# =============================================================================
def _group_metrics(report: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    out = {}
    for g in ("overall", "manual", "auto"):
        r = report.get(g, {})
        out[f"{prefix}_{g}_mrr"] = r.get("mrr", float("nan"))
        out[f"{prefix}_{g}_n"] = r.get("n", 0)
        out[f"{prefix}_{g}_hit1"] = r.get("hit@1", float("nan"))
        out[f"{prefix}_{g}_hit{K}"] = r.get(f"hit@{K}", float("nan"))
    return out


def run_grid(
    specs: Mapping[str, T.ModelSpec],
    papers: Sequence[T.Paper],
    policies: Sequence[T.TrainPolicy],
    *,
    lopo: bool = False,
    every_s: float = 30.0,
) -> tuple[pd.DataFrame, dict[tuple[str, str], MatchingModel]]:
    """Fit mọi (mô hình, chính sách) trên Train, đo trên Valid (và LOPO nếu bật). Không đụng Test.

    Returns:
        ``(bảng kết quả, {(mô hình, nhãn chính sách): mô hình đã fit})`` – mô hình được giữ lại để
        bước đánh giá không phải fit lại (fit trên cùng Train cho kết quả y hệt).
    """
    train = [p for p in papers if p.partition == "train"]
    cache = T.EvalCache(papers)
    trainable = [s for s in specs.values() if s.trainable]
    prog = Progress(len(trainable) * len(policies), "lưới mô hình x chính sách (lần fit)", every_s)
    rows, fitted = [], {}
    for spec in trainable:
        for pol in policies:
            t0 = time.perf_counter()
            model = T.fit_policy(spec, train, pol)
            fit_s = time.perf_counter() - t0
            row: dict[str, Any] = dict(model=spec.name, policy=pol.label, w_auto=pol.w_auto,
                                       fitted=model is not None, fit_s=round(fit_s, 2))
            if model is not None:
                fitted[(spec.name, pol.label)] = model
                row.update(_group_metrics(T.evaluate_partition(model, spec.filled, cache, "valid"), "valid"))
                if lopo:
                    t1 = time.perf_counter()
                    row["lopo_manual_mrr"] = T.lopo_manual(spec, pol, train)
                    row["lopo_s"] = round(time.perf_counter() - t1, 2)
            rows.append(row)
            log.info("  fit %-9s %-9s %s | %.1fs | valid overall=%s manual=%s auto=%s",
                     spec.name, pol.label, "OK " if model is not None else "BỎ", fit_s,
                     _f(row.get("valid_overall_mrr")), _f(row.get("valid_manual_mrr")),
                     _f(row.get("valid_auto_mrr")))
            prog.tick()
    return pd.DataFrame(rows), fitted


def _f(x: Any) -> str:
    return "N/A" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def _nz(x: Any) -> float:
    return float("-inf") if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


# =============================================================================
# Bước 7 – Chọn chính sách và mô hình (chỉ dùng Valid)
# =============================================================================
def primary_group(papers: Sequence[T.Paper]) -> str:
    """Nhóm dùng để chọn: ``manual`` nếu Valid có bài manual, ngược lại ``auto``."""
    return "manual" if any(p.partition == "valid" and p.source == "manual" for p in papers) else "auto"


def select_policies(grid: pd.DataFrame, primary: str) -> pd.DataFrame:
    """Mỗi mô hình: chính sách có MRR Valid-``primary`` cao nhất; hòa thì LOPO, hòa nữa thì đứng trước."""
    rows = []
    for name, g in grid[grid["fitted"]].groupby("model", sort=False):
        g = g.reset_index(drop=True)
        key = g.apply(lambda r: (_nz(r.get(f"valid_{primary}_mrr")), _nz(r.get("lopo_manual_mrr")),
                                 -int(r.name)), axis=1)
        best = g.loc[max(range(len(g)), key=lambda i: key[i])]
        rows.append(dict(model=name, policy=best["policy"], primary=primary,
                         valid_primary_mrr=best.get(f"valid_{primary}_mrr")))
    return pd.DataFrame(rows)


# =============================================================================
# Bước 8 – Đánh giá
# =============================================================================
def evaluate_models(
    models: Mapping[str, tuple[MatchingModel, T.ModelSpec, str]],
    papers: Sequence[T.Paper],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """Đo Valid và Test cho từng mô hình ``{tên: (mô hình, spec, nhãn chính sách)}``.

    Returns:
        ``(results, per_publication, reports)``; ``reports[partition][tên]`` là ``mrr_report``.
    """
    cache = T.EvalCache(papers)
    rows, pubs = [], []
    reports: dict[str, dict[str, Any]] = {"valid": {}, "test": {}}
    for name, (model, spec, label) in models.items():
        for part in ("valid", "test"):
            rep = T.evaluate_partition(model, spec.filled, cache, part)
            reports[part][name] = rep
            for g in ("overall", "manual", "auto"):
                r = rep.get(g, {})
                rows.append(dict(model=name, policy=label, partition=part, group=g, mrr=r.get("mrr"),
                                 n=r.get("n"), n_no_answer=r.get("n_no_answer"),
                                 hit1=r.get("hit@1"), **{f"hit{K}": r.get(f"hit@{K}")}))
            for pid, r in rep.get("by_publication", {}).items():
                pubs.append(dict(model=name, partition=part, arxiv_id=pid, source=r.get("source"),
                                 mrr=r.get("mrr"), n=r.get("n"), hit1=r.get("hit@1")))
    return pd.DataFrame(rows), pd.DataFrame(pubs), reports


def feature_importance(models: Mapping[str, tuple[MatchingModel, T.ModelSpec, str]]) -> pd.DataFrame:
    """Bảng rộng: hàng = feature, cột = mô hình (độ quan trọng / |hệ số|)."""
    cols = {name: m.feature_importance() for name, (m, _, _) in models.items()}
    cols = {k: v for k, v in cols.items() if v}
    return pd.DataFrame(cols).reindex(list(feat.FEATURE_NAMES)).reset_index(names="feature")


# =============================================================================
# Bước 9 – Predictions và phân tích lỗi
# =============================================================================
def export_predictions(model: MatchingModel, spec: T.ModelSpec, papers: Sequence[T.Paper],
                       path: str | Path) -> pd.DataFrame:
    """Dự đoán top-5 cho MỌI entry của mọi bài, kiểm tra schema, ghi Parquet; trả về DataFrame."""
    rows = T.predict_rows(model, spec.filled, papers)
    table = write_predictions(path, rows, {p.arxiv_id: p.candidate_ids for p in papers},
                              {p.arxiv_id: p.partition for p in papers})
    return table.to_pandas()


def error_table(pred: pd.DataFrame, papers: Sequence[T.Paper]) -> pd.DataFrame:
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


# =============================================================================
# Chạy trọn
# =============================================================================
def _save(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")  # utf-8-sig: mở bằng Excel không lỗi tiếng Việt
    log.info("  -> %s (%d dòng)", path.name, len(df))


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m src.m3_matching.run_m3",
        description="Milestone 3: bảng bibtex + references + file nhãn -> predictions.parquet và thống kê.")
    io = ap.add_argument_group("đầu vào / đầu ra")
    io.add_argument("--processed-dir", default="data/processed",
                    help="thư mục chứa bibtex.parquet và references.parquet (hoặc bibtex/, references/ dạng shard)")
    io.add_argument("--raw-dir", default=None,
                    help="data/raw/papers_all: đọc refs.bib + references.json khi chưa có Parquet")
    io.add_argument("--labels", default="data/labels", help="thư mục file nhãn <id>.json")
    io.add_argument("--config", default="configs/config.yaml", help="file chứa m3_labeling.members")
    io.add_argument("--assignment", default=None, help="(tùy chọn) assignment.csv, chỉ để kiểm tra bài gán tay")
    io.add_argument("--out-dir", default="outputs/m3", help="nơi ghi predictions, CSV, log")
    ml = ap.add_argument_group("mô hình")
    ml.add_argument("--models", nargs="+", default=["logreg", "lgbm", "lgbm_rank"],
                    help="trong số: logreg lgbm lgbm_rank (baseline luôn chạy)")
    ml.add_argument("--w-auto", nargs="+", type=float, default=list(T.DEFAULT_W_AUTO),
                    help="trọng số nhãn auto của chính sách B (C luôn = 1.0)")
    ml.add_argument("--trees", type=int, default=300, help="số cây LightGBM")
    ml.add_argument("--seed", type=int, default=42, help="seed cho split và mô hình")
    ml.add_argument("--lopo", action="store_true", help="bật Leave-One-Publication-Out (chậm hơn nhiều)")
    ml.add_argument("--require-beat", action="store_true",
                    help="dừng nếu không mô hình ML nào thắng Naive baseline trên Valid")
    run = ap.add_argument_group("chạy")
    run.add_argument("--workers", type=int, default=1, help="số tiến trình dựng đặc trưng (Colab: 2)")
    run.add_argument("--cache-dir", default=None, help="cache tensor đặc trưng giữa các lần chạy")
    run.add_argument("--min-auto-matched", type=int, default=5,
                     help="bài auto cần ít nhất ngần ấy cặp matched mới được vào Valid/Test")
    run.add_argument("--allow-missing-manual", action="store_true",
                     help="chưa có (đủ) nhãn manual: bỏ qua lỗi thiếu manual, chọn mô hình theo Valid-auto")
    run.add_argument("--strict", action="store_true", help="dừng nếu có lỗi dữ liệu nhãn (mặc định chỉ cảnh báo)")
    run.add_argument("--log-every", type=float, default=30.0, help="log tiến độ sau mỗi ngần ấy giây")
    return ap


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out / "run.log")
    STEP_SECONDS.clear()
    t_start = time.perf_counter()
    started = datetime.now().isoformat(timespec="seconds")
    config = dict(vars(args), started=started, python=platform.python_version(), platform=platform.platform())
    (out / "config.json").write_text(json.dumps(_jsonable(config), ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Milestone 3 – bắt đầu %s | out-dir=%s", started, out)
    log.info("Tham số: %s", json.dumps(_jsonable(vars(args)), ensure_ascii=False))

    with step("1. Nạp nhãn, bảng bibtex/references và thống kê"):
        label_files = T.load_label_files(args.labels)
        log.info("File nhãn: %d bài (%d manual, %d auto)", len(label_files),
                 sum(f["label_source"] == "manual" for f in label_files.values()),
                 sum(f["label_source"] == "auto" for f in label_files.values()))
        bib, ref, data_source = load_tables(sorted(label_files), args.processed_dir, args.raw_dir, args.log_every)
        log.info("bibtex: %d dòng | references: %d dòng | nguồn: %s", len(bib), len(ref), data_source)
        stats = data_stats(bib, ref, label_files)
        _save(stats, out / "data_stats.csv")

    with step("2. Chia Train/Valid/Test theo bài và thành viên"):
        ranges = SP.load_member_ranges(args.config)
        members = [m for m, _, _ in ranges]
        log.info("Thành viên (config): %s", ", ".join(members))
        if args.assignment:
            for w in SP.check_assignment(SP.read_label_files(args.labels), SP.read_assignment(args.assignment), ranges):
                log.warning("assignment: %s", w)
        split, split_warn = make_run_split(label_files, ranges, seed=args.seed,
                                           min_auto_matched=args.min_auto_matched,
                                           allow_missing_manual=args.allow_missing_manual)
        for w in split_warn:
            log.warning("split: %s", w)
        (out / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=1, sort_keys=True),
                                        encoding="utf-8")
        summary = split_summary(split)
        _save(summary, out / "split_summary.csv")
        log.info("Số bài:\n%s", summary.to_string(index=False))

    with step("3. Ghép bài và kiểm tra nhãn"):
        papers = T.load_papers(bib, ref, split, label_files)
        issues = label_issues(papers, len(members), allow_missing_manual=args.allow_missing_manual)
        _save(issues, out / "label_issues.csv")
        for kind, g in issues.groupby("kind"):
            log.warning("%d lỗi loại '%s' (ví dụ: %s)", len(g), kind, g["message"].iloc[0])
        fatal = issues[issues["fatal"]]
        if args.strict:
            fatal = issues[issues["fatal"] | (issues["kind"] == "du_lieu")]
        if len(fatal):
            raise SystemExit(f"Dừng: {len(fatal)} lỗi nghiêm trọng, xem {out / 'label_issues.csv'} "
                             "(chưa có nhãn manual thì thêm --allow-missing-manual)")
        dropped = drop_unusable_labels(papers)
        _save(dropped, out / "dropped_labels.csv")
        if len(dropped):
            n_matched = int((dropped["label_status"] == T.MATCHED).sum())
            log.warning("Loại %d nhãn không dùng được (%d matched), chi tiết trong dropped_labels.csv: %s",
                        len(dropped), n_matched, dropped["reason"].value_counts().to_dict())

    with step("4. Feature engineering: tensor (m, n, 17) cho từng bài"):
        n_pairs = build_features(papers, workers=args.workers, cache_dir=args.cache_dir, every_s=args.log_every)
        log.info("Tổng %d cặp (entry, ứng viên) trên %d bài", n_pairs, len(papers))
        fstats = feature_stats(papers)
        _save(fstats, out / "feature_stats.csv")

    policies = T.policy_grid(args.w_auto)
    with step("5. Batch huấn luyện theo chính sách nhãn"):
        pstats = policy_stats(papers, policies)
        _save(pstats, out / "policy_stats.csv")
        log.info("\n%s", pstats.to_string(index=False))

    specs = T.make_specs(args.seed, args.trees, args.models)
    with step("6. Lưới mô hình x chính sách, đo trên Valid"):
        grid, fitted = run_grid(specs, papers, policies, lopo=args.lopo, every_s=args.log_every)
        _save(grid, out / "ablation_valid.csv")

    with step("7. Chọn chính sách và mô hình (chỉ dùng Valid)"):
        primary = primary_group(papers)
        if primary == "auto":
            log.warning("Valid không có bài manual: chọn theo Valid-AUTO (kết quả chỉ mang tính tạm thời)")
        chosen = select_policies(grid, primary)
        models: dict[str, tuple[MatchingModel, T.ModelSpec, str]] = {
            T.NAIVE_NAME: (specs[T.NAIVE_NAME].factory(), specs[T.NAIVE_NAME], "-")}
        for r in chosen.itertuples():
            models[r.model] = (fitted[(r.model, r.policy)], specs[r.model], r.policy)
        results, per_pub, reports = evaluate_models(models, papers)
        cmp_valid = compare_with_baseline(reports["valid"], T.NAIVE_NAME, primary=primary)
        winners = [n for n, c in cmp_valid.items() if c["beats_baseline"]]
        final = max(winners, key=lambda n: _nz(reports["valid"][n][primary]["mrr"])) if winners else T.NAIVE_NAME
        if not winners:
            msg = f"Không mô hình ML nào thắng Naive baseline trên Valid-{primary}"
            if args.require_beat:
                raise SystemExit(msg)
            log.warning("%s: dùng baseline làm đầu ra cuối", msg)
        sel = chosen.assign(
            beats_baseline_valid=chosen["model"].map(lambda n: cmp_valid.get(n, {}).get("beats_baseline")),
            delta_vs_baseline=chosen["model"].map(lambda n: cmp_valid.get(n, {}).get("delta")),
            final=chosen["model"] == final)
        _save(sel, out / "selection.csv")
        for c in cmp_valid.values():
            log.info("  %s", c["verdict"])
        log.info("MÔ HÌNH CUỐI: %s (chính sách %s)", final, models[final][2])

    with step("8. Đánh giá Valid/Test (Test chỉ để báo cáo)"):
        results["final"] = results["model"] == final
        _save(results, out / "results.csv")
        _save(per_pub, out / "per_publication.csv")
        _save(feature_importance(models), out / "feature_importance.csv")
        view = results[results["group"].isin([primary, "overall"])].pivot_table(
            index=["model", "policy"], columns=["partition", "group"], values="mrr")
        log.info("MRR@%d:\n%s", K, view.round(4).to_string())

    with step("9. Xuất predictions và phân tích lỗi"):
        pred = export_predictions(models[final][0], models[final][1], papers, out / "predictions.parquet")
        log.info("  -> predictions.parquet (%d dòng, schema hợp lệ)", len(pred))
        errs = error_table(pred, papers)
        _save(errs, out / "errors.csv")

    total = time.perf_counter() - t_start
    metrics = dict(
        started=started, total_seconds=round(total, 1), steps_seconds=STEP_SECONDS, data_source=data_source,
        n_papers={p: sum(x.partition == p for x in papers) for p in ("train", "valid", "test")},
        n_pairs=n_pairs, primary_group=primary, final_model=final, final_policy=models[final][2],
        chosen_policy={r.model: r.policy for r in chosen.itertuples()},
        valid={n: {g: reports["valid"][n].get(g) for g in ("overall", "manual", "auto")} for n in models},
        test={n: {g: reports["test"][n].get(g) for g in ("overall", "manual", "auto")} for n in models},
        vs_baseline_valid=cmp_valid, n_predictions=len(pred), n_errors_valid_test=len(errs),
        n_label_issues=issues["kind"].value_counts().to_dict(), n_dropped_labels=len(dropped),
    )
    (out / "metrics.json").write_text(json.dumps(_jsonable(metrics), ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("=" * 72)
    log.info("HOÀN TẤT trong %s | mô hình cuối: %s | kết quả ở %s", _fmt_s(total), final, out)
    return metrics


if __name__ == "__main__":
    main()
