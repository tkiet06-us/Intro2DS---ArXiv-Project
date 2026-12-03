"""Chạy trọn Milestone 3 bằng một lệnh: bảng ``bibtex`` + ``references`` + file nhãn -> predictions và thống kê.

Chạy: ``python -m src.m3_matching.pipeline.run_m3 --help``. Các hàm từng bước được notebook gọi lại.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.m3_matching.data.labels import AUTO, MANUAL, MATCHED, load_label_files
from src.m3_matching.data.papers import Paper, load_papers, read_table
from src.m3_matching.evaluation import K, write_predictions
from src.m3_matching.labeling import split as SP
from src.m3_matching.modeling.batches import EvalCache, build_tensors, evaluate_with_stress
from src.m3_matching.modeling.matching_model import MatchingModel
from src.m3_matching.modeling.models import DEFAULT_TREES, NAIVE_NAME, ModelSpec, make_specs
from src.m3_matching.modeling.policies import DEFAULT_AUTO_SHARE, TrainPolicy, policy_grid
from src.m3_matching.modeling.selection import (  # noqa: F401
    DEFAULT_CV_FOLDS,
    DEFAULT_N_BOOT,
    SelectionResult,
    primary_group,
    run_selection,
)
from src.m3_matching.paths import DEFAULT_PREDICTIONS_PATH, DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR

# Tái xuất cho notebook và mã cũ gọi qua ``run_m3`` (``R.step``, ``R.data_stats``...).
from src.m3_matching.pipeline.run_stats import (  # noqa: F401
    REPORT_GROUPS,
    data_stats,
    error_table,
    feature_importance,
    feature_stats,
    group_metrics,
    label_issues,
    policy_stats,
    positive_by_source,
    split_summary,
)
from src.m3_matching.pipeline.runlog import (  # noqa: F401
    STEP_SECONDS,
    Progress,
    _fmt_s,
    setup_logging,
    step,
)
from src.m3_matching.pipeline.train import predict_rows

log = logging.getLogger("m3.run")


def _read_any(base: Path, name: str) -> pd.DataFrame | None:
    """``base/name.parquet`` | ``base/name/*.parquet`` (dạng shard trên HF) | ``.csv`` | ``.jsonl``."""
    if (base / name).is_dir() and any((base / name).glob("*.parquet")):
        return pd.read_parquet(base / name)
    for ext in (".parquet", ".csv", ".jsonl"):
        if (base / f"{name}{ext}").exists():
            return read_table(base / f"{name}{ext}")
    return None


def load_tables(
    arxiv_ids: Sequence[str],
    processed_dir: str | Path | None = None,
    raw_dir: str | Path | None = None,
    every_s: float = 30.0,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Đọc bảng ``bibtex`` và ``references`` của các bài ``arxiv_ids``.

    Ưu tiên Parquet trong ``processed_dir``; không có thì đọc thô từ ``raw_dir`` (``raw_loader``).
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
    from src.m3_matching.data.raw_loader import load_raw_tables

    proc_for_raw = processed_dir if processed_dir is not None and Path(processed_dir).is_dir() else None
    log.info("Đọc thô refs.bib (%s) + references.json (%s)", proc_for_raw or raw_dir, raw_dir)
    bibs, refs = [], []
    prog = Progress(len(ids), "đọc dữ liệu thô (bài)", every_s)
    chunk = 100
    for i in range(0, len(ids), chunk):
        b, r = load_raw_tables(raw_dir, ids[i:i + chunk], processed_dir=proc_for_raw, require_metadata=True)
        bibs.append(b)
        refs.append(r)
        prog.tick(len(ids[i:i + chunk]))
    bib, ref = pd.concat(bibs, ignore_index=True), pd.concat(refs, ignore_index=True)
    if bib.empty and ref.empty:  # thư mục sai hoặc chưa có bài nào: dừng ngay, không chạy tiếp với bảng rỗng
        raise FileNotFoundError(f"{raw_dir}: không có refs.bib/references.json của bài nào đã gán nhãn; "
                                "kiểm tra --raw-dir hoặc --processed-dir")
    return bib, ref, "raw"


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
    """Loại tại chỗ nhãn có ``citation_key`` không có trong bảng bibtex hoặc đáp án ngoài pool references.

    Entry vẫn còn trong ``predictions`` (nếu có trong bảng bibtex), chỉ là không có đáp án.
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
    """Fit mọi (mô hình, chính sách) trên Train, chấm trên tập chọn (CV Train-manual + Valid) và chọn.

    Trả bảng lưới (kèm MRR từng nhóm trên Valid để xem) và :class:`SelectionResult`; không đụng Test.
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
) -> dict[str, tuple[MatchingModel, ModelSpec, str]]:
    """Naive baseline + mỗi mô hình ML với chính sách đã chọn: ``{tên: (mô hình, spec, nhãn chính sách)}``."""
    models: dict[str, tuple[MatchingModel, ModelSpec, str]] = {
        NAIVE_NAME: (specs[NAIVE_NAME].factory(), specs[NAIVE_NAME], "-")}
    for name, label in sel.chosen.items():
        models[name] = (sel.fitted[(name, label)], specs[name], label)
    return models


def evaluate_models(
    models: Mapping[str, tuple[MatchingModel, ModelSpec, str]],
    papers: Sequence[Paper],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """Đo Valid và Test (theo ``REPORT_GROUPS``) cho từng mô hình ``{tên: (mô hình, spec, nhãn chính sách)}``."""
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
    """Dự đoán top-5 cho MỌI entry của mọi bài, kiểm tra schema, ghi Parquet; trả về DataFrame."""
    rows = predict_rows(model, spec.filled, papers)
    table = write_predictions(path, rows, {p.arxiv_id: p.candidate_ids for p in papers},
                              {p.arxiv_id: p.partition for p in papers})
    return table.to_pandas()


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


def _write_json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m src.m3_matching.pipeline.run_m3",
        description="Milestone 3: bảng bibtex + references + file nhãn -> predictions.parquet và thống kê.")
    io = ap.add_argument_group("đầu vào / đầu ra")
    io.add_argument("--processed-dir", default=DEFAULT_PROCESSED_DIR.as_posix(),
                    help="thư mục chứa <id>/{hierarchy.json, refs.bib} hoặc bibtex.parquet/references.parquet "
                         "(mặc định: %(default)s)")
    io.add_argument("--raw-dir", default=DEFAULT_RAW_DIR.as_posix(),
                    help="thư mục bài thô (mặc định: %(default)s): đọc metadata.json + references.json")
    io.add_argument("--labels", default="data/labels", help="thư mục file nhãn <id>.json")
    io.add_argument("--config", default="configs/config.yaml", help="file chứa m3_labeling.members")
    io.add_argument("--assignment", default=None, help="(tùy chọn) assignment.csv, chỉ để kiểm tra bài gán tay")
    io.add_argument("--out-dir", default="outputs/m3", help="nơi ghi predictions, CSV, log")
    io.add_argument("--predictions", default=None,
                    help=f"(tùy chọn) đường dẫn ghi thêm predictions.parquet (vd {DEFAULT_PREDICTIONS_PATH.as_posix()})")
    ml = ap.add_argument_group("mô hình")
    ml.add_argument("--models", nargs="+", default=["logreg", "lgbm", "lgbm_rank"],
                    help="trong số: logreg lgbm lgbm_rank (baseline luôn chạy)")
    ml.add_argument("--auto-share", "--w-auto", dest="auto_share", nargs="+", type=float,
                    default=list(DEFAULT_AUTO_SHARE),
                    help="ρ của chính sách B: tổng trọng số auto / tổng trọng số manual (C, D luôn = 1.0)")
    ml.add_argument("--trees", type=int, default=DEFAULT_TREES, help="số cây LightGBM")
    ml.add_argument("--seed", type=int, default=42, help="seed cho split, fold CV, bootstrap và mô hình")
    ml.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS,
                    help="số fold GroupKFold theo bài trên Train-manual, gộp với Valid khi chọn (0: chỉ Valid)")
    ml.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="số lần bootstrap theo bài")
    ml.add_argument("--require-beat", action="store_true",
                    help="dừng nếu không mô hình ML nào thắng Naive baseline trên tập chọn")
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
    _write_json(config, out / "config.json")
    log.info("Milestone 3 – bắt đầu %s | out-dir=%s", started, out)
    log.info("Tham số: %s", json.dumps(_jsonable(vars(args)), ensure_ascii=False))

    with step("1. Nạp nhãn, bảng bibtex/references và thống kê"):
        label_files = load_label_files(args.labels)
        log.info("File nhãn: %d bài (%d manual, %d auto)", len(label_files),
                 sum(f["label_source"] == MANUAL for f in label_files.values()),
                 sum(f["label_source"] == AUTO for f in label_files.values()))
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
        cite_sources = default_dates = None
        if data_source == "raw":
            from src.m3_matching.data.raw_loader import load_cite_sources_from_dirs

            proc_for_raw = args.processed_dir if Path(args.processed_dir).is_dir() else None
            cite_sources, default_dates = load_cite_sources_from_dirs(
                args.raw_dir, proc_for_raw, sorted(split)
            )
        papers = load_papers(
            bib, ref, split, label_files, cite_sources=cite_sources, default_dates=default_dates
        )
        issues = label_issues(papers, len(members), allow_missing_manual=args.allow_missing_manual)
        _save(issues, out / "label_issues.csv")
        for kind, g in issues.groupby("kind"):
            log.warning("%d lỗi loại '%s' (ví dụ: %s)", len(g), kind, g["message"].iloc[0])
        fatal = issues[issues["fatal"]]
        if args.strict:
            fatal = issues[issues["fatal"] | (issues["kind"] == "du_lieu")]
        if len(fatal):
            raise SystemExit(f"Dừng: {len(fatal)} lỗi nghiêm trọng, chi tiết trong {out / 'label_issues.csv'}")
        dropped = drop_unusable_labels(papers)
        _save(dropped, out / "dropped_labels.csv")
        if len(dropped):
            n_matched = int((dropped["label_status"] == MATCHED).sum())
            log.warning("Loại %d nhãn không dùng được (%d matched), chi tiết trong dropped_labels.csv: %s",
                        len(dropped), n_matched, dropped["reason"].value_counts().to_dict())

    with step("4. Feature engineering: tensor (m, n, 11) cho từng bài"):
        n_pairs = build_features(papers, workers=args.workers, cache_dir=args.cache_dir, every_s=args.log_every)
        log.info("Tổng %d cặp (entry, ứng viên) trên %d bài", n_pairs, len(papers))
        fstats = feature_stats(papers)
        _save(fstats, out / "feature_stats.csv")
        _save(positive_by_source(papers), out / "positive_by_source.csv")

    policies = policy_grid(args.auto_share)
    with step("5. Batch huấn luyện theo chính sách nhãn"):
        pstats = policy_stats(papers, policies)
        _save(pstats, out / "policy_stats.csv")
        log.info("\n%s", pstats.to_string(index=False))

    specs = make_specs(args.seed, args.trees, args.models)
    with step("6. Lưới mô hình x chính sách, chấm trên CV Train-manual + Valid"):
        grid, sel = run_grid(specs, papers, policies, cv_folds=args.cv_folds, n_boot=args.n_boot,
                             seed=args.seed, every_s=args.log_every)
        _save(grid, out / "ablation_valid.csv")
        _save(pd.DataFrame(sel.policy_table), out / "policy_selection.csv")

    with step("7. Chọn chính sách và mô hình (1-SE, bootstrap theo bài; không dùng Test)"):
        primary = sel.primary
        if primary == AUTO:
            log.warning("Valid không có bài manual: chọn mô hình theo Valid-auto (không CV)")
        log.info("Tập chọn: %d fold CV trên Train-manual + Valid-%s; baseline MRR chọn = %s", sel.n_folds, primary,
                 _f(sel.baseline_evidence.mrr if sel.baseline_evidence else float("nan")))
        models = candidate_models(specs, sel)
        results, per_pub, reports = evaluate_models(models, papers)
        final = sel.final
        for name, c in sel.comparison.items():
            log.info("  %s (%s): MRR chọn %s vs baseline %s, chênh %+.4f, CI90 [%+.4f, %+.4f] -> %s%s", name,
                     c["policy"], _f(c["sel_mrr"]), _f(c["baseline_sel_mrr"]), c["delta"], c["ci90_lo"], c["ci90_hi"],
                     "THẮNG có ý nghĩa" if c["significant"] else ("thắng (chưa có ý nghĩa)" if c["beats_baseline"]
                                                               else "KHÔNG thắng"),
                     ", trong 1-SE của mô hình tốt nhất" if c["within_1se_of_best"] else "")
        if final == NAIVE_NAME:
            msg = f"Không mô hình ML nào thắng Naive baseline trên tập chọn ({primary})"
            if args.require_beat:
                raise SystemExit(msg)
            log.warning("%s: dùng baseline làm đầu ra cuối", msg)
        elif not sel.comparison[final]["significant"]:
            log.warning("Mô hình cuối %s thắng baseline nhưng CI90 của chênh lệch chứa 0: ghi rõ trên poster", final)
        _save(selection_table(sel), out / "selection.csv")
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
        if args.predictions and Path(args.predictions).resolve() != (out / "predictions.parquet").resolve():
            export_predictions(models[final][0], models[final][1], papers, args.predictions)
            log.info("  -> %s (%d dòng, schema hợp lệ)", args.predictions, len(pred))
        errs = error_table(pred, papers)
        _save(errs, out / "errors.csv")

    total = time.perf_counter() - t_start
    metrics = dict(
        started=started, total_seconds=round(total, 1), steps_seconds=STEP_SECONDS, data_source=data_source,
        n_papers={p: sum(x.partition == p for x in papers) for p in ("train", "valid", "test")},
        n_pairs=n_pairs, primary_group=primary, final_model=final, final_policy=models[final][2],
        chosen_policy=dict(sel.chosen),
        valid={n: {g: reports["valid"][n].get(g) for g in REPORT_GROUPS} for n in models},
        test={n: {g: reports["test"][n].get(g) for g in REPORT_GROUPS} for n in models},
        selection=dict(n_folds=sel.n_folds, comparison=sel.comparison,
                       baseline_sel_mrr=sel.baseline_evidence.mrr if sel.baseline_evidence else None), n_predictions=len(pred), n_errors_valid_test=len(errs),
        n_label_issues=issues["kind"].value_counts().to_dict(), n_dropped_labels=len(dropped),
    )
    _write_json(metrics, out / "metrics.json")
    log.info("=" * 72)
    log.info("HOÀN TẤT trong %s | mô hình cuối: %s | kết quả ở %s", _fmt_s(total), final, out)
    return metrics


if __name__ == "__main__":
    main()
