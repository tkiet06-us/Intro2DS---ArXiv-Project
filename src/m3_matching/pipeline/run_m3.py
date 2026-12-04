"""Chạy trọn pipeline M3 bằng một lệnh: file nhãn + bảng ``bibtex``/``references`` -> predictions và thống kê.

Chạy: ``python -m src.m3_matching.pipeline.run_m3 --help``. Hàm từng bước nằm ở ``inputs``, ``stages``,
``run_stats`` và được tái xuất ở đây cho notebook.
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
from src.m3_matching.data.papers import load_papers
from src.m3_matching.evaluation import K
from src.m3_matching.labeling import split as SP
from src.m3_matching.modeling.models import DEFAULT_TREES, NAIVE_NAME, make_specs
from src.m3_matching.modeling.policies import DEFAULT_AUTO_SHARE, policy_grid
from src.m3_matching.modeling.selection import (  # noqa: F401
    DEFAULT_CV_FOLDS,
    DEFAULT_N_BOOT,
    MODEL_ORDER,
    SelectionResult,
    primary_group,
    run_selection,
)
from src.m3_matching.paths import DEFAULT_LABELS_DIR, DEFAULT_PREDICTIONS_PATH, DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR

# Tái xuất cho notebook gọi qua ``run_m3`` (``R.step``, ``R.load_tables``, ``R.run_grid``...).
from src.m3_matching.pipeline.inputs import load_contexts, load_tables  # noqa: F401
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
from src.m3_matching.pipeline.stages import (  # noqa: F401
    _f,
    build_features,
    candidate_models,
    drop_unusable_labels,
    evaluate_models,
    export_predictions,
    make_run_split,
    preprocess_papers,
    run_grid,
    selection_table,
)

log = logging.getLogger("m3.run")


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
    io.add_argument("--raw-dir", default=DEFAULT_RAW_DIR.as_posix(),
                    help="thư mục bài M1 <yymm-id>/: metadata.json + references.json (mặc định: %(default)s)")
    io.add_argument("--processed-dir", default=DEFAULT_PROCESSED_DIR.as_posix(),
                    help="thư mục bài M2 <yymm-id>/: refs.bib + hierarchy.json (mặc định: %(default)s); "
                         "chứa bảng Parquet bibtex/references (+ papers/elements/hierarchy) thì đọc Parquet")
    io.add_argument("--labels", default=DEFAULT_LABELS_DIR.as_posix(),
                    help="thư mục file nhãn <id>.json (mặc định: %(default)s)")
    io.add_argument("--config", default="configs/config.yaml", help="file chứa m3_labeling.members")
    io.add_argument("--assignment", default=None, help="(tùy chọn) assignment.csv, chỉ để kiểm tra bài gán tay")
    io.add_argument("--out-dir", default="outputs/m3", help="nơi ghi predictions, CSV, log")
    io.add_argument("--predictions", default=DEFAULT_PREDICTIONS_PATH.as_posix(),
                    help="nơi ghi thêm bảng predictions.parquet ngoài --out-dir (mặc định: %(default)s)")
    ml = ap.add_argument_group("mô hình")
    ml.add_argument("--models", nargs="+", default=list(MODEL_ORDER),
                    help="trong số: " + " ".join(MODEL_ORDER) + " (baseline luôn chạy; mặc định: tất cả)")
    ml.add_argument("--auto-share", dest="auto_share", nargs="+", type=float,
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
        cite_sources, default_dates = load_contexts(sorted(split), data_source, args.processed_dir, args.raw_dir)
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

    with step("4. Tiền xử lý văn bản: làm sạch entry và ứng viên"):
        prep_stats = preprocess_papers(papers, workers=args.workers, every_s=args.log_every)
        _save(prep_stats, out / "preprocess_stats.csv")

    with step("5. Feature engineering: tensor (m, n, 11) cho từng bài"):
        n_pairs = build_features(papers, workers=args.workers, cache_dir=args.cache_dir, every_s=args.log_every)
        log.info("Tổng %d cặp (entry, ứng viên) trên %d bài", n_pairs, len(papers))
        fstats = feature_stats(papers)
        _save(fstats, out / "feature_stats.csv")
        _save(positive_by_source(papers), out / "positive_by_source.csv")

    policies = policy_grid(args.auto_share)
    with step("6. Batch huấn luyện theo chính sách nhãn"):
        pstats = policy_stats(papers, policies)
        _save(pstats, out / "policy_stats.csv")
        log.info("\n%s", pstats.to_string(index=False))

    specs = make_specs(args.seed, args.trees, args.models)
    with step("7. Lưới mô hình x chính sách, chấm trên CV Train-manual + Valid"):
        grid, sel = run_grid(specs, papers, policies, cv_folds=args.cv_folds, n_boot=args.n_boot,
                             seed=args.seed, every_s=args.log_every)
        _save(grid, out / "ablation_valid.csv")
        _save(pd.DataFrame(sel.policy_table), out / "policy_selection.csv")

    with step("8. Chọn chính sách và mô hình (1-SE, bootstrap theo bài; không dùng Test)"):
        primary = sel.primary
        if primary == AUTO:
            log.warning("Valid không có bài manual: không CV, chọn mô hình theo Valid (chỉ có auto)")
        log.info("Tập chọn: %d fold CV trên Train-manual + toàn bộ Valid; baseline MRR chọn = %s", sel.n_folds,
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

    with step("9. Đánh giá Valid/Test (Test chỉ để báo cáo)"):
        results["final"] = results["model"] == final
        _save(results, out / "results.csv")
        _save(per_pub, out / "per_publication.csv")
        _save(feature_importance(models), out / "feature_importance.csv")
        view = results[results["group"].isin([primary, "overall"])].pivot_table(
            index=["model", "policy"], columns=["partition", "group"], values="mrr")
        log.info("MRR@%d:\n%s", K, view.round(4).to_string())

    with step("10. Xuất predictions và phân tích lỗi"):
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
