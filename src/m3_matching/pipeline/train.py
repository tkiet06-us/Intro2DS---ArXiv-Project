"""P4-01 (Owner: Kiệt) – Huấn luyện, chọn chính sách nhãn A–D, so với Naive baseline, xuất predictions.

Điểm chạy chính thức của M3 là ``pipeline/run_m3.py``; module này giữ API cũ
(``T.load_papers``, ``T.check_labels``, ``T.run_pipeline``...) và dùng CHUNG logic chọn mô hình
``modeling/selection.py`` (GroupKFold + bootstrap theo bài + quy tắc 1-SE) với ``run_m3``.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.m3_matching.data.labels import (  # noqa: F401
    AUTO,
    MANUAL,
    MATCHED,
    NO_MATCH,
    UNRESOLVED,
    LabelError,
    LabelRecord,
    load_label_files,
    load_labels,
)
from src.m3_matching.data.papers import Paper, load_papers, read_table  # noqa: F401
from src.m3_matching.evaluation import (  # noqa: F401
    PARTITIONS,
    SOURCES,
    K,
    PredictionRow,
    compare_with_baseline,
    evaluate_ranking,
    format_results_table,
    is_valid_arxiv_id,
    mrr_at_k,
    mrr_report,
    write_predictions,
)
from src.m3_matching.labeling.label_checks import (  # noqa: F401
    AUTO_MIN_FRACTION,
    AUTO_PUBS_PER_MEMBER,
    MANUAL_ENTRIES_PER_MEMBER,
    MANUAL_PUBS_PER_MEMBER,
    assert_labels_ok,
    check_labels,
    check_quota,
)

# Các tên dưới đây được tái xuất để ``train`` vẫn là điểm truy cập cũ (``T.load_papers``...).
from src.m3_matching.modeling.batches import (  # noqa: F401
    STRATA,
    EvalCache,
    EvalSet,
    auto_row_weight,
    build_eval_set,
    build_tensors,
    build_train_batch,
    evaluate_partition,
    evaluate_with_stress,
    rows_batch,
)
from src.m3_matching.modeling.matching_model import MatchingModel
from src.m3_matching.modeling.models import (  # noqa: F401
    DEFAULT_TREES,
    NAIVE_NAME,
    LGBMRankerModel,
    ModelSpec,
    make_specs,
)
from src.m3_matching.modeling.policies import (  # noqa: F401
    DEFAULT_AUTO_SHARE,
    DEFAULT_W_AUTO,
    RULE_MASK_FEATURES,
    TITLE_FEATURES,
    TrainPolicy,
    policy_grid,
)
from src.m3_matching.modeling.selection import (  # noqa: F401
    DEFAULT_CV_FOLDS,
    DEFAULT_N_BOOT,
    SelectionResult,
    fit_policy,
    manual_folds,
    one_se_choice,
    primary_group,
    run_selection,
)

log = logging.getLogger("m3.train")


def lopo_manual(spec: ModelSpec, policy: TrainPolicy, train_papers: Sequence[Paper],
                k: int = K) -> float:
    """Leave-one-publication-out trên các bài manual của Train: MRR@k gộp mọi entry bị giữ lại.

    Mỗi lần bỏ một bài manual ra khỏi dữ liệu train (bài auto giữ nguyên), fit, rồi đo chính bài
    đó trên các entry matched. Không dùng Valid hay Test.
    """
    predicted: list[list[str | None]] = []
    truth: list[str | None] = []
    for held in [p for p in train_papers if p.source == MANUAL]:
        es = build_eval_set([held], spec.filled)
        if es.batch is None:
            continue
        model = fit_policy(spec, [p for p in train_papers if p is not held], policy)
        if model is None:
            continue
        predicted += [list(r) for r in model.rank_ids(es.batch, k)]
        truth += es.truth
    return mrr_at_k(predicted, truth, k) if truth else float("nan")


def predict_rows(model: MatchingModel, filled: bool, papers: Sequence[Paper],
                 k: int = K) -> list[PredictionRow]:
    """Một dòng cho MỌI entry của mỗi bài (kể cả entry chưa gán nhãn, groundtruth null)."""
    out: list[PredictionRow] = []
    for p in papers:
        if not p.entries:
            continue
        labels = p.labels
        batch = rows_batch(p, range(len(p.entries)), filled)
        ids = model.rank_ids(batch, k)
        for i, entry in enumerate(p.entries):
            rec = labels.get(entry.citation_key)
            gt = rec.groundtruth if rec is not None and rec.status == MATCHED else None
            cands = tuple(None if c is None else str(c) for c in ids[i])
            out.append(PredictionRow(p.arxiv_id, p.partition, entry.citation_key, gt, cands))
    return out


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, (np.floating, np.integer)):
        return _jsonable(obj.item())
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _valid_cols(rep: Mapping[str, Any]) -> dict[str, float]:
    get = lambda g: rep.get(g, {}).get("mrr", float("nan"))  # noqa: E731
    return dict(valid_overall=get("overall"), valid_manual=get(MANUAL), valid_auto=get(AUTO),
                valid_manual_no_id=get("manual_no_id"))


def run_pipeline(
    papers: Sequence[Paper],
    *,
    models: Sequence[str] | None = None,
    auto_share: Sequence[float] = DEFAULT_AUTO_SHARE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    n_estimators: int = DEFAULT_TREES,
    k: int = K,
    require_beat: bool = False,
    out_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    predictions_path: str | Path | None = None,
    w_auto: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Lưới -> chọn (CV + Valid, 1-SE) -> đo Valid/Test -> xuất.

    Mô hình cuối do :func:`run_selection` chọn: phải thắng Naive baseline trên tập chọn
    (Train-manual CV ∪ Valid-manual); nếu không có mô hình nào thắng thì dùng chính baseline
    (cảnh báo) hoặc ném lỗi khi ``require_beat``. Test chỉ được đo sau khi mọi lựa chọn đã chốt.
    ``w_auto`` là tên cũ của ``auto_share``.
    """
    if w_auto is not None:
        auto_share = w_auto
    specs = make_specs(seed, n_estimators, models)
    policies = policy_grid(auto_share)
    sel = run_selection(specs, papers, policies, cv_folds=cv_folds, n_boot=n_boot, seed=seed, k=k)
    cache = EvalCache(papers)

    base_model = specs[NAIVE_NAME].factory()
    fitted_all: dict[str, MatchingModel] = {NAIVE_NAME: base_model}
    fitted_all.update({n: sel.fitted[(n, lab)] for n, lab in sel.chosen.items()})

    ablation = []
    for row in sel.grid:
        r = dict(row, label=row["policy"])
        model = sel.fitted.get((row["model"], row["policy"]))
        r.update(_valid_cols(evaluate_partition(model, specs[row["model"]].filled, cache, "valid", k))
                 if model is not None else _valid_cols({}))
        ablation.append(r)

    reports: dict[str, dict[str, Any]] = {"valid": {}, "test": {}}
    for part in ("valid", "test"):
        for name, model in fitted_all.items():
            reports[part][name] = evaluate_with_stress(model, specs[name].filled, cache, part, k)

    cmp_valid = compare_with_baseline(reports["valid"], NAIVE_NAME, primary=sel.primary)
    cmp_test = compare_with_baseline(reports["test"], NAIVE_NAME, primary=sel.primary)
    final_name = sel.final
    if final_name == NAIVE_NAME:
        msg = "KHÔNG có mô hình ML nào thắng Naive baseline trên tập chọn (CV Train-manual + Valid)"
        if require_beat:
            raise RuntimeError(msg)
        log.warning("%s: dùng Naive baseline làm đầu ra cuối", msg)
    final_model = fitted_all[final_name]

    result: dict[str, Any] = {
        "k": k, "seed": seed, "final_model": final_name, "primary_group": sel.primary,
        "chosen_policy": dict(sel.chosen),
        "ablation": ablation, "valid": reports["valid"], "test": reports["test"],
        "vs_baseline_valid": cmp_valid, "vs_baseline_test": cmp_test,
        "selection": {"n_folds": sel.n_folds, "comparison": sel.comparison,
                      "policy_table": sel.policy_table,
                      "baseline_sel_mrr": sel.baseline_evidence.mrr if sel.baseline_evidence else None},
        "feature_importance": {n: m.feature_importance() for n, m in fitted_all.items()
                               if m.feature_importance() is not None},
        "n_papers": {part: sum(p.partition == part for p in papers) for part in PARTITIONS},
    }

    if predictions_path is not None:
        rows = predict_rows(final_model, specs[final_name].filled, papers, k)
        pools = {p.arxiv_id: p.candidate_ids for p in papers}
        write_predictions(predictions_path, rows, pools, {p.arxiv_id: p.partition for p in papers})
        result["predictions"] = {"path": str(predictions_path), "rows": len(rows)}
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        final_model.save(Path(out_dir) / f"{final_name}.pkl")  # *.pkl: KHÔNG commit (.gitignore)
    if reports_dir is not None:
        write_reports(result, reports_dir)
    return result


def write_reports(result: Mapping[str, Any], reports_dir: str | Path) -> None:
    d = Path(reports_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "m3_results.json").write_text(
        json.dumps(_jsonable(result), ensure_ascii=False, indent=2), encoding="utf-8")
    abl = result["ablation"]
    if abl:
        fields = list(dict.fromkeys(k for r in abl for k in r))
        with open(d / "m3_ablation.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(_jsonable(abl))
    fmt = lambda x: "N/A" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"  # noqa: E731
    sel = result.get("selection", {})
    lines = [f"# Kết quả Milestone 3 (MRR@{result['k']})", "",
             (f"Mô hình cuối: **{result['final_model']}** · chính sách: {result['chosen_policy']} · "
              f"nhóm chọn: {result.get('primary_group')} · số fold CV: {sel.get('n_folds')}"), "",
             "## So với Naive baseline trên tập chọn (CV Train-manual + Valid)", "",
             "| Mô hình | Chính sách | MRR chọn | Baseline | Chênh | CI90 | Có ý nghĩa |", "|---|---|---|---|---|---|---|"]
    for n, c in sel.get("comparison", {}).items():
        lines.append(f"| {n} | {c['policy']} | {fmt(c['sel_mrr'])} | {fmt(c['baseline_sel_mrr'])} | "
                     f"{fmt(c['delta'])} | [{fmt(c['ci90_lo'])}, {fmt(c['ci90_hi'])}] | "
                     f"{'có' if c['significant'] else 'không'} |")
    lines.append("")
    for part in ("valid", "test"):
        lines += [f"## {part.capitalize()}", "", format_results_table(result[part]), ""]
        for c in result[f"vs_baseline_{part}"].values():
            lines.append(f"- {c['verdict']}")
        lines.append("")
    lines += ["## Lưới mô hình × chính sách", "",
              "| Mô hình | Chính sách | MRR chọn | Valid manual | Valid manual no_id | Valid auto |",
              "|---|---|---|---|---|---|"]
    for r in abl:
        lines.append(f"| {r['model']} | {r['label']} | {fmt(r.get('sel_mrr'))} | {fmt(r['valid_manual'])} | "
                     f"{fmt(r['valid_manual_no_id'])} | {fmt(r['valid_auto'])} |")
    (d / "m3_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bibtex", required=True, help="bảng bibtex (.parquet/.csv/.jsonl)")
    ap.add_argument("--references", required=True, help="bảng references (.parquet/.csv/.jsonl)")
    ap.add_argument("--labels", default="data/labels", help="thư mục chứa split.json và <id>.json")
    ap.add_argument("--out-dir", default="models", help="nơi lưu mô hình (*.pkl, không commit)")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--predictions", default="data/predictions/predictions.parquet")
    ap.add_argument("--cache-dir", default=None, help="cache ma trận đặc trưng (theo nội dung)")
    ap.add_argument("--workers", type=int, default=1, help="số tiến trình dựng đặc trưng")
    ap.add_argument("--members", type=int, default=5, help="số thành viên (Valid/Test: mỗi tập "
                    "có đúng ngần ấy bài manual và auto)")
    ap.add_argument("--models", nargs="*", default=None, help="logreg lgbm lgbm_rank")
    ap.add_argument("--auto-share", "--w-auto", dest="auto_share", nargs="*", type=float,
                    default=list(DEFAULT_AUTO_SHARE),
                    help="ρ của chính sách B: tổng trọng số auto / tổng trọng số manual (C, D luôn = 1)")
    ap.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS,
                    help="số fold GroupKFold trên Train-manual khi chọn (0: chỉ dùng Valid)")
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="số lần bootstrap theo bài")
    ap.add_argument("--trees", type=int, default=DEFAULT_TREES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-publications", type=int, default=None,
                    help="tổng số bài của corpus (vd 25000), để kiểm mốc auto >= 10%% số bài "
                    "ngoài nhóm manual; bỏ trống thì chỉ kiểm mốc 2k")
    ap.add_argument("--no-quota", action="store_true",
                    help="bỏ kiểm ngưỡng toàn nhóm (chỉ dùng khi đang gán nhãn dở)")
    ap.add_argument("--check-only", action="store_true", help="chỉ chạy check_labels")
    ap.add_argument("--require-beat", action="store_true",
                    help="lỗi nếu không mô hình ML nào thắng Naive baseline trên tập chọn")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    split, label_files = load_labels(args.labels)
    papers = load_papers(read_table(args.bibtex), read_table(args.references), split, label_files)
    if args.n_publications is None and not args.no_quota:
        log.warning("thiếu --n-publications: KHÔNG kiểm được mốc auto >= 10%% số bài ngoài manual")
    assert_labels_ok(papers, members=args.members, n_publications=args.n_publications,
                     enforce_quota=not args.no_quota)
    log.info("check_labels đạt: %d bài (%s)", len(papers), {
        f"{part}/{src}": sum(p.partition == part and p.source == src for p in papers)
        for part in PARTITIONS for src in SOURCES})
    if args.check_only:
        return

    build_tensors(papers, workers=args.workers, cache_dir=args.cache_dir)
    result = run_pipeline(
        papers, models=args.models, auto_share=args.auto_share, cv_folds=args.cv_folds,
        n_boot=args.n_boot, seed=args.seed, n_estimators=args.trees, require_beat=args.require_beat,
        out_dir=args.out_dir, reports_dir=args.reports_dir, predictions_path=args.predictions)
    print(format_results_table(result["test"]))
    for name, c in result["selection"]["comparison"].items():
        print(f"{name} ({c['policy']}): chênh baseline {c['delta']:+.4f}, CI90 [{c['ci90_lo']:+.4f}, "
              f"{c['ci90_hi']:+.4f}], {'có' if c['significant'] else 'không'} ý nghĩa")
    print(f"Mô hình cuối: {result['final_model']} · predictions: {result.get('predictions')}")


if __name__ == "__main__":
    main()
