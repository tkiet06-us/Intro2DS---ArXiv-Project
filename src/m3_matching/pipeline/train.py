"""P4-01 (Owner: Kiệt) – Huấn luyện, ablation chính sách nhãn A–C, so với Naive baseline, xuất predictions.

Cũng là điểm truy cập cũ (``T.load_papers``, ``T.check_labels``...) nhờ tái xuất từ các module con.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import warnings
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
    EvalCache,
    EvalSet,
    build_eval_set,
    build_tensors,
    build_train_batch,
    evaluate_partition,
    rows_batch,
)
from src.m3_matching.modeling.matching_model import MatchingModel
from src.m3_matching.modeling.models import (  # noqa: F401
    NAIVE_NAME,
    LGBMRankerModel,
    ModelSpec,
    make_specs,
)
from src.m3_matching.modeling.policies import (  # noqa: F401
    DEFAULT_W_AUTO,
    RULE_MASK_FEATURES,
    TrainPolicy,
    policy_grid,
)

log = logging.getLogger("m3.train")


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


def _nz(x: float, default: float = float("-inf")) -> float:
    return default if x is None or math.isnan(x) else x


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


def run_ablation(
    specs: Mapping[str, ModelSpec],
    papers: Sequence[Paper],
    policies: Sequence[TrainPolicy],
    *,
    lopo: bool = True,
    k: int = K,
) -> list[dict[str, Any]]:
    """Mỗi (mô hình, chính sách): fit trên Train, đo Valid; tùy chọn LOPO. Không đụng Test."""
    train = [p for p in papers if p.partition == "train"]
    cache = EvalCache(papers)
    rows: list[dict[str, Any]] = []
    for spec in specs.values():
        if not spec.trainable:
            continue
        for pol in policies:
            model = fit_policy(spec, train, pol)
            row: dict[str, Any] = {"model": spec.name, "policy": pol.name, "w_auto": pol.w_auto,
                                   "label": pol.label}
            if model is None:
                row.update(valid_overall=float("nan"), valid_manual=float("nan"),
                           valid_auto=float("nan"), lopo_manual=float("nan"), fitted=False)
            else:
                rep = evaluate_partition(model, spec.filled, cache, "valid", k)
                row.update(valid_overall=rep["overall"]["mrr"], valid_manual=rep["manual"]["mrr"],
                           valid_auto=rep["auto"]["mrr"], fitted=True,
                           lopo_manual=lopo_manual(spec, pol, train, k) if lopo else float("nan"))
            rows.append(row)
            log.info("ablation %-9s %-10s valid_manual=%s lopo=%s", spec.name, pol.label,
                     row["valid_manual"], row["lopo_manual"])
    return rows


def select_policy(rows: Sequence[Mapping[str, Any]], model_name: str,
                  policies: Sequence[TrainPolicy]) -> TrainPolicy | None:
    """Chọn chính sách của một mô hình: MRR Valid-manual cao nhất (nếu N/A thì Valid chung),
    hòa thì LOPO-manual, hòa nữa thì cấu hình đứng trước (đơn giản hơn).
    """
    by_label = {p.label: p for p in policies}
    best, best_key = None, None
    for i, r in enumerate(rows):
        if r["model"] != model_name or not r["fitted"]:
            continue
        primary = _nz(r["valid_manual"], _nz(r["valid_overall"]))
        key = (primary, _nz(r["lopo_manual"]), -i)
        if best_key is None or key > best_key:
            best, best_key = r, key
    return by_label[best["label"]] if best else None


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


def run_pipeline(
    papers: Sequence[Paper],
    *,
    models: Sequence[str] | None = None,
    w_auto: Sequence[float] = DEFAULT_W_AUTO,
    lopo: bool = True,
    seed: int = 0,
    n_estimators: int = 300,
    k: int = K,
    require_beat: bool = False,
    out_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    predictions_path: str | Path | None = None,
) -> dict[str, Any]:
    """Ablation -> chọn trên Valid -> fit lại -> đo Valid/Test -> chọn mô hình cuối -> xuất.

    Mô hình cuối là mô hình ML có MRR Valid-manual cao nhất *và thắng baseline* trên Valid-manual;
    nếu không có mô hình nào thắng thì dùng chính Naive baseline (cảnh báo to) hoặc ném lỗi khi
    ``require_beat``. Test chỉ được đo sau khi mọi lựa chọn đã chốt và không ảnh hưởng lựa chọn.
    """
    specs = make_specs(seed, n_estimators, models)
    policies = policy_grid(w_auto)
    train = [p for p in papers if p.partition == "train"]
    cache = EvalCache(papers)

    ablation = run_ablation(specs, papers, policies, lopo=lopo, k=k)

    chosen: dict[str, TrainPolicy] = {}
    fitted: dict[str, MatchingModel] = {}
    for name, spec in specs.items():
        if not spec.trainable:
            continue
        pol = select_policy(ablation, name, policies)
        model = fit_policy(spec, train, pol) if pol else None
        if model is None:
            log.warning("%s: không có chính sách nào fit được, bỏ qua", name)
            continue
        chosen[name], fitted[name] = pol, model
    base_model = specs[NAIVE_NAME].factory()
    fitted_all: dict[str, MatchingModel] = {NAIVE_NAME: base_model, **fitted}

    reports: dict[str, dict[str, Any]] = {"valid": {}, "test": {}}
    for part in ("valid", "test"):
        for name, model in fitted_all.items():
            reports[part][name] = evaluate_partition(model, specs[name].filled, cache, part, k)

    cmp_valid = compare_with_baseline(reports["valid"], NAIVE_NAME, primary=MANUAL)
    cmp_test = compare_with_baseline(reports["test"], NAIVE_NAME, primary=MANUAL)

    winners = [n for n, c in cmp_valid.items() if c["beats_baseline"]]
    if winners:
        final_name = max(winners, key=lambda n: _nz(reports["valid"][n][MANUAL]["mrr"]))
    else:
        final_name = NAIVE_NAME
        msg = "KHÔNG có mô hình ML nào thắng Naive baseline trên Valid-manual"
        if require_beat:
            raise RuntimeError(msg)
        log.warning("%s: dùng Naive baseline làm đầu ra cuối", msg)
    final_model = fitted_all[final_name]

    result: dict[str, Any] = {
        "k": k, "seed": seed, "final_model": final_name,
        "chosen_policy": {n: p.label for n, p in chosen.items()},
        "ablation": ablation, "valid": reports["valid"], "test": reports["test"],
        "vs_baseline_valid": cmp_valid, "vs_baseline_test": cmp_test,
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
        with open(d / "m3_ablation.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(abl[0]))
            w.writeheader()
            w.writerows(_jsonable(abl))
    lines = [f"# Kết quả Milestone 3 (MRR@{result['k']})", "",
             f"Mô hình cuối: **{result['final_model']}** · chính sách: {result['chosen_policy']}", ""]
    for part in ("valid", "test"):
        lines += [f"## {part.capitalize()}", "", format_results_table(result[part]), ""]
        for n, c in result[f"vs_baseline_{part}"].items():
            lines.append(f"- {c['verdict']}")
        lines.append("")
    lines += ["## Ablation chính sách nhãn (Valid)", "",
              "| Mô hình | Chính sách | Valid manual | Valid auto | LOPO manual |", "|---|---|---|---|---|"]
    fmt = lambda x: "N/A" if x is None or math.isnan(x) else f"{x:.4f}"  # noqa: E731
    for r in abl:
        lines.append(f"| {r['model']} | {r['label']} | {fmt(r['valid_manual'])} | "
                     f"{fmt(r['valid_auto'])} | {fmt(r['lopo_manual'])} |")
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
    ap.add_argument("--w-auto", nargs="*", type=float, default=list(DEFAULT_W_AUTO))
    ap.add_argument("--no-lopo", action="store_true")
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-publications", type=int, default=None,
                    help="tổng số bài của corpus (vd 25000), để kiểm mốc auto >= 10%% số bài "
                    "ngoài nhóm manual; bỏ trống thì chỉ kiểm mốc 2k")
    ap.add_argument("--no-quota", action="store_true",
                    help="bỏ kiểm ngưỡng toàn nhóm (chỉ dùng khi đang gán nhãn dở)")
    ap.add_argument("--check-only", action="store_true", help="chỉ chạy check_labels")
    ap.add_argument("--require-beat", action="store_true",
                    help="lỗi nếu không mô hình ML nào thắng Naive baseline trên Valid-manual")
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
        papers, models=args.models, w_auto=args.w_auto, lopo=not args.no_lopo, seed=args.seed,
        n_estimators=args.trees, require_beat=args.require_beat, out_dir=args.out_dir,
        reports_dir=args.reports_dir, predictions_path=args.predictions)
    print(format_results_table(result["test"]))
    for c in result["vs_baseline_valid"].values():
        print(c["verdict"])
    print(f"Mô hình cuối: {result['final_model']} · predictions: {result.get('predictions')}")


if __name__ == "__main__":
    main()
