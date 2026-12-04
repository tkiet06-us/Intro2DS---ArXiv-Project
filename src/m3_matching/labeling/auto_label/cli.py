"""CLI: ``evaluate`` (đo luật), ``label`` (ghi file nhãn auto), ``audit`` (soát ứng viên chưa được gán)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.common.ids import to_folder_name
from src.common.utils_io import write_json
from src.m3_matching.data.corpus import PaperRecord, iter_paper_dirs, load_paper
from src.m3_matching.data.labels import MANUAL, UNRESOLVED
from src.m3_matching.labeling.auto_label.evaluation import (
    RuleReport,
    evaluate_rules,
    gold_from_labels,
    select_rules,
    silver_gold,
)
from src.m3_matching.labeling.auto_label.predict import label_paper, predict_paper
from src.m3_matching.labeling.auto_label.rules import ARXIV_RULE, Rule, default_rules, rule_grid
from src.m3_matching.labeling.auto_label.scoring import PaperScores, _title, score_paper
from src.m3_matching.paths import DEFAULT_LABEL_OUT_DIR, DEFAULT_PAPERS_DIR

logger = logging.getLogger("src.m3_matching.labeling.auto_label")


def _read_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _paper_dirs(raw_root: Path, ids: set[str] | None) -> list[Path]:
    """Thư mục các bài cần xử lý.

    Có danh sách ID thì mở thẳng ``<raw_root>/<yymm-id>`` của từng ID (không duyệt cả kho: trên
    kho ~23.000 bài, duyệt hết rất chậm); không có thì duyệt mọi bài như ``iter_paper_dirs``.
    """
    if ids is None:
        return iter_paper_dirs(raw_root)
    dirs = []
    for aid in sorted(ids):
        d = raw_root / to_folder_name(aid)
        if (d / "references.json").is_file():
            dirs.append(d)
        else:
            logger.warning("%s: không có thư mục hoặc references.json trong %s", aid, raw_root)
    return dirs


def load_scored(
    raw_root: Path, processed_root: Path | None, ids: set[str] | None, limit: int | None
) -> list[tuple[PaperRecord, PaperScores]]:
    """Đọc và tính điểm cho các bài; bỏ bài không có mục BibTeX hoặc pool rỗng."""
    out = []
    dirs = _paper_dirs(raw_root, ids)
    for k, d in enumerate(dirs[:limit] if limit else dirs, start=1):
        paper = load_paper(d, processed_root)
        if paper.entries and paper.candidates:
            out.append((paper, score_paper(paper.entries, paper.candidates)))
        if k % 100 == 0:
            logger.info("đã đọc %d bài", k)
    logger.info("%d bài có cả mục BibTeX và pool", len(out))
    return out


def write_report(reports: Sequence[RuleReport], path: Path) -> None:
    """Ghi bảng kết quả ra CSV (UTF-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(reports[0])))
        writer.writeheader()
        for r in reports:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in asdict(r).items()})


def _rule_counts(scored: Sequence[tuple[PaperRecord, PaperScores]],
                 rules: Sequence[Rule]) -> dict[str, int]:
    """Số mục (trên mọi bài) được gán bởi từng luật của chuỗi, và số mục ``unresolved``."""
    counts = {r.name: 0 for r in rules} | {UNRESOLVED: 0}
    for _, sc in scored:
        for _, rule in predict_paper(sc, rules):
            counts[rule or UNRESOLVED] += 1
    return counts


def _cmd_evaluate(args: argparse.Namespace) -> int:
    scored = load_scored(args.raw_root, args.processed_root, _read_ids(args.ids_file), args.limit)
    if args.gold_labels:
        gold = gold_from_labels(args.gold_labels)
        gold_name = f"nhãn tay ({args.gold_labels})"
    else:
        gold = silver_gold(scored)
        gold_name = "nhãn bạc (ID arXiv ghi trong mục)"
    cascades = {"default": default_rules()}
    reports = evaluate_rules(scored, gold, rule_grid(), cascades, args.one_to_one)
    write_report(reports, args.out)
    best = select_rules(reports)
    logger.info("Bộ nhãn chuẩn: %s, %d mục (%d có đáp án)", gold_name, len(gold),
                sum(v is not None for v in gold.values()))
    for r in best[:10]:
        logger.info("  %-40s P=%.3f R=%.3f fired=%d", r.rule, r.precision, r.recall, r.fired)
    cascade = next(r for r in reports if r.rule == "cascade:default")
    logger.info("Chuỗi luật mặc định: P=%.3f R=%.3f coverage=%.3f", cascade.precision,
                cascade.recall, cascade.coverage_all)
    if not args.gold_labels:
        logger.info("Nhãn bạc do luật %s định nghĩa: recall của chuỗi luôn = 1, precision chỉ "
                    "tính trên mục có ghi ID arXiv", ARXIV_RULE)
    for name, count in _rule_counts(scored, default_rules()).items():
        logger.info("  chuỗi mặc định gán bằng %-32s %d mục", name, count)
    logger.info("Đã ghi %s", args.out)
    return 0


def _cmd_label(args: argparse.Namespace) -> int:
    # Luật đã chốt ở giai đoạn gán nhãn: luôn dùng RULES_NAME, không nhận luật từ CLI.
    rules = default_rules()
    logger.info("Chuỗi luật cố định (RULES_NAME): %s", " -> ".join(r.name for r in rules))
    ids = _read_ids(args.ids_file)
    n_written = 0
    dirs = _paper_dirs(args.raw_root, ids)
    for k, d in enumerate(dirs, start=1):
        if k % 200 == 0:
            logger.info("đã xử lý %d/%d bài", k, len(dirs))
        paper = load_paper(d, args.processed_root)
        if not paper.entries:
            logger.warning("%s: không có mục BibTeX, bỏ qua", paper.arxiv_id)
            continue
        out = args.out_dir / f"{to_folder_name(paper.arxiv_id)}.json"
        if out.is_file() and json.loads(out.read_text(encoding="utf-8")).get("label_source") == MANUAL:
            # Bài gán tay không được đưa qua gán tự động
            logger.warning("%s: đã có nhãn tay, không ghi đè", paper.arxiv_id)
            continue
        doc = label_paper(paper, rules, args.one_to_one)
        write_json(out, doc)
        n_written += 1
    logger.info("Đã ghi %d file nhãn auto vào %s", n_written, args.out_dir)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    """Ước lượng recall theo chiều ngược: ứng viên không được gán cho mục nào là chỗ có thể bị sót.

    Lấy ngẫu nhiên ``--papers`` bài, mỗi bài tối đa ``--per-paper`` ứng viên bị sót, ghi CSV kèm mục
    giống nhất để người soát điền ``nguyen_nhan`` (luat_bo_sot | m2_thieu_entry | entry_loi | s2_nham | khac).
    """
    import random

    rules = [Rule.from_name(n) for n in args.rules] if args.rules else default_rules()
    ids = _read_ids(args.ids_file)
    dirs = _paper_dirs(args.raw_root, ids)
    random.Random(args.seed).shuffle(dirs)
    rows, n_cand, n_miss = [], 0, 0
    hints: dict[str, int] = {}
    n_papers = 0
    for d in dirs:
        if n_papers >= args.papers:
            break
        paper = load_paper(d, args.processed_root)
        if not paper.entries or not paper.candidates:
            continue
        n_papers += 1
        sc = score_paper(paper.entries, paper.candidates)
        got = {cid for cid, _ in predict_paper(sc, rules, args.one_to_one) if cid}
        missed = [j for j, cid in enumerate(sc.candidate_ids) if cid not in got]
        n_cand += len(sc.candidate_ids)
        n_miss += len(missed)
        random.Random(f"{args.seed}-{paper.arxiv_id}").shuffle(missed)
        for j in missed[: args.per_paper]:
            cand = paper.candidates[j]
            col = sc.lev[:, j]
            i = None if np.all(np.isnan(col)) else int(np.nanargmax(col))
            best = float(col[i]) if i is not None else float("nan")
            if not _title(cand.ref_title):
                hint = "ung_vien_khong_tieu_de"
            elif i is None:
                hint = "khong_muc_nao_co_tieu_de"
            elif best >= 0.9:
                hint = "muc_giong_bi_luat_chan"
            elif best >= 0.5:
                hint = "muc_hoi_giong"
            else:
                hint = "khong_co_muc_giong"
            hints[hint] = hints.get(hint, 0) + 1
            e = paper.entries[i] if i is not None else None
            rows.append({
                "arxiv_id": paper.arxiv_id, "ung_vien": cand.ref_arxiv_id,
                "ung_vien_title": cand.ref_title or "", "ung_vien_authors": "; ".join(cand.ref_authors),
                "ung_vien_date": cand.ref_submission_date or "",
                "muc_gan_nhat": e.citation_key if e else "", "muc_title": (e.title or "") if e else "",
                "muc_authors": "; ".join(e.authors) if e else "", "lev": "" if i is None else f"{best:.2f}",
                "goi_y": hint, "nguyen_nhan": "", "ghi_chu": "",
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["arxiv_id"])
        w.writeheader()
        w.writerows(rows)
    logger.info("%d bài, %d ứng viên, %d không được gán (%.1f%%)", n_papers, n_cand, n_miss,
                100 * n_miss / n_cand if n_cand else 0.0)
    logger.info("Gợi ý (tự động, theo mục giống nhất) trên %d dòng đã ghi: %s", len(rows), hints)
    logger.info("Đã ghi %s", args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Gán nhãn tự động và khảo sát luật (M3).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("evaluate", "label", "audit"):
        p = sub.add_parser(name)
        p.add_argument("--raw-root", type=Path, default=DEFAULT_PAPERS_DIR,
                       help=f"thư mục bài (mặc định: {DEFAULT_PAPERS_DIR.as_posix()})")
        p.add_argument("--processed-root", type=Path, default=None,
                       help="thư mục đầu ra M2 (chứa <yymm-id>/refs.bib); mặc định = --raw-root; "
                            "bài không có refs.bib thì trích từ TeX")
        p.add_argument("--ids-file", type=Path, default=None, help="mỗi dòng một arXiv ID chuẩn")
        p.add_argument("--one-to-one", action="store_true",
                       help="mỗi ứng viên chỉ gán cho một mục (mục ưu tiên hơn thắng)")
    ev = sub.choices["evaluate"]
    ev.add_argument("--gold-labels", type=Path, default=None,
                    help="thư mục nhãn tay; bỏ trống thì dùng nhãn bạc")
    ev.add_argument("--limit", type=int, default=None, help="chỉ đọc N bài đầu")
    ev.add_argument("--out", type=Path, default=Path("reports/auto_label_rules.csv"))
    au = sub.choices["audit"]
    au.add_argument("--papers", type=int, default=20, help="số bài lấy ngẫu nhiên để soát")
    au.add_argument("--per-paper", type=int, default=10, help="tối đa số ứng viên bị sót mỗi bài")
    au.add_argument("--seed", type=int, default=42)
    au.add_argument("--rules", nargs="*", default=None, help="mặc định = chuỗi luật mặc định")
    au.add_argument("--out", type=Path, default=Path("reports/auto_label_audit.csv"))
    lb = sub.choices["label"]
    lb.add_argument("--out-dir", type=Path, default=DEFAULT_LABEL_OUT_DIR,
                    help="thư mục ghi file nhãn auto <yymm-id>.json, chung với nhãn tay "
                         f"(mặc định: {DEFAULT_LABEL_OUT_DIR.as_posix()})")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.processed_root is None:
        args.processed_root = args.raw_root  # refs.bib nằm ngay trong thư mục bài
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return {"evaluate": _cmd_evaluate, "label": _cmd_label, "audit": _cmd_audit}[args.cmd](args)
