"""CLI gán nhãn tay: select, export, status, import, auto-pool, agree, repair."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from openpyxl import load_workbook

from src.common.ids import from_folder_name, to_folder_name
from src.m3_matching.data.corpus import PaperRecord
from src.m3_matching.data.labels import MANUAL
from src.m3_matching.labeling.manual_label.constants import (
    MIN_PAIRS_PER_MEMBER,
    MIN_PAIRS_PER_PAPER,
    MIN_PAPERS_PER_MEMBER,
    SHEET_LABEL,
    logger,
)
from src.m3_matching.labeling.manual_label.ranges import (
    _NEW_ID_RE,
    in_range,
    load_member_ranges,
)
from src.m3_matching.labeling.manual_label.reading import (
    SheetResult,
    cohen_kappa,
    collect,
)
from src.m3_matching.labeling.manual_label.selection import (
    _load,
    read_assignment,
    select_papers,
    write_assignment,
)
from src.m3_matching.labeling.manual_label.worksheet import (
    build_worksheet,
    worksheet_path,
)
from src.m3_matching.paths import DEFAULT_LABELS_DIR, DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR

CLI_HELP = """Gán nhãn TAY cho M3 (task P3-04): chọn bài, xuất phiếu Excel, kiểm tra và nhập lại thành JSON.

Người điều phối chạy script này; các thành viên chỉ mở phiếu ``.xlsx`` và điền cột ``answer``.
Quy trình đầy đủ nằm trong tài liệu "Hướng dẫn gán nhãn thủ công – Milestone 3".

Các lệnh (chạy từ thư mục gốc repo):
    select    : chọn bài đủ điều kiện TRONG DẢI ID CÁ NHÂN của từng thành viên (khai báo ở
                ``configs/config.yaml`` -> ``m3_labeling.members``) -> ``assignment.csv``;
                ``--keep-existing`` giữ lại các bài của assignment cũ còn đạt điều kiện
    export    : tạo phiếu ``<thư mục>/<thành viên>/<yymm-id>.xlsx`` cho bài chưa có phiếu; phiếu
                của bài không còn trong assignment được dời vào ``<thư mục>/_khong_dung/``
    status    : đọc các phiếu đã thu về, in tiến độ và lỗi của từng người
    import    : phiếu đạt -> ``data/labels/m3_label_result/<yymm-id>.json``
                (``label_source = "manual"``)
    auto-pool : chọn 10% số bài (chưa gán tay) trong dải của từng người để gán TỰ ĐỘNG
    agree     : (tùy chọn, cần ``select --cross``) so hai người cùng gán một bài
    repair    : sửa danh sách thả xuống của phiếu tạo bởi bản cũ

Quy ước nhãn:
    - Một NHÃN là một cặp (entry BibTeX, reference) khớp nhau. Entry không khớp reference nào
      KHÔNG phải nhãn và không phải mẫu hợp lệ: không tính quota, không dùng để train, không vào
      |Q| của MRR@5 (Valid/Test).
    - Entry người gán chọn NONE vẫn được GHI LẠI với ``label_status = "no_match_confirmed"``
      (``groundtruth_arxiv_id = null``) để làm bộ chuẩn đo precision của luật gán tự động
      (``auto_label evaluate --gold-labels``, lỗi ``false_on_none``). ``train.py`` và
      ``split.py`` chỉ dùng record ``matched`` nên các record này không vào train/valid/test.
      Ô ``answer`` để TRỐNG thì không ghi gì (chưa ai xem, không biết khớp hay không).
    - Mỗi bài gán tay cần >= 20 cặp khớp; mỗi thành viên >= 5 bài và >= 100 cặp khớp.
    - Bài đã gán tay không được đưa qua gán tự động.
    - Bài tự động: 10% số bài chưa gán tay của TỪNG thành viên (tính theo số bài).

Dữ liệu mỗi bài: ``<raw-root>/<yymm-id>/`` chứa ``references.json`` và ``metadata.json`` (M1),
``<processed-root>/<yymm-id>/`` chứa ``refs.bib`` (M2). Chỉ bài CÓ ``refs.bib`` mới được chọn, để ``citation_key`` khớp bảng
``bibtex`` cuối cùng (xem ``corpus.py``).

Định dạng file nhãn tay ``data/labels/m3_label_result/<yymm-id>.json`` (theo thứ tự dòng
của phiếu; chỉ record ``matched`` là nhãn)::

    {"arxiv_id": "2410.14408", "label_source": "manual",
     "labels": [{"citation_key": "...", "groundtruth_arxiv_id": "2309.17219",
                 "label_status": "matched", "annotator": "kiet", "rule": null, "note": ""},
                {"citation_key": "...", "groundtruth_arxiv_id": null,
                 "label_status": "no_match_confirmed", "annotator": "kiet", "rule": null,
                 "note": ""}]}
"""


def _cmd_select(args: argparse.Namespace) -> int:
    old_rows: list[dict] = []
    if args.out.exists():
        if not (args.force or args.keep_existing):
            raise SystemExit(f"{args.out} đã tồn tại, chưa có --keep-existing hoặc --force")
        old_rows = read_assignment(args.out)
        backup = args.out.with_name(args.out.stem + "_cu.csv")
        write_assignment(old_rows, backup)
        logger.info("Đã sao lưu assignment cũ -> %s", backup)
    keep: dict[str, list[str]] = defaultdict(list)
    if args.keep_existing:
        for r in old_rows:  # giữ các bài gán tay chính thức cũ (không tính bài chéo)
            if r["role"] == "main":
                keep[r["member"]].append(r["arxiv_id"])

    ranges = {} if args.no_ranges else load_member_ranges(args.config)
    members = args.members or list(ranges)
    if not members:
        raise SystemExit("Không có thành viên: thiếu m3_labeling.members trong config và --members")
    if not ranges:
        logger.warning("Không dùng dải ID cá nhân: bài được chọn từ toàn bộ kho")
    auto_ids: set[str] = set()
    if args.auto_ids.is_file():
        auto_ids = {x.strip() for x in args.auto_ids.read_text(encoding="utf-8").splitlines() if x.strip()}
        logger.info("Loại %d bài đã chọn gán tự động (%s)", len(auto_ids), args.auto_ids)
    rows = select_papers(
        args.raw_root, members, processed_root=args.processed_root, per_member=args.per_member,
        cross=args.cross, min_entries=args.min_entries, max_entries=args.max_entries,
        min_candidates=args.min_candidates, scan=args.scan, seed=args.seed,
        ranges=ranges or None, keep=keep, exclude=auto_ids)
    write_assignment(rows, args.out)
    old_ids = {(r["member"], r["arxiv_id"]) for r in old_rows}
    new_ids = {(r["member"], r["arxiv_id"]) for r in rows}
    for m in members:
        mine = [r for r in rows if r["member"] == m and r["role"] == "main"]
        logger.info("  %-8s %d bài chính, %d entry, %d ứng viên", m, len(mine),
                    sum(int(r["n_entries"]) for r in mine), sum(int(r["n_candidates"]) for r in mine))
        if old_rows:
            kept = sorted(a for mm, a in old_ids & new_ids if mm == m)
            dropped = sorted(a for mm, a in old_ids - new_ids if mm == m)
            added = sorted(a for mm, a in new_ids - old_ids if mm == m)
            logger.info("           giữ %s | bỏ %s | mới %s", kept or "-", dropped or "-", added or "-")
    logger.info("Đã ghi %s (%d dòng, seed=%d)", args.out, len(rows), args.seed)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    rows = read_assignment(args.assignment)
    n_new = n_skip = 0
    cache: dict[str, PaperRecord] = {}
    for row in rows:
        path = worksheet_path(args.out_dir, row["member"], row["arxiv_id"])
        if path.exists() and not args.force:  # không ghi đè phiếu có thể đã được điền
            n_skip += 1
            continue
        aid = row["arxiv_id"]
        if aid not in cache:
            cache[aid] = _load(args.raw_root, aid, args.processed_root)
        build_worksheet(cache[aid], row.get("title", ""), row["member"], row["role"], path)
        n_new += 1
    logger.info("Đã tạo %d phiếu trong %s (bỏ qua %d phiếu đã có)", n_new, args.out_dir, n_skip)

    # Phiếu của bài không còn trong assignment: dời sang _khong_dung/ (không xóa) để không ai
    # gán nhầm, và để còn lấy lại nếu cần.
    wanted = {worksheet_path(args.out_dir, r["member"], r["arxiv_id"]).resolve() for r in rows}
    moved = []
    for member_dir in sorted(p for p in args.out_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for path in sorted(member_dir.glob("*.xlsx")):
            if path.resolve() not in wanted:
                dest = args.out_dir / "_khong_dung" / member_dir.name / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.replace(dest)
                moved.append(f"{member_dir.name}/{path.name}")
    if moved:
        logger.info("Đã dời %d phiếu không còn dùng sang %s: %s", len(moved),
                    args.out_dir / "_khong_dung", ", ".join(moved))
    return 0


def _print_status(results: list[SheetResult], assignment: list[dict]) -> bool:
    """In tiến độ; trả về True nếu đủ quota và không có lỗi."""
    by_member: dict[str, list[SheetResult]] = defaultdict(list)
    for r in results:
        by_member[r.member].append(r)
    members = list(dict.fromkeys(a["member"] for a in assignment))
    ok = True
    print(f"{'người':8} {'phiếu':>5} {'bài đạt':>7} {'cặp khớp':>8} {'NONE':>5} "
          f"{'trống':>5} {'lỗi':>4}")
    for m in members:
        rs = [r for r in by_member.get(m, []) if r.role != "cross"]
        good = [r for r in rs if not r.errors and len(r.labels) >= MIN_PAIRS_PER_PAPER]
        n_pairs = sum(len(r.labels) for r in good)
        print(f"{m:8} {len(rs):>5} {len(good):>7} {n_pairs:>8} {sum(r.n_none for r in rs):>5} "
              f"{sum(r.n_blank for r in rs):>5} "
              f"{sum(len(r.errors) for r in rs):>4}")
        if len(good) < MIN_PAPERS_PER_MEMBER or n_pairs < MIN_PAIRS_PER_MEMBER:
            ok = False
    for r in results:
        for e in r.errors:
            print(f"  LỖI   {r.member}/{to_folder_name(r.arxiv_id)}: {e}")
            ok = False
        for w in r.warnings:
            print(f"  CHÚ Ý {r.member}/{to_folder_name(r.arxiv_id)}: {w}")
    print("(bài đạt = không lỗi và >= 20 cặp khớp)")
    print("=> ĐỦ quota, không lỗi" if ok else
          f"=> CHƯA ĐẠT (mỗi người cần >= {MIN_PAPERS_PER_MEMBER} bài đạt và >= {MIN_PAIRS_PER_MEMBER} cặp khớp)")
    return ok


def _cmd_status(args: argparse.Namespace) -> int:
    assignment = read_assignment(args.assignment)
    results = collect(assignment, args.raw_root, args.processed_root, args.sheets)
    return 0 if _print_status(results, assignment) else 1


def _cmd_agree(args: argparse.Namespace) -> int:
    assignment = read_assignment(args.assignment)
    results = collect(assignment, args.raw_root, args.processed_root, args.sheets)
    main = {(r.arxiv_id): r for r in results if r.role == "main"}
    all_a, all_b, rows_out = [], [], []
    for r in results:
        if r.role != "cross" or r.arxiv_id not in main:
            continue
        m = main[r.arxiv_id]
        common = sorted(set(m.answers) & set(r.answers))
        a = [m.answers[k] or "NONE" for k in common]
        b = [r.answers[k] or "NONE" for k in common]
        agree = sum(x == y for x, y in zip(a, b))
        print(f"{to_folder_name(r.arxiv_id)}: {m.member} vs {r.member}: {agree}/{len(common)} "
              f"đồng ý, kappa={cohen_kappa(a, b):.3f}")
        for k, x, y in zip(common, a, b):
            if x != y:
                rows_out.append({"arxiv_id": r.arxiv_id, "citation_key": k,
                                 "nguoi_chinh": m.member, "dap_an_chinh": x,
                                 "nguoi_cheo": r.member, "dap_an_cheo": y})
        all_a += a
        all_b += b
    if not all_a:
        print("Chưa có cặp phiếu chính + chéo nào để so.")
        return 1
    print(f"TỔNG: {sum(x == y for x, y in zip(all_a, all_b))}/{len(all_a)} đồng ý "
          f"({sum(x == y for x, y in zip(all_a, all_b)) / len(all_a):.1%}), "
          f"kappa={cohen_kappa(all_a, all_b):.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["arxiv_id", "citation_key", "nguoi_chinh", "dap_an_chinh", "nguoi_cheo", "dap_an_cheo"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)
    print(f"{len(rows_out)} chỗ bất đồng -> {args.out}")
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    assignment = read_assignment(args.assignment)
    results = collect(assignment, args.raw_root, args.processed_root, args.sheets)
    ok = _print_status(results, assignment)
    if not ok and not args.allow_partial:
        print("Chưa nhập: còn lỗi hoặc chưa đủ quota")
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = n_matched = n_no_match = 0
    for r in results:
        if r.role == "cross" or r.errors or len(r.labels) < MIN_PAIRS_PER_PAPER:
            continue
        path = args.out_dir / f"{to_folder_name(r.arxiv_id)}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("label_source") != MANUAL:  # không đè nhãn auto bằng nhầm lẫn
                print(f"  BỎ QUA {path}: đang là nhãn {old.get('label_source')}")
                continue
        # Ghi cả matched lẫn no_match_confirmed (NONE); quota ở trên chỉ đếm matched.
        doc = {"arxiv_id": r.arxiv_id, "label_source": MANUAL, "labels": r.records}
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        n += 1
        n_matched += len(r.labels)
        n_no_match += len(r.records) - len(r.labels)
    print(f"Đã ghi {n} file nhãn tay vào {args.out_dir}: {n_matched} cặp matched, "
          f"{n_no_match} entry no_match_confirmed")
    return 0


def _cmd_auto_pool(args: argparse.Namespace) -> int:
    """Chọn ``fraction`` số bài chưa gán tay trong dải của từng người để gán TỰ ĐỘNG.

    Loại mọi bài đã có trong assignment; chỉ lấy bài có ``refs.bib`` không rỗng và ít nhất một ứng viên.
    """
    ranges = load_member_ranges(args.config)
    if not ranges:
        raise SystemExit("Chưa khai báo dải ID (m3_labeling.members trong config)")
    manual = {r["arxiv_id"] for r in read_assignment(args.assignment)} if args.assignment.is_file() else set()
    if not manual:
        logger.warning("Không có assignment gán tay: không loại được bài nào")
    by_id: dict[str, Path] = {}
    for name in sorted(os.listdir(args.raw_root)):  # chỉ đọc tên, không stat từng thư mục
        if _NEW_ID_RE.fullmatch(name.replace("-", ".")):
            by_id[from_folder_name(name)] = args.raw_root / name

    picked_all: list[str] = []
    summary = []
    for m, id_range in ranges.items():
        mine = [a for a in by_id if in_range(a, id_range)]
        base = [a for a in mine if a not in manual]
        target = math.ceil(args.fraction * len(base))
        pool = list(base)
        random.Random(f"{args.seed}-{m}").shuffle(pool)
        picked = []
        for aid in pool:
            d = by_id[aid]
            bib, refs = args.processed_root / d.name / "refs.bib", d / "references.json"
            if not (bib.is_file() and refs.is_file()) or "@" not in bib.read_text(encoding="utf-8", errors="ignore"):
                continue
            try:
                if not json.loads(refs.read_text(encoding="utf-8")):
                    continue
            except (json.JSONDecodeError, OSError):
                continue
            picked.append(aid)
            if len(picked) == target:
                break
        if len(picked) < target:
            raise SystemExit(f"{m}: chỉ có {len(picked)} bài dùng được cho gán tự động (cần {target})")
        logger.info("%-8s dải có %d bài, %d đã giao gán tay -> chọn %d bài (%.0f%%) gán tự động",
                    m, len(mine), len(mine) - len(base), len(picked), 100 * args.fraction)
        summary.append({"member": m, "so_bai_trong_dai": len(mine), "so_bai_gan_tay": len(mine) - len(base),
                        "muc_tieu": target, "da_chon": len(picked)})
        picked_all += picked
    assert not set(picked_all) & manual
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(picked_all) + "\n", encoding="utf-8")
    with args.out.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    logger.info("Đã ghi %d ID vào %s (tóm tắt: %s)", len(picked_all), args.out, args.out.with_suffix(".csv"))
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    """Sửa danh sách thả xuống của phiếu tạo bởi bản cũ (công thức có "=" thừa); giữ nguyên đáp án."""
    n_fixed = 0
    for path in sorted(args.dir.rglob("*.xlsx")):
        wb = load_workbook(path)
        if SHEET_LABEL not in wb.sheetnames:
            continue
        changed = False
        for dv in wb[SHEET_LABEL].data_validations.dataValidation:
            if dv.formula1 and dv.formula1.startswith("="):
                dv.formula1 = dv.formula1[1:]
                changed = True
        if changed:
            wb.save(path)
            n_fixed += 1
    print(f"Đã sửa danh sách thả xuống của {n_fixed} phiếu trong {args.dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=CLI_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_DIR,
                        help="thư mục bài M1 <yymm-id>/ (references.json, metadata.json); "
                             f"mặc định: {DEFAULT_RAW_DIR.as_posix()}")
        sp.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_DIR,
                        help="thư mục bài M2 <yymm-id>/ (refs.bib); "
                             f"mặc định: {DEFAULT_PROCESSED_DIR.as_posix()}")

    sp = sub.add_parser("select", help="chọn bài và phân công")
    common(sp)
    sp.add_argument("--members", nargs="+", default=None,
                    help="chỉ chọn cho những người này; mặc định = mọi người trong config")
    sp.add_argument("--config", type=Path, default=Path("configs/config.yaml"),
                    help="đọc dải ID cá nhân ở m3_labeling.members")
    sp.add_argument("--no-ranges", action="store_true",
                    help="bỏ qua dải ID, chọn từ toàn bộ kho (khi đó phải có --members)")
    sp.add_argument("--per-member", type=int, default=5,
                    help="số bài gán tay chính thức mỗi người")
    sp.add_argument("--cross", action="store_true",
                    help="(tùy chọn) thêm 1 bài chéo/người để đo đồng thuận bằng lệnh agree")
    sp.add_argument("--min-entries", type=int, default=25)
    sp.add_argument("--max-entries", type=int, default=40)
    sp.add_argument("--min-candidates", type=int, default=25,
                    help="ít nhất N ứng viên (mặc định: hơn 20 reference, vì mỗi bài cần >= 20 cặp khớp)")
    sp.add_argument("--scan", type=int, default=None, help="chỉ xét N bài ngẫu nhiên đầu (cho nhanh)")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out", type=Path, default=Path("data/labels/manual/assignment.csv"))
    sp.add_argument("--keep-existing", action="store_true",
                    help="giữ các bài của assignment cũ còn đạt điều kiện, chỉ chọn mới phần thiếu")
    sp.add_argument("--force", action="store_true", help="chọn lại từ đầu, bỏ assignment cũ")
    sp.add_argument("--auto-ids", type=Path, default=Path("data/labels/auto_ids.txt"),
                    help="danh sách bài gán tự động; các bài này không được chọn để gán tay")
    sp.set_defaults(func=_cmd_select)

    sp = sub.add_parser("auto-pool", help="chọn 10%% bài/người để gán tự động")
    common(sp)
    sp.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    sp.add_argument("--assignment", type=Path, default=Path("data/labels/manual/assignment.csv"))
    sp.add_argument("--fraction", type=float, default=0.10)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out", type=Path, default=Path("data/labels/auto_ids.txt"))
    sp.set_defaults(func=_cmd_auto_pool)

    sp = sub.add_parser("export", help="tạo phiếu Excel")
    common(sp)
    sp.add_argument("--assignment", type=Path, default=Path("data/labels/manual/assignment.csv"))
    sp.add_argument("--out-dir", type=Path, default=Path("data/labels/manual/phieu"))
    sp.add_argument("--force", action="store_true", help="ghi đè phiếu đã có (MẤT phần đã điền)")
    sp.set_defaults(func=_cmd_export)

    sp = sub.add_parser("repair", help="sửa danh sách thả xuống của phiếu tạo bởi bản cũ")
    sp.add_argument("--dir", type=Path, default=Path("data/labels/manual/phieu"))
    sp.set_defaults(func=_cmd_repair)

    for name, func, help_ in (("status", _cmd_status, "tiến độ + lỗi"),
                              ("agree", _cmd_agree, "đồng thuận bài chéo"),
                              ("import", _cmd_import, "phiếu -> JSON")):
        sp = sub.add_parser(name, help=help_)
        common(sp)
        sp.add_argument("--assignment", type=Path, default=Path("data/labels/manual/assignment.csv"))
        sp.add_argument("--sheets", type=Path, default=Path("data/labels/manual/_xong"),
                        help="thư mục phiếu đã thu về, dạng <sheets>/<thành viên>/<yymm-id>.xlsx "
                             "(mặc định: data/labels/manual/_xong)")
        if name == "agree":
            sp.add_argument("--out", type=Path, default=Path("data/labels/manual/bat_dong.csv"))
        if name == "import":
            sp.add_argument("--out-dir", type=Path, default=DEFAULT_LABELS_DIR,
                            help="thư mục ghi file nhãn tay <yymm-id>.json "
                                 f"(mặc định: {DEFAULT_LABELS_DIR.as_posix()})")
            sp.add_argument("--allow-partial", action="store_true")
        sp.set_defaults(func=func)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)
