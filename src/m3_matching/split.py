"""P4-01 (Owner: Kiệt) – Chia Train/Valid/Test theo bài, ghi ``data/labels/split.json``.

Quy tắc (đề M3 + phản hồi của giảng viên)
-----------------------------------------
* Chia trên **toàn nhóm**: Valid và Test mỗi tập có ``k`` bài manual + ``k`` bài auto
  (``k`` = số thành viên); mọi bài đã gán nhãn còn lại vào Train.
* Quy ước của nhóm: **mỗi thành viên góp đúng 1 bài manual + 1 bài auto vào Valid và 1 + 1
  vào Test**, để cả 5 dải ID đều có mặt trong tập đánh giá. Thành viên của một bài xác định
  theo dải ID cá nhân đọc từ ``configs/config.yaml`` trường ``m3_labeling.members``
  (nguồn duy nhất, xem :func:`load_member_ranges`).
* Bài gán tay không được đưa qua pipeline auto: một bài chỉ có một nguồn nhãn.
* Bài auto được chọn vào Valid/Test phải có ít nhất ``min_auto_matched`` cặp matched (|Q|
  chỉ tính các cặp matched, bài không có cặp nào thì vô dụng khi đánh giá).
* Chọn ngẫu nhiên có ``seed`` và **độc lập theo từng (thành viên, nguồn)**: mỗi bài có một
  điểm băm ``sha1(seed:source:arxiv_id)``, lấy 2 bài điểm nhỏ nhất (bài 1 -> Test, bài 2 ->
  Valid). Nhờ vậy thêm/thay bài manual của một người không làm đổi bài của người khác hay
  bài auto đã chọn.

Nguồn bài manual/auto: trường ``label_source`` trong file nhãn. Chỉ bài đã có file nhãn mới được
chia. ``manual/assignment.csv`` (nếu truyền ``--assignment``) chỉ dùng để KIỂM TRA và cảnh báo
(:func:`check_assignment`), không ảnh hưởng việc chia tập.

Chạy::

    python -m src.m3_matching.split --config configs/config.yaml --labels data/labels --seed 42
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

log = logging.getLogger("m3.split")

MANUAL, AUTO = "manual", "auto"
EVAL_PARTS: tuple[str, ...] = ("test", "valid")  # thứ tự lấy: bài điểm nhỏ nhất -> test

DEFAULT_CONFIG = Path("configs/config.yaml")

#: Một dải ID: (tên thành viên, đầu dải, cuối dải), hai đầu đều tính; mỗi đầu là (yymm, số).
MemberRange = tuple[str, tuple[int, int], tuple[int, int]]


class SplitError(ValueError):
    """Không chia được tập theo quy tắc (thiếu bài, bài có hai nguồn nhãn...)."""


def _id_key(arxiv_id: str) -> tuple[int, int]:
    """``"2410.13025"`` -> ``(2410, 13025)``; ném ValueError nếu không phải ID dạng mới."""
    yymm, num = str(arxiv_id).strip().split(".")
    return int(yymm), int(num)


def parse_member_ranges(members: Mapping[str, str]) -> tuple[MemberRange, ...]:
    """Đọc ``{tên: "yymm.nnnnn-yymm.nnnnn"}`` (giữ nguyên thứ tự), kiểm tra dải hợp lệ, không chồng nhau."""
    ranges: list[MemberRange] = []
    for name, spec in members.items():
        try:
            lo_s, hi_s = str(spec).split("-")
            lo, hi = _id_key(lo_s), _id_key(hi_s)
        except ValueError as exc:
            raise SplitError(f"dải của '{name}' sai dạng 'yymm.nnnnn-yymm.nnnnn': {spec!r}") from exc
        if lo > hi:
            raise SplitError(f"dải của '{name}' có đầu lớn hơn cuối: {spec!r}")
        ranges.append((str(name), lo, hi))
    ordered = sorted(ranges, key=lambda r: r[1])
    for a, b in zip(ordered, ordered[1:]):
        if b[1] <= a[2]:
            raise SplitError(f"dải của '{a[0]}' và '{b[0]}' chồng nhau")
    if not ranges:
        raise SplitError("m3_labeling.members rỗng")
    return tuple(ranges)


def load_member_ranges(config_path: str | Path = DEFAULT_CONFIG) -> tuple[MemberRange, ...]:
    """Dải ID cá nhân từ ``m3_labeling.members`` của file config (thứ tự như trong file)."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    members = (cfg.get("m3_labeling") or {}).get("members")
    if not members:
        raise SplitError(f"{config_path}: thiếu m3_labeling.members")
    return parse_member_ranges(members)


def member_of(arxiv_id: str, ranges: Sequence[MemberRange]) -> str | None:
    """Thành viên sở hữu dải ID chứa ``arxiv_id`` (dạng mới ``yymm.nnnnn``); ``None`` nếu ngoài dải."""
    try:
        key = _id_key(arxiv_id)
    except ValueError:
        return None
    for name, lo, hi in ranges:
        if lo <= key <= hi:
            return name
    return None


def _score(seed: int, source: str, arxiv_id: str) -> str:
    return hashlib.sha1(f"{seed}:{source}:{arxiv_id}".encode()).hexdigest()


def read_label_files(labels_dir: str | Path) -> dict[str, dict[str, Any]]:
    """``{arxiv_id: {"label_source", "n_matched"}}`` từ mọi ``*.json`` (trừ ``split.json``)."""
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(Path(labels_dir).glob("*.json")):
        if p.name == "split.json":
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        aid = doc["arxiv_id"]
        if aid in out:
            raise SplitError(f"bài {aid} có nhiều hơn một file nhãn ({p.name})")
        n_matched = sum(1 for r in doc.get("labels", [])
                        if r.get("groundtruth_arxiv_id") and r.get("label_status", "matched") == "matched")
        out[aid] = {"label_source": doc.get("label_source"), "n_matched": n_matched}
    return out


def read_assignment(path: str | Path | None) -> dict[str, str]:
    """``{arxiv_id: member}`` của các bài ``role=main`` trong ``assignment.csv`` (nếu có)."""
    if path is None or not Path(path).exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["arxiv_id"].strip(): r["member"].strip()
                for r in csv.DictReader(f) if r.get("role", "main").strip() == "main"}


def make_split(
    label_files: Mapping[str, Mapping[str, Any]],
    planned_manual: Mapping[str, str] | None = None,
    *,
    ranges: Sequence[MemberRange],
    seed: int = 42,
    min_auto_matched: int = 5,
    allow_missing: bool = False,
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Tạo ``split`` = ``{arxiv_id: {"partition", "label_source", "member"}}``.

    Args:
        label_files: Kết quả :func:`read_label_files`.
        planned_manual: Bài manual đã phân công (``{arxiv_id: member}``), kể cả chưa có file nhãn.
        ranges: Dải ID của từng thành viên (:func:`load_member_ranges`); mỗi thành viên góp
            1 manual + 1 auto vào Test và Valid.
        seed: Hạt giống của phép chọn.
        min_auto_matched: Số cặp matched tối thiểu để một bài auto được vào Valid/Test.
        allow_missing: ``True`` thì thành viên thiếu bài chỉ bị cảnh báo (dùng khi nhãn còn dở);
            ``False`` thì ném :class:`SplitError`.

    Returns:
        ``(split, warnings)``.
    """
    planned_manual = dict(planned_manual or {})
    members = [name for name, _, _ in ranges]
    warnings: list[str] = []
    errors: list[str] = []

    source: dict[str, str] = {}
    for aid, info in label_files.items():
        src = info.get("label_source")
        if src not in (MANUAL, AUTO):
            errors.append(f"bài {aid}: label_source '{src}' không hợp lệ")
            continue
        source[aid] = src
    for aid in planned_manual:
        if source.get(aid) == AUTO:
            errors.append(f"bài {aid}: đã phân công gán tay nhưng lại có nhãn auto "
                          "(bài gán tay không được qua pipeline auto)")
        source.setdefault(aid, MANUAL)

    owner: dict[str, str] = {}
    for aid in source:
        m = member_of(aid, ranges)
        if aid in planned_manual and m is not None and planned_manual[aid] != m:
            errors.append(f"bài {aid}: assignment.csv ghi '{planned_manual[aid]}' nhưng dải ID thuộc '{m}'")
        m = m or planned_manual.get(aid)
        if m is None or m not in members:
            errors.append(f"bài {aid}: không thuộc dải ID của thành viên nào")
            continue
        owner[aid] = m
    if errors:
        raise SplitError("\n  - ".join(["không tạo được split:"] + errors[:30]))

    split = {aid: {"partition": "train", "label_source": source[aid], "member": owner[aid]}
             for aid in sorted(owner)}
    for m in members:
        for src in (MANUAL, AUTO):
            pool = [aid for aid in owner if owner[aid] == m and source[aid] == src]
            if src == AUTO:
                pool = [aid for aid in pool if label_files[aid]["n_matched"] >= min_auto_matched]
            pool.sort(key=lambda aid: _score(seed, src, aid))
            for part, aid in zip(EVAL_PARTS, pool):
                split[aid]["partition"] = part
            if len(pool) < len(EVAL_PARTS):
                msg = (f"{m}: chỉ có {len(pool)} bài {src} đủ điều kiện, cần {len(EVAL_PARTS)} "
                       f"(1 Test + 1 Valid)")
                if not allow_missing:
                    raise SplitError(msg)
                warnings.append(msg)
            n_train = len(pool) - len(EVAL_PARTS)
            if src == MANUAL and n_train < 1 and pool:
                warnings.append(f"{m}: không còn bài manual nào cho Train")
    return split, warnings


def check_assignment(
    label_files: Mapping[str, Mapping[str, Any]],
    assignment: Mapping[str, str],
    ranges: Sequence[MemberRange],
) -> list[str]:
    """Đối chiếu ``assignment.csv`` (bài được phân công gán tay) với các file nhãn hiện có.

    Returns:
        Danh sách cảnh báo: bài phân công nhưng chưa có file nhãn, bài phân công gán tay nhưng
        file nhãn lại là auto, hoặc thành viên ghi trong CSV khác dải ID trong config.
    """
    warnings: list[str] = []
    for aid, member in sorted(assignment.items()):
        owner = member_of(aid, ranges)
        if owner is not None and owner != member:
            warnings.append(f"bài {aid}: assignment.csv ghi '{member}' nhưng dải ID thuộc '{owner}'")
        info = label_files.get(aid)
        if info is None:
            warnings.append(f"bài {aid} ({member}): được phân công gán tay nhưng chưa có file nhãn")
        elif info.get("label_source") != MANUAL:
            warnings.append(f"bài {aid} ({member}): được phân công gán tay nhưng file nhãn là "
                            f"'{info.get('label_source')}'")
    return warnings


def summarize(split: Mapping[str, Mapping[str, str]]) -> str:
    """Bảng markdown: số bài theo thành viên x (partition, nguồn)."""
    cols = [(p, s) for p in ("train", "valid", "test") for s in (MANUAL, AUTO)]
    members = sorted({v["member"] for v in split.values()})
    head = "| Thành viên | " + " | ".join(f"{p}/{s}" for p, s in cols) + " |"
    lines = [head, "|---|" + "---|" * len(cols)]
    for m in members:
        cnt = [sum(1 for v in split.values() if v["member"] == m and v["partition"] == p
                   and v["label_source"] == s) for p, s in cols]
        lines.append(f"| {m} | " + " | ".join(map(str, cnt)) + " |")
    return "\n".join(lines)


def auto_quota_report(split: Mapping[str, Mapping[str, str]], range_counts: Mapping[str, int]) -> list[str]:
    """Kiểm mốc auto >= 10% số bài NGOÀI nhóm manual, tính theo từng thành viên (theo số paper)."""
    errors: list[str] = []
    for m, n_range in range_counts.items():
        n_manual = sum(1 for v in split.values() if v["member"] == m and v["label_source"] == MANUAL)
        n_auto = sum(1 for v in split.values() if v["member"] == m and v["label_source"] == AUTO)
        need = math.ceil(0.10 * (n_range - n_manual))
        if n_auto < need:
            errors.append(f"{m}: {n_auto} bài auto, cần >= {need} (10% của {n_range - n_manual})")
    return errors


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG),
                    help="file config chứa m3_labeling.members (dải ID của từng thành viên)")
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--assignment", default=None,
                    help="(tùy chọn) assignment.csv để kiểm tra bài gán tay; không ảnh hưởng split")
    ap.add_argument("--range-counts", default="data/labels/auto_ids.csv",
                    help="CSV có cột member, so_bai_trong_dai để kiểm mốc 10%% theo thành viên")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-auto-matched", type=int, default=5)
    ap.add_argument("--allow-missing", action="store_true",
                    help="chỉ cảnh báo khi một thành viên thiếu bài (nhãn còn dở)")
    ap.add_argument("--out", default=None, help="mặc định <labels>/split.json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    ranges = load_member_ranges(args.config)
    label_files = read_label_files(args.labels)
    for w in check_assignment(label_files, read_assignment(args.assignment), ranges):
        log.warning("assignment: %s", w)
    split, warnings = make_split(label_files, ranges=ranges, seed=args.seed, min_auto_matched=args.min_auto_matched,
                                 allow_missing=args.allow_missing)
    for w in warnings:
        log.warning(w)
    if args.range_counts and Path(args.range_counts).exists():
        with open(args.range_counts, encoding="utf-8-sig", newline="") as f:
            counts = {r["member"]: int(r["so_bai_trong_dai"]) for r in csv.DictReader(f)}
        for e in auto_quota_report(split, counts):
            log.warning("quota: %s", e)
    out = Path(args.out) if args.out else Path(args.labels) / "split.json"
    out.write_text(json.dumps(split, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print(summarize(split))
    print(f"Đã ghi {out} ({len(split)} bài)")


if __name__ == "__main__":
    main()
