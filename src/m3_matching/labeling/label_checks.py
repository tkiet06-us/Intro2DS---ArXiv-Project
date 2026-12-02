"""Kiểm tra nhãn và split trước khi huấn luyện: tính hợp lệ từng bài và ngưỡng số lượng nhãn."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from src.m3_matching.data.labels import (
    AUTO,
    MANUAL,
    MATCHED,
    NO_MATCH,
    UNRESOLVED,
    LabelError,
    LabelRecord,
)
from src.m3_matching.data.papers import Paper
from src.m3_matching.evaluation import PARTITIONS, SOURCES, is_valid_arxiv_id

#: Ngưỡng tối thiểu, tính theo từng thành viên rồi nhân với ``members``.
MANUAL_PUBS_PER_MEMBER = 5
MANUAL_ENTRIES_PER_MEMBER = 100
AUTO_PUBS_PER_MEMBER = 2
AUTO_MIN_FRACTION = 0.10  # tỉ lệ tối thiểu số bài auto trên số bài NGOÀI nhóm manual


def _n_matched(paper: Paper) -> int:
    return sum(1 for r in paper.label_records if r.status == MATCHED)


def check_quota(
    papers: Sequence[Paper], *, members: int = 5, n_publications: int | None = None
) -> list[str]:
    """Kiểm tra ngưỡng gán nhãn toàn nhóm; trả về danh sách lỗi ``"quota: ..."`` (rỗng = đạt).

    Nhóm ``members`` người cần ``>= 5k`` bài manual với ``>= 100k`` cặp matched, và số bài auto
    ``>= 2k`` và ``>= 10%`` số bài ngoài nhóm manual. Mốc 10% chỉ kiểm khi biết ``n_publications``
    (tổng số bài của corpus). Ngưỡng ``>= 20`` cặp mỗi bài manual nằm ở :func:`check_labels`.
    """
    errors: list[str] = []
    manual = [p for p in papers if p.source == MANUAL]
    auto = [p for p in papers if p.source == AUTO]
    # "Nhãn" là cặp entry-reference ghép được: chỉ đếm record matched.
    n_manual_entries = sum(_n_matched(p) for p in manual)

    need_manual = MANUAL_PUBS_PER_MEMBER * members
    if len(manual) < need_manual:
        errors.append(f"quota: {len(manual)} bài manual, cần >= {need_manual}")
    need_entries = MANUAL_ENTRIES_PER_MEMBER * members
    if n_manual_entries < need_entries:
        errors.append(f"quota: {n_manual_entries} cặp matched manual, cần >= {need_entries}")

    need_auto = AUTO_PUBS_PER_MEMBER * members
    if n_publications is not None:
        outside_manual = n_publications - len(manual)
        if outside_manual < 0:
            errors.append(f"quota: n_publications={n_publications} nhỏ hơn số bài manual "
                          f"({len(manual)})")
        else:
            # Làm tròn LÊN: 10% của 2.475 bài là 247,5 -> cần 248 bài.
            need_auto = max(need_auto, math.ceil(AUTO_MIN_FRACTION * outside_manual))
    if len(auto) < need_auto:
        errors.append(f"quota: {len(auto)} bài auto, cần >= {need_auto}")
    return errors


def _check_record(r: LabelRecord, *, where: str, source: str, pool: set[str], keys: set[str]) -> list[str]:
    """Lỗi của một bản ghi nhãn: khóa, đáp án, trạng thái và rule."""
    errors: list[str] = []
    if r.citation_key not in keys:
        errors.append(f"{where}: không có trong bảng bibtex của bài")
    if r.groundtruth is not None:
        if not is_valid_arxiv_id(r.groundtruth):
            errors.append(f"{where}: groundtruth '{r.groundtruth}' sai dạng chuẩn")
        elif r.groundtruth not in pool:
            errors.append(f"{where}: groundtruth '{r.groundtruth}' không nằm trong pool")
    if r.status not in (MATCHED, NO_MATCH, UNRESOLVED):
        errors.append(f"{where}: label_status '{r.status}' không hợp lệ")
    elif (r.groundtruth is not None) != (r.status == MATCHED):
        errors.append(f"{where}: groundtruth null/khác null không khớp status '{r.status}'")
    elif r.status == NO_MATCH and source != MANUAL:
        errors.append(f"{where}: no_match_confirmed chỉ dành cho bài manual")
    elif r.status == UNRESOLVED and source != AUTO:
        errors.append(f"{where}: bài manual không có unresolved")
    if source == AUTO and r.status == MATCHED and not r.rule:
        errors.append(f"{where}: record auto matched phải có rule")
    return errors


def _check_paper(p: Paper, min_manual_entries: int) -> list[str]:
    """Lỗi của một bài: partition, nguồn nhãn, pool, từng bản ghi và độ phủ nhãn."""
    errors: list[str] = []
    tag = f"bài {p.arxiv_id}"
    if p.partition not in PARTITIONS:
        errors.append(f"{tag}: partition '{p.partition}' không hợp lệ")
    if p.source not in SOURCES:
        errors.append(f"{tag}: label_source '{p.source}' không hợp lệ")
    if p.file_source is None and not p.label_records:
        errors.append(f"{tag}: có trong split.json nhưng không có file nhãn")
    elif p.file_source is not None and p.file_source != p.source:
        errors.append(f"{tag}: label_source file ({p.file_source}) khác split.json ({p.source})")

    pool = set(p.candidate_ids)
    bad_pool = [i for i in pool if not is_valid_arxiv_id(i)]
    if bad_pool:
        errors.append(f"{tag}: ref_arxiv_id sai dạng chuẩn: {bad_pool[:3]}")
    keys = set(p.keys)

    seen: set[str] = set()
    for r in p.label_records:
        where = f"{tag}/{r.citation_key}"
        if r.citation_key in seen:
            errors.append(f"{where}: citation_key trùng trong file nhãn")
        seen.add(r.citation_key)
        errors += _check_record(r, where=where, source=p.source, pool=pool, keys=keys)

    if p.source == AUTO:
        missing = keys - seen
        if missing:
            errors.append(f"{tag}: bài auto thiếu nhãn cho {len(missing)} entry "
                          f"(ví dụ {sorted(missing)[:3]})")
    elif p.source == MANUAL and _n_matched(p) < min_manual_entries:
        errors.append(f"{tag}: bài manual chỉ có {_n_matched(p)} cặp matched "
                      f"(cần >= {min_manual_entries})")
    return errors


def _check_partition_sizes(papers: Sequence[Paper], members: int) -> list[str]:
    """Valid/Test có đúng ``members`` bài mỗi nguồn; Train có bài manual."""
    errors: list[str] = []
    counts: dict[tuple[str, str], int] = {}
    for p in papers:
        counts[(p.partition, p.source)] = counts.get((p.partition, p.source), 0) + 1
    for part in ("valid", "test"):
        for src in SOURCES:
            if counts.get((part, src), 0) != members:
                errors.append(f"split: {part} có {counts.get((part, src), 0)} bài {src}, "
                              f"cần đúng {members}")
    if counts.get(("train", MANUAL), 0) == 0:
        errors.append("split: tập train không có bài manual")
    return errors


def _check_member_balance(papers: Sequence[Paper], members: int) -> list[str]:
    """Quy ước nhóm: mỗi thành viên góp đúng 1 manual + 1 auto vào mỗi tập Valid/Test."""
    eval_papers = [p for p in papers if p.partition in ("valid", "test")]
    no_member = [p.arxiv_id for p in eval_papers if not p.member]
    if no_member:
        return [f"split: {len(no_member)} bài valid/test thiếu trường member "
                f"(ví dụ {no_member[:3]})"]
    errors: list[str] = []
    names = sorted({p.member for p in eval_papers})
    if len(names) != members:
        errors.append(f"split: valid/test có {len(names)} thành viên ({names}), cần {members}")
    per: dict[tuple[str, str, str], int] = {}
    for p in eval_papers:
        key = (p.member, p.partition, p.source)
        per[key] = per.get(key, 0) + 1
    for m in names:
        for part in ("valid", "test"):
            for src in SOURCES:
                if per.get((m, part, src), 0) != 1:
                    errors.append(f"split: thành viên {m} có {per.get((m, part, src), 0)} bài "
                                  f"{src} trong {part}, cần đúng 1")
    return errors


def check_labels(
    papers: Sequence[Paper],
    *,
    members: int = 5,
    min_manual_entries: int = 20,
    label_files: Mapping[str, Any] | None = None,
    n_publications: int | None = None,
    enforce_quota: bool = True,
) -> list[str]:
    """Kiểm tra nhãn trước khi train; trả về danh sách lỗi (rỗng = đạt).

    ``members`` là số thành viên: Test và Valid mỗi tập có ``members`` bài manual và ``members``
    bài auto. ``enforce_quota`` bật thêm :func:`check_quota` (ngưỡng toàn nhóm); tắt khi nhãn
    còn gán dở. ``label_files`` không được dùng, chỉ giữ để tương thích.
    """
    errors: list[str] = []
    for p in papers:
        errors += _check_paper(p, min_manual_entries)
    errors += _check_partition_sizes(papers, members)
    errors += _check_member_balance(papers, members)
    ids = [p.arxiv_id for p in papers]
    if len(ids) != len(set(ids)):
        errors.append("split: có bài xuất hiện nhiều lần")
    if enforce_quota:
        errors += check_quota(papers, members=members, n_publications=n_publications)
    return errors


def assert_labels_ok(papers: Sequence[Paper], **kwargs: Any) -> None:
    errors = check_labels(papers, **kwargs)
    if errors:
        shown = "\n  - ".join(errors[:30])
        more = f"\n  ... và {len(errors) - 30} lỗi khác" if len(errors) > 30 else ""
        raise LabelError(f"check_labels thấy {len(errors)} lỗi:\n  - {shown}{more}")
