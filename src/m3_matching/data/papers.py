"""Gộp bảng ``bibtex`` + ``references`` + ngữ cảnh M2 + nhãn thành đối tượng :class:`Paper` cho từng bài."""
from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.common.ids import to_folder_name
from src.m3_matching.data.labels import LabelRecord
from src.m3_matching.modeling.features.citation import (
    DEFAULT_CITE_KINDS,
    CiteSource,
    EntryContext,
    build_entry_contexts,
)
from src.m3_matching.paths import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR
from src.schemas import Bibtex, Reference

log = logging.getLogger(__name__)


@dataclass
class Paper:
    """Một bài báo: toàn bộ entry sau dedup, toàn bộ pool reference, ngữ cảnh M2, nhãn và split."""

    arxiv_id: str
    partition: str
    source: str  # manual | auto (theo split.json)
    entries: list[Bibtex]
    candidates: list[Reference]  # đã khử trùng ID, sắp tăng dần theo ref_arxiv_id
    label_records: list[LabelRecord] = field(default_factory=list)
    file_source: str | None = None  # label_source ghi trong file nhãn, để kiểm tra
    raw_texts: list[str | None] | None = None
    contexts: list[EntryContext | None] | None = None  # song song với entries, lấy từ cây M2
    tensor: np.ndarray | None = None  # (m, n, F) thô, còn NaN
    member: str | None = None  # thành viên sở hữu bài (theo split.json)

    @property
    def candidate_ids(self) -> list[str]:
        return [c.ref_arxiv_id for c in self.candidates]

    @property
    def keys(self) -> list[str]:
        return [e.citation_key for e in self.entries]

    @property
    def labels(self) -> dict[str, LabelRecord]:
        return {r.citation_key: r for r in self.label_records}


def _none(value: Any) -> Any:
    """NaN/NA của pandas -> None; mảng numpy -> list."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return [str(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value.item() if isinstance(value, np.generic) else value


def _field_names(cls: type) -> set[str]:
    if hasattr(cls, "model_fields"):  # pydantic v2
        return set(cls.model_fields)
    if hasattr(cls, "__fields__"):  # pydantic v1
        return set(cls.__fields__)
    return {f.name for f in dataclasses.fields(cls)}


def _make(cls: type, row: Mapping[str, Any], list_fields: Sequence[str]) -> Any:
    names = _field_names(cls)
    data = {k: _none(v) for k, v in row.items() if k in names}
    for name in list_fields:
        v = data.get(name)
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                v = [v]
        data[name] = [str(x) for x in v] if v else []
    if data.get("year") is not None:
        try:
            data["year"] = int(data["year"])
        except (TypeError, ValueError):
            data["year"] = None
    return cls(**data)


def read_table(path: str | Path):
    """Đọc bảng .parquet (hoặc thư mục shard), .csv, .jsonl thành DataFrame."""
    import pandas as pd

    path = Path(path)
    if path.is_dir() or path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix in (".jsonl", ".json"):
        return pd.read_json(path, lines=True)
    raise ValueError(f"không đọc được định dạng {path.suffix}")


def load_papers(
    bibtex_df: Any,
    references_df: Any,
    split: Mapping[str, Mapping[str, str]],
    label_files: Mapping[str, Mapping[str, Any]],
    raw_text_column: str = "raw_text",
    *,
    cite_sources: Mapping[str, Sequence[CiteSource]] | None = None,
    default_dates: Mapping[str, str | None] | None = None,
    contexts: Mapping[str, Sequence[EntryContext | None]] | None = None,
) -> list[Paper]:
    """Gộp bảng ``bibtex`` và ``references`` theo bài, chỉ giữ các bài có trong ``split``.

    Khử trùng: entry theo ``citation_key`` (giữ dòng đầu); reference theo ``ref_arxiv_id`` (ưu
    tiên dòng có tiêu đề). Pool sắp tăng dần theo ``ref_arxiv_id`` để tie-break xác định.
    Nếu truyền ``contexts`` hoặc ``cite_sources`` / ``default_dates``, gắn ``Paper.contexts``
    song song với ``entries``.
    """
    bib_by = {k: g for k, g in bibtex_df.groupby("arxiv_id")}
    ref_by = {k: g for k, g in references_df.groupby("arxiv_id")}
    papers: list[Paper] = []
    for aid in sorted(split):
        bib = bib_by.get(aid)
        ref = ref_by.get(aid)
        entries: list[Bibtex] = []
        raws: list[str | None] = []
        if bib is not None:
            seen: set[str] = set()
            for row in bib.to_dict("records"):
                key = row["citation_key"]
                if key in seen:
                    continue
                seen.add(key)
                entries.append(_make(Bibtex, row, ["authors"]))
                raws.append(_none(row.get(raw_text_column)))
        cands: list[Reference] = []
        if ref is not None:
            best: dict[str, Reference] = {}
            for row in ref.to_dict("records"):
                r = _make(Reference, row, ["ref_authors"])
                rid = str(r.ref_arxiv_id).strip()
                old = best.get(rid)
                if old is None or (not old.ref_title and r.ref_title):
                    best[rid] = r
            cands = [best[k] for k in sorted(best)]
        paper_contexts: list[EntryContext | None] | None = None
        if contexts is not None and aid in contexts:
            paper_contexts = list(contexts[aid])
        elif cite_sources is not None or default_dates is not None:
            sources = cite_sources.get(aid, ()) if cite_sources is not None else ()
            default_date = default_dates.get(aid) if default_dates is not None else None
            paper_contexts = build_entry_contexts(
                [e.citation_key for e in entries],
                sources,
                default_date=default_date,
            )
        lf = label_files.get(aid, {})
        papers.append(Paper(
            arxiv_id=aid, partition=split[aid]["partition"], source=split[aid]["label_source"],
            entries=entries, candidates=cands, label_records=list(lf.get("records", [])),
            file_source=lf.get("label_source"),
            raw_texts=raws if any(r is not None for r in raws) else None,
            contexts=paper_contexts,
            member=split[aid].get("member"),
        ))
    return papers


def load_papers_from_dirs(
    split: Mapping[str, Mapping[str, str]],
    label_files: Mapping[str, Mapping[str, Any]],
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    processed_dir: str | Path | None = DEFAULT_PROCESSED_DIR,
    *,
    raw_text_column: str = "raw_text",
    kinds: tuple[str, ...] = DEFAULT_CITE_KINDS,
    require_metadata: bool = True,
) -> list[Paper]:
    """Đọc trực tiếp từ ``raw_dir`` (``metadata.json``, ``references.json``) và ``processed_dir`` (``refs.bib``, ``hierarchy.json``).

    Khi ``require_metadata=True``, các bài thiếu ``metadata.json`` trong ``raw_dir`` bị bỏ qua.
    Bài ``empty_record`` (PDF-only, không có ``refs.bib``/``hierarchy.json``) vẫn được giữ lại.
    """
    from src.m3_matching.data.raw_loader import (
        load_hierarchy_cite_sources,
        load_paper_dates,
        load_raw_tables,
    )

    raw_root = Path(raw_dir)
    proc_root = Path(processed_dir) if processed_dir is not None else raw_root
    if require_metadata:
        valid_split: dict[str, Mapping[str, str]] = {}
        for aid in sorted(split):
            meta_path = raw_root / to_folder_name(aid) / "metadata.json"
            if not meta_path.is_file():
                log.warning("bài %s thiếu metadata.json trong %s: bỏ qua", aid, raw_root)
                continue
            valid_split[aid] = split[aid]
    else:
        valid_split = dict(split)

    valid_ids = sorted(valid_split)
    bib_df, ref_df = load_raw_tables(
        raw_root, valid_ids, processed_dir=proc_root, require_metadata=require_metadata
    )
    version_dates, default_dates = load_paper_dates(raw_root, valid_ids)
    cite_sources = load_hierarchy_cite_sources(proc_root, version_dates, valid_ids, kinds=kinds)
    return load_papers(
        bib_df,
        ref_df,
        valid_split,
        label_files,
        raw_text_column=raw_text_column,
        cite_sources=cite_sources,
        default_dates=default_dates,
    )
