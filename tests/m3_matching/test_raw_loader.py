"""Kiểm thử raw_loader.py và papers.py trên cấu trúc raw_dir + processed_dir."""
import json

import numpy as np

from src.m3_matching.data.labels import LabelRecord
from src.m3_matching.data.papers import load_papers, load_papers_from_dirs
from src.m3_matching.data.raw_loader import load_cite_sources_from_dirs, load_raw_tables
from src.m3_matching.modeling.batches import build_tensors
from src.m3_matching.modeling.features.schema import FEATURE_NAMES

BIB = """@inproceedings{vaswani2017attention,
  title = {Attention is all you need},
  author = {Ashish Vaswani and Noam Shazeer},
  year = {2017},
  booktitle = {NeurIPS},
}
@article{devlin2019bert,
  title = {{BERT}: Pre-training of Deep Bidirectional Transformers},
  author = {Devlin, Jacob and Chang, Ming-Wei},
  eprint = {1810.04805},
  archivePrefix = {arXiv},
}
"""


def test_load_raw_tables(tmp_path):
    folder = tmp_path / "2410-13025"
    folder.mkdir()
    (folder / "refs.bib").write_text(BIB, encoding="utf-8")
    (folder / "references.json").write_text(json.dumps({
        "1706-03762": {"ref_title": "Attention Is All You Need", "ref_authors": ["Ashish Vaswani"],
                       "ref_submission_date": "2017-06-12", "ref_s2_id": "x"}}), encoding="utf-8")
    bib, ref = load_raw_tables(tmp_path, ["2410.13025", "2410.99999"])   # bài thứ hai không có thư mục
    assert list(bib.citation_key) == ["vaswani2017attention", "devlin2019bert"]
    row = bib.set_index("citation_key").loc["vaswani2017attention"]
    assert row.authors == ["Ashish Vaswani", "Noam Shazeer"] and row.year == 2017 and row.journal == "NeurIPS"
    dev = bib.set_index("citation_key").loc["devlin2019bert"]
    assert "1810.04805" in dev.raw_text and dev.authors == ["Devlin, Jacob", "Chang, Ming-Wei"]
    assert list(ref.ref_arxiv_id) == ["1706.03762"] and list(ref.arxiv_id) == ["2410.13025"]


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_load_papers_from_dirs_matches_repo_layout(tmp_path):
    raw_dir = tmp_path / "raw" / "papers_all"
    proc_dir = tmp_path / "processed" / "papers_all"

    # 1) Bài chuẩn: 2506-00788 (có metadata, references, hierarchy, refs.bib; references_all & v1 bị bỏ qua)
    _write_json(raw_dir / "2506-00788" / "metadata.json", {
        "arxiv_id": "2506.00788",
        "submission_date": "2025-06-02",
        "revised_dates": ["2025-06-15"],
    })
    _write_json(raw_dir / "2506-00788" / "references.json", {
        "1706-03762": {
            "ref_title": "Attention Is All You Need",
            "ref_authors": ["Ashish Vaswani"],
            "ref_submission_date": "2017-06-12",
            "ref_s2_id": "s2-1",
        },
        "1810-04805": {
            "ref_title": "BERT: Pre-training of Deep Bidirectional Transformers",
            "ref_authors": ["Jacob Devlin"],
            "ref_submission_date": "2018-10-11",
            "ref_s2_id": "s2-2",
        },
    })
    # File không được phép đọc
    (raw_dir / "2506-00788" / "references_all.json").write_text("{broken json", encoding="utf-8")
    (raw_dir / "2506-00788" / "v1").mkdir(parents=True)
    (raw_dir / "2506-00788" / "v1" / "refs.bib").write_text("@article{bad_raw, title={Should Ignore}}", encoding="utf-8")

    (proc_dir / "2506-00788").mkdir(parents=True)
    (proc_dir / "2506-00788" / "refs.bib").write_text(BIB, encoding="utf-8")
    _write_json(proc_dir / "2506-00788" / "hierarchy.json", {
        "elements": {
            "2506-00788#root1": "Title",
            "2506-00788#h1": "Intro",
            "2506-00788#s1": r"Vaswani proposed attention \cite{vaswani2017attention}.",
            "2506-00788#s2": r"Devlin introduced BERT \cite{devlin2019bert}.",
            "2506-00788#s99": r"Orphan not in hierarchy \cite{vaswani2017attention}.",
        },
        "hierarchy": {
            "1": {
                "2506-00788#h1": "2506-00788#root1",
                "2506-00788#s1": "2506-00788#h1",
            },
            "2": {
                "2506-00788#h1": "2506-00788#root1",
                "2506-00788#s1": "2506-00788#h1",
                "2506-00788#s2": "2506-00788#h1",
            },
        },
    })

    # 2) Bài PDF-only / empty_record: 2402-99999 (có metadata + v1 rỗng, KHÔNG có hierarchy.json/refs.bib)
    _write_json(raw_dir / "2402-99999" / "metadata.json", {
        "arxiv_id": "2402.99999",
        "submission_date": "2024-02-28",
        "revised_dates": [],
    })
    (raw_dir / "2402-99999" / "v1").mkdir(parents=True)
    (proc_dir / "2402-99999").mkdir(parents=True)

    # 3) ID cũ: hep-th/9901001 <-> hep-th_9901001
    _write_json(raw_dir / "hep-th_9901001" / "metadata.json", {
        "arxiv_id": "hep-th/9901001",
        "submission_date": "1999-01-05",
        "revised_dates": [],
    })
    _write_json(raw_dir / "hep-th_9901001" / "references.json", {
        "hep-th_9802150": {"ref_title": "AdS CFT", "ref_authors": ["E. Witten"], "ref_submission_date": "1998-02-20"},
    })
    (proc_dir / "hep-th_9901001").mkdir(parents=True)
    (proc_dir / "hep-th_9901001" / "refs.bib").write_text(
        "@article{witten98, title={AdS CFT}, author={Witten, E.}}", encoding="utf-8"
    )

    # 4) Bài thiếu metadata.json: phải bị bỏ qua
    _write_json(raw_dir / "2506-00999" / "references.json", {
        "1706-03762": {"ref_title": "Attention Is All You Need", "ref_authors": ["Vaswani"]},
    })
    (proc_dir / "2506-00999").mkdir(parents=True)
    (proc_dir / "2506-00999" / "refs.bib").write_text(BIB, encoding="utf-8")

    split = {
        "2506.00788": {"partition": "train", "label_source": "manual", "member": "kien"},
        "2402.99999": {"partition": "train", "label_source": "auto", "member": "kiet"},
        "hep-th/9901001": {"partition": "valid", "label_source": "manual", "member": "bao"},
        "2506.00999": {"partition": "train", "label_source": "auto", "member": "kien"},
    }
    label_files = {
        "2506.00788": {
            "label_source": "manual",
            "records": [LabelRecord("vaswani2017attention", "1706.03762", "matched")],
        },
        "2402.99999": {"label_source": "auto", "records": []},
        "hep-th/9901001": {
            "label_source": "manual",
            "records": [LabelRecord("witten98", "hep-th/9802150", "matched")],
        },
        "2506.00999": {"label_source": "auto", "records": []},
    }

    papers = load_papers_from_dirs(split, label_files, raw_dir=raw_dir, processed_dir=proc_dir)
    assert [p.arxiv_id for p in papers] == ["2402.99999", "2506.00788", "hep-th/9901001"]

    by_id = {p.arxiv_id: p for p in papers}
    p1 = by_id["2506.00788"]
    assert p1.keys == ["vaswani2017attention", "devlin2019bert"]
    assert p1.candidate_ids == ["1706.03762", "1810.04805"]
    assert p1.contexts is not None and len(p1.contexts) == 2
    assert p1.contexts[0].cite_date == "2025-06-02"
    assert "Vaswani proposed attention" in p1.contexts[0].text
    assert "Orphan" not in p1.contexts[0].text
    assert p1.contexts[1].cite_date == "2025-06-15"  # từ v2 trong revised_dates

    # PDF-only không có hierarchy.json/refs.bib vẫn hợp lệ
    p2 = by_id["2402.99999"]
    assert p2.entries == [] and p2.candidates == [] and p2.contexts == []

    # ID cũ không có hierarchy.json nhưng có metadata.json -> dùng default_date cho temporal_feasible
    p3 = by_id["hep-th/9901001"]
    assert p3.candidate_ids == ["hep-th/9802150"]
    assert p3.contexts is not None and p3.contexts[0].cite_date == "1999-01-05"

    # Dựng tensor 11 cột dùng Paper.contexts
    build_tensors(papers)
    idx_ctx_title = FEATURE_NAMES.index("ctx_title_tfidf")
    idx_ctx_auth = FEATURE_NAMES.index("ctx_author_in_text")
    idx_temp = FEATURE_NAMES.index("temporal_feasible")
    assert p1.tensor.shape == (2, 2, len(FEATURE_NAMES))
    assert not np.isnan(p1.tensor[0, 0, idx_ctx_title])
    assert p1.tensor[0, 0, idx_ctx_auth] == 1.0
    assert p1.tensor[0, 0, idx_temp] == 1.0
    assert p3.tensor.shape == (1, 1, len(FEATURE_NAMES))
    assert p3.tensor[0, 0, idx_temp] == 1.0

    # Kiểm tra load_cite_sources_from_dirs tự quét thư mục và bỏ qua bài thiếu metadata.json
    sources, dates = load_cite_sources_from_dirs(raw_dir, proc_dir)
    assert set(sources) == {"2402.99999", "2506.00788", "hep-th/9901001"}
    assert dates["2506.00788"] == "2025-06-02"

    # Kiểm tra tương thích ngược: load_papers không truyền cite_sources -> contexts=None
    bib_df, ref_df = load_raw_tables(raw_dir, ["2506.00788"], processed_dir=proc_dir, require_metadata=True)
    plain = load_papers(bib_df, ref_df, {"2506.00788": split["2506.00788"]}, label_files)
    assert plain[0].contexts is None


def test_paper_dates_from_table_matches_metadata_json(tmp_path):
    import pandas as pd

    from src.m3_matching.data.raw_loader import load_paper_dates, paper_dates_from_table

    meta = {"arxiv_id": "2506.00788", "submission_date": "2025-06-02", "revised_dates": ["2025-06-15"]}
    _write_json(tmp_path / "2506-00788" / "metadata.json", meta)
    table = pd.DataFrame([meta, {"arxiv_id": "2401.00001", "submission_date": None, "revised_dates": None}])

    assert paper_dates_from_table(table, ["2506.00788"]) == load_paper_dates(tmp_path, ["2506.00788"])
    _, default = paper_dates_from_table(table)
    assert default["2401.00001"] is None


def _one_paper_dir(root):
    """Một bài theo cấu trúc cũ: cả 4 file trong cùng thư mục ``<id>/``."""
    folder = root / "2506-00788"
    _write_json(folder / "metadata.json", {"arxiv_id": "2506.00788", "submission_date": "2025-06-02",
                                           "revised_dates": []})
    _write_json(folder / "hierarchy.json", {
        "elements": {"2506-00788#h1": "Intro",
                     "2506-00788#s1": r"Vaswani proposed attention \cite{vaswani2017attention}."},
        "hierarchy": {"1": {"2506-00788#s1": "2506-00788#h1"}},
    })


def test_run_m3_load_contexts_raw_layout_with_processed_dir_holding_parquet(tmp_path):
    from src.m3_matching.pipeline.run_m3 import load_contexts

    papers_dir = tmp_path / "processed" / "m3_matching"
    _one_paper_dir(papers_dir)
    # --processed-dir mặc định (data/processed) không có thư mục bài -> đọc hierarchy.json trong --raw-dir.
    sources, dates = load_contexts(["2506.00788"], "raw", tmp_path / "processed", papers_dir)

    assert dates == {"2506.00788": "2025-06-02"}
    assert any("vaswani2017attention" in s.content for s in sources["2506.00788"])


def test_run_m3_load_contexts_parquet(tmp_path):
    import pandas as pd

    from src.m3_matching.pipeline.run_m3 import load_contexts

    aid = "2506.00788"
    pd.DataFrame([{"arxiv_id": aid, "title": "T", "authors": [], "submission_date": "2025-06-02",
                   "revised_dates": [], "venue": None}]).to_parquet(tmp_path / "papers.parquet")
    pd.DataFrame([
        {"element_id": "2506-00788#h1", "arxiv_id": aid, "kind": "heading", "content": "Intro"},
        {"element_id": "2506-00788#s1", "arxiv_id": aid, "kind": "sentence",
         "content": r"Vaswani proposed attention \cite{vaswani2017attention}."},
    ]).to_parquet(tmp_path / "elements.parquet")
    pd.DataFrame([{"arxiv_id": aid, "version": 1, "element_id": "2506-00788#s1",
                   "parent_id": "2506-00788#h1"}]).to_parquet(tmp_path / "hierarchy.parquet")

    sources, dates = load_contexts([aid], "parquet", tmp_path, None)

    assert dates == {aid: "2025-06-02"}
    assert any("vaswani2017attention" in s.content for s in sources[aid])


def test_run_m3_load_contexts_parquet_without_m2_tables_gives_none(tmp_path):
    from src.m3_matching.pipeline.run_m3 import load_contexts

    assert load_contexts(["2506.00788"], "parquet", tmp_path, None) == (None, None)
