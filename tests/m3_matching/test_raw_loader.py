"""Kiểm thử raw_loader.py và papers.py trên cấu trúc raw_dir + processed_dir."""
import json


from src.m3_matching.data.raw_loader import load_raw_tables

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
    # --processed-dir không có thư mục bài -> đọc hierarchy.json trong --raw-dir.
    sources, dates = load_contexts(["2506.00788"], "raw", tmp_path / "processed", papers_dir)

    assert dates == {"2506.00788": "2025-06-02"}
    assert any("vaswani2017attention" in s.content for s in sources["2506.00788"])


def test_run_m3_reads_m1_and_m2_files_from_separate_paper_dirs(tmp_path):
    from src.m3_matching.pipeline.run_m3 import load_contexts, load_tables

    raw, proc = tmp_path / "raw" / "papers_all", tmp_path / "processed" / "papers_all"
    _write_json(raw / "2506-00788" / "metadata.json", {"arxiv_id": "2506.00788", "submission_date": "2025-06-02",
                                                       "revised_dates": []})
    _write_json(raw / "2506-00788" / "references.json", {"1706-03762": {"ref_title": "Attention Is All You Need"}})
    _write_json(proc / "2506-00788" / "hierarchy.json", {
        "elements": {"2506-00788#s1": r"Attention \cite{vaswani2017attention}."},
        "hierarchy": {"1": {"2506-00788#s1": "2506-00788"}},
    })
    (proc / "2506-00788" / "refs.bib").write_text(BIB, encoding="utf-8")

    bib, ref, source = load_tables(["2506.00788"], proc, raw)
    sources, dates = load_contexts(["2506.00788"], source, proc, raw)

    assert source == "raw" and len(bib) == 2 and list(ref.ref_arxiv_id) == ["1706.03762"]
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


def test_read_bib_keeps_every_key_including_empty_entries(tmp_path):
    from src.m3_matching.data.raw_loader import _read_bib

    bib = tmp_path / "refs.bib"
    bib.write_text(
        "@string{jm = {J. Mach}}\n"
        "@misc{supp,\n\n}\n"
        "@misc{supp2}\n"
        "@misc{Osborne T J,\n  title = {Phys. Rev. A},\n  author = {Osborne T J and Nielsen M A},\n  year = {2002}\n}\n"
        "@article{a, title={X}, journal=jm, year={2020}}\n"
        "@misc{k1,\n  title = {First},\n  journal = {Nature\\},\n  year = {2004}\n}\n"
        "@article{a, title={Trùng}}\n",
        encoding="utf-8",
    )
    rows = {r["citation_key"]: r for r in _read_bib(bib, "2506.00788")}

    assert list(rows) == ["supp", "supp2", "Osborne T J", "a", "k1"]
    assert rows["supp"]["title"] is None and rows["supp"]["entry_type"] == "misc"
    assert rows["Osborne T J"]["title"] == "Phys. Rev. A" and rows["Osborne T J"]["year"] == 2002
    assert rows["a"]["title"] == "X" and rows["a"]["journal"] == "J. Mach"   # key trùng: giữ entry đầu
    assert rows["k1"]["title"] == "First" and rows["k1"]["year"] == 2004       # không lấn sang entry sau
