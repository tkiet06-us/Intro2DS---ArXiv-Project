"""Kiểm thử src/m3_matching/data/raw_loader.py trên một thư mục bài giả."""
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
