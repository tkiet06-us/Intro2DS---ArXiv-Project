"""Khử trùng lặp 2 cấp: BibTeX (Field Union) và full-text giữa các version."""

from src.m2_parsing.dedup.bibtex import (
    dedup_bibtex,
    dedup_bibtex_versions,
    rewrite_citations,
)
from src.m2_parsing.dedup.fulltext import dedup_fulltext

__all__ = ["dedup_bibtex", "dedup_bibtex_versions", "dedup_fulltext", "rewrite_citations"]
