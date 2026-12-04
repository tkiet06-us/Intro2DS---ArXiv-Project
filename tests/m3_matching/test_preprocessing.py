"""Kiểm tra bước tiền xử lý tách riêng: làm sạch trước, dựng tensor sau cho cùng kết quả."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import synth as S  # noqa: E402

from src.m3_matching import features as F  # noqa: E402
from src.m3_matching import preprocessing as P  # noqa: E402
from src.m3_matching.pipeline import train as T  # noqa: E402


def _papers():
    bib, refs, split, files = S.make_dataset(members=2)
    lf = {k: {"label_source": v["label_source"], "records": v["records"]} for k, v in files.items()}
    return T.load_papers(bib, refs, split, lf)


def test_prepared_papers_give_the_same_tensor_as_raw_input():
    papers = _papers()
    P.prepare_papers(papers)
    assert all(len(p.prepared.entries) == len(p.entries) for p in papers)
    assert all(len(p.prepared.candidates) == len(p.candidates) for p in papers)
    T.build_tensors(papers)
    for p in papers:
        raw = F.build_feature_matrix(p.entries, p.candidates, p.raw_texts, contexts=p.contexts)
        np.testing.assert_array_equal(p.tensor, raw)


def test_prepare_papers_in_parallel_matches_serial():
    serial, parallel = _papers(), _papers()
    P.prepare_papers(serial)
    P.prepare_papers(parallel, workers=2)
    assert [p.prepared for p in serial] == [p.prepared for p in parallel]


def test_preprocess_stats_has_one_row_per_partition_and_side():
    papers = _papers()
    stats = P.preprocess_stats(papers)
    assert list(zip(stats["partition"], stats["side"])) == [
        (part, side) for part in ("train", "valid", "test") for side in ("entry", "candidate")]
    shares = stats.filter(like="has_")
    assert ((shares >= 0) & (shares <= 1) | shares.isna()).all().all()
    assert stats.loc[stats["side"] == "candidate", "has_context"].isna().all()
    n_entries = stats.loc[stats["side"] == "entry", "n"].sum()
    assert n_entries == sum(len(p.entries) for p in papers)
