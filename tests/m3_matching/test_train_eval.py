"""Kiểm thử train.py và evaluate.py. Chạy từ thư mục gốc repo: python -m pytest -q tests/test_m3_train_eval.py"""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import synth as S  # noqa: E402

from src.m3_matching import evaluation as E  # noqa: E402
from src.m3_matching import features as F  # noqa: E402
from src.m3_matching import preprocessing as P  # noqa: E402
from src.m3_matching.pipeline import train as T  # noqa: E402

MEMBERS = 2


def _papers(**kw):
    bib, refs, split, files = S.make_dataset(members=MEMBERS, **kw)
    lf = {k: {"label_source": v["label_source"], "records": v["records"]} for k, v in files.items()}
    return T.load_papers(bib, refs, split, lf), (bib, refs, split, files)


@pytest.fixture(scope="module")
def papers():
    ps, _ = _papers()
    T.build_tensors(ps)
    return ps


# =============================================================== evaluate: MRR
def test_mrr_matches_design_example():
    pred = [["x", "A", None, None, None], ["B", None, None, None, None], list("pqrst"), [None] * 5]
    truth = ["A", "B", "Z", None]
    # |Q| = 3 entry có đáp án (entry None bị loại): (1/2 + 1 + 0) / 3.
    assert E.mrr_at_k(pred, truth) == pytest.approx(0.5)
    assert E.mrr(pred, truth) == pytest.approx(0.5)                 # tên cũ còn dùng được


def test_none_truth_never_matches_none_cell_and_is_excluded_from_q():
    assert E.reciprocal_ranks([[None, None]], [None]).tolist() == [0.0]
    assert E.mrr_at_k([["a"], [None]], ["a", None]) == 1.0           # no-match KHÔNG thuộc |Q|
    assert math.isnan(E.mrr_at_k([[None]], [None]))                  # |Q| rỗng -> N/A


def test_answer_beyond_k_scores_zero_and_group_na():
    assert E.reciprocal_ranks([["a", "b", "c", "d", "e", "g"]], ["g"], k=5).tolist() == [0.0]
    rep = E.mrr_report([["a"]], ["a"], sources=["manual"])
    assert rep["manual"]["mrr"] == 1.0 and math.isnan(rep["auto"]["mrr"]) and rep["auto"]["n"] == 0


def test_report_counts_only_matched_in_q():
    rep = E.mrr_report([["a"], ["z"], [None]], ["a", "b", None], sources=["manual"] * 3)
    o = rep["overall"]
    assert o["n"] == 2 and o["n_no_answer"] == 1
    assert o["mrr"] == 0.5 and o["hit@5"] == 0.5 and o["hit@1"] == 0.5


def test_compare_with_baseline_verdicts():
    rep = lambda m: {"manual": {"mrr": m, "n": 10}}  # noqa: E731
    out = E.compare_with_baseline({"baseline": rep(0.5), "a": rep(0.6), "b": rep(0.5),
                                   "c": rep(0.4), "d": rep(float("nan"))})
    assert out["a"]["beats_baseline"] is True
    assert out["b"]["beats_baseline"] is False       # bằng baseline = không thắng
    assert out["c"]["beats_baseline"] is False
    assert out["d"]["beats_baseline"] is None
    with pytest.raises(E.BaselineNotBeatenError):
        E.compare_with_baseline({"baseline": rep(0.5), "c": rep(0.4)}, raise_if_not=True)


# =============================================================== evaluate: predictions
POOLS = {"2310.12345": ["1706.03762", "1810.04805", "1409.0473", "1512.03385", "1412.6980", "2005.14165"],
         "hep-th/9901001": ["1706.03762"], "2401.00001": []}


def _row(aid, part, key, gt, *c):
    return E.make_prediction(aid, part, key, gt, c)


def test_predictions_roundtrip_schema(tmp_path):
    rows = [_row("2310.12345", "test", "a", "1706.03762", "1706.03762", "1810.04805", "1409.0473", "1512.03385", "1412.6980"),
            _row("2310.12345", "test", "b", None, "1810.04805", "1706.03762", "1409.0473", "1512.03385", "1412.6980"),
            _row("hep-th/9901001", "valid", "c", None, "1706.03762"),
            _row("2401.00001", "train", "d", None)]
    path = tmp_path / "p.parquet"
    E.write_predictions(path, rows, POOLS, {"2310.12345": "test", "hep-th/9901001": "valid", "2401.00001": "train"})
    schema = pq.read_table(path).schema
    assert schema.names == ["arxiv_id", "partition", "citation_key", "groundtruth_arxiv_id"] + [f"cand_{i}" for i in range(1, 6)]
    assert schema.equals(E.PREDICTIONS_SCHEMA)                                     # đúng src.schemas
    assert [f.nullable for f in schema] == [False, True, False] + [True] * 6
    assert pa.types.is_dictionary(schema.field("partition").type)
    assert schema.field("partition").type.index_type == pa.int8()
    assert pq.read_table(path).to_pydict()["cand_1"][3] is None                   # pool rỗng -> null
    assert E.prediction_candidates(rows[2]) == ["1706.03762", None, None, None, None]


def test_predictions_json_roundtrip(tmp_path):
    import json
    rows = [_row("2310.12345", "test", "a", "1706.03762", *POOLS["2310.12345"][:5]),
            _row("hep-th/9901001", "valid", "c", None, "1706.03762"),
            _row("2401.00001", "train", "d", None)]
    table = E.write_predictions(tmp_path / "p.parquet", rows, POOLS)
    path = E.write_predictions_json(tmp_path / "out" / "p.json", table)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [list(r) for r in data] == [E.PREDICTIONS_SCHEMA.names] * 3           # đủ 9 cột, đúng thứ tự
    assert data[1]["partition"] == "valid" and data[1]["cand_2"] is None and data[2]["groundtruth_arxiv_id"] is None
    assert E.read_predictions_json(path) == rows                                    # đọc lại khớp từng dòng
    assert E.read_predictions_json(E.write_predictions_json(tmp_path / "q.json", rows, indent=1)) == rows


def test_predictions_schema_is_the_shared_one():
    from src.schemas import PARQUET_SCHEMAS, Prediction
    assert E.PREDICTIONS_SCHEMA is PARQUET_SCHEMAS["predictions"] and E.Prediction is Prediction


@pytest.mark.parametrize("cands, fragment", [
    (("1706.03762", "1706.03762", "1810.04805"), "trùng"),
    (("1706.03762", None, "1810.04805"), "nằm giữa"),
    (("1706.03762v2",), "không hợp lệ"),
    (tuple(POOLS["2310.12345"]), "> 5"),
])
def test_prediction_row_rules_come_from_schema_model(cands, fragment):
    with pytest.raises(ValueError, match=fragment):
        _row("2310.12345", "test", "a", None, *cands)


@pytest.mark.parametrize("args, fragment", [
    (("2310.12345", "test", "a", None, "1706.03762", "1810.04805"), "cần 5"),               # thiếu ứng viên dù pool đủ
    (("2310.12345", "test", "a", None, "9999.99999", "1810.04805", "1409.0473", "1512.03385", "1412.6980"), "ngoài pool"),
    (("2310.12345", "test", "a", "9999.99999", "1706.03762", "1810.04805", "1409.0473", "1512.03385", "1412.6980"), "groundtruth"),
    (("2401.00001", "test", "a", None, "1706.03762"), "ngoài pool"),                       # pool rỗng phải toàn null
    (("hep-th/9901001", "test", "a", None, "1706.03762"), "split.json"),                   # partition lệch split
])
def test_prediction_constraints_detected(args, fragment, tmp_path):
    bad = _row(*args)
    split = {"2310.12345": "test", "hep-th/9901001": "valid", "2401.00001": "train"}
    errors = E.validate_predictions(E.predictions_table([bad]), POOLS, split)
    assert any(fragment in e for e in errors), errors
    with pytest.raises(ValueError):
        E.write_predictions(tmp_path / "x.parquet", [bad], POOLS, split)
    assert not (tmp_path / "x.parquet").exists()


def test_validate_reuses_schema_row_rules_on_external_tables():
    good = E.predictions_table([_row("2310.12345", "test", "a", None, *POOLS["2310.12345"][:5])])
    gap = good.set_column(5, "cand_2", pa.array([None], pa.string()))               # lỗ hổng giữa cand_1 và cand_3
    assert any("nằm giữa" in e for e in E.validate_predictions(gap, POOLS))


def test_duplicate_key_and_null_in_required_column_detected():
    r = _row("2310.12345", "test", "a", None, *POOLS["2310.12345"][:5])
    assert any("trùng khóa" in e for e in E.validate_predictions(E.predictions_table([r, r]), POOLS))
    t = pa.table({n: pa.array([None], pa.string()) for n in E.PREDICTIONS_SCHEMA.names[:3]}
                 | {n: pa.array([None], pa.string()) for n in E.PREDICTIONS_SCHEMA.names[3:]})
    assert E.validate_predictions(t, POOLS)        # sai kiểu partition + null ở cột bắt buộc


def test_arxiv_id_format():
    assert all(E.is_valid_arxiv_id(x) for x in ["2310.12345", "1706.03762", "hep-th/9901001", "math.GT/0309136"])
    assert not any(E.is_valid_arxiv_id(x) for x in ["arXiv:1706.03762", "1706.03762v2", "", None, "1706.037"])


# =============================================================== train: check_labels
def test_clean_dataset_passes(papers):
    assert T.check_labels(papers, members=MEMBERS) == []


def _mutate(fn):
    ps, _ = _papers()
    fn(ps)
    return T.check_labels(ps, members=MEMBERS)


def _first(ps, source, part="train"):
    return next(p for p in ps if p.source == source and p.partition == part)


@pytest.mark.parametrize("fn, fragment", [
    (lambda ps: _first(ps, "manual").label_records.append(T.LabelRecord("nope", None, "no_match_confirmed")), "không có trong bảng bibtex"),
    (lambda ps: _first(ps, "manual").label_records.append(_first(ps, "manual").label_records[0]), "trùng"),
    (lambda ps: _first(ps, "manual").label_records.__setitem__(0, T.LabelRecord(_first(ps, "manual").label_records[0].citation_key, "1111.11111", "matched")), "không nằm trong pool"),
    (lambda ps: _first(ps, "manual").label_records.__setitem__(0, T.LabelRecord(_first(ps, "manual").label_records[0].citation_key, "arXiv:1706.03762", "matched")), "sai dạng"),
    (lambda ps: _first(ps, "auto").label_records.pop(), "thiếu nhãn"),
    (lambda ps: setattr(_first(ps, "manual"), "label_records", _first(ps, "manual").label_records[:5]), "cần >="),
    (lambda ps: _first(ps, "manual").label_records.__setitem__(0, T.LabelRecord(_first(ps, "manual").label_records[0].citation_key, None, "unresolved")), "không có unresolved"),
    (lambda ps: _first(ps, "auto").label_records.__setitem__(0, T.LabelRecord(_first(ps, "auto").label_records[0].citation_key, None, "no_match_confirmed")), "chỉ dành cho bài manual"),
    (lambda ps: _first(ps, "auto").label_records.__setitem__(0, T.LabelRecord(_first(ps, "auto").label_records[0].citation_key, None, "matched")), "không khớp status"),
    (lambda ps: setattr(_first(ps, "manual", "valid"), "partition", "train"), "valid có"),
    (lambda ps: setattr(_first(ps, "manual"), "file_source", "auto"), "khác split.json"),
])
def test_check_labels_detects(fn, fragment):
    errors = _mutate(fn)
    assert any(fragment in e for e in errors), errors


def test_auto_matched_requires_rule():
    def fn(ps):
        p = _first(ps, "auto")
        i = next(i for i, r in enumerate(p.label_records) if r.status == "matched")
        r = p.label_records[i]
        p.label_records[i] = T.LabelRecord(r.citation_key, r.groundtruth, "matched", None)
    assert any("phải có rule" in e for e in _mutate(fn))


# =============================================================== train: ngưỡng toàn nhóm (quota)
def _counts(ps):
    manual = [p for p in ps if p.source == "manual"]
    auto = [p for p in ps if p.source == "auto"]
    return manual, auto, sum(len(p.label_records) for p in manual)


def test_quota_passes_on_clean_dataset(papers):
    _, auto, _ = _counts(papers)
    assert T.check_quota(papers, members=MEMBERS) == []
    # Mốc 10%: corpus đủ nhỏ để số bài auto hiện có vừa đủ 10% phần ngoài manual.
    manual, _, _ = _counts(papers)
    assert T.check_quota(papers, members=MEMBERS, n_publications=len(manual) + 10 * len(auto)) == []


def test_quota_detects_too_few_manual_publications(papers):
    manual, _, _ = _counts(papers)
    errors = T.check_quota(papers, members=len(manual) // T.MANUAL_PUBS_PER_MEMBER + 1)
    assert any("bài manual, cần >=" in e for e in errors), errors


def test_quota_detects_too_few_manual_entries():
    ps, _ = _papers()
    manual, _, n_entries = _counts(ps)
    for p in manual:
        p.label_records = p.label_records[:1]
    errors = T.check_quota(ps, members=MEMBERS)
    assert any("cặp matched manual" in e for e in errors), errors


def test_quota_detects_auto_below_ten_percent(papers):
    manual, auto, _ = _counts(papers)
    # 10% của phần ngoài manual lớn hơn số bài auto hiện có đúng 1 bài.
    n_pubs = len(manual) + 10 * (len(auto) + 1)
    errors = T.check_quota(papers, members=MEMBERS, n_publications=n_pubs)
    assert any(f"cần >= {len(auto) + 1}" in e for e in errors), errors


def test_quota_ten_percent_rounds_up(papers):
    manual, auto, _ = _counts(papers)
    # 10% của (10*|auto| + 1) = |auto| + 0,1 -> làm tròn lên thành |auto| + 1.
    errors = T.check_quota(papers, members=MEMBERS, n_publications=len(manual) + 10 * len(auto) + 1)
    assert any(f"cần >= {len(auto) + 1}" in e for e in errors), errors


def test_quota_detects_auto_below_two_per_member(papers):
    _, auto, _ = _counts(papers)
    members = len(auto) // T.AUTO_PUBS_PER_MEMBER + 1
    errors = T.check_quota(papers, members=members)
    assert any("bài auto, cần >=" in e for e in errors), errors


def test_check_labels_includes_quota_and_can_skip_it():
    ps, _ = _papers()
    n_pubs = 10**6  # 10% của corpus rất lớn: chắc chắn thiếu bài auto
    with_quota = T.check_labels(ps, members=MEMBERS, n_publications=n_pubs)
    without = T.check_labels(ps, members=MEMBERS, n_publications=n_pubs, enforce_quota=False)
    assert any(e.startswith("quota:") for e in with_quota)
    assert not any(e.startswith("quota:") for e in without)


def test_load_labels_from_files_roundtrip(tmp_path):
    bib, refs, split, files = S.make_dataset(members=MEMBERS)
    S.write_label_dir(tmp_path, split, files)
    sp, lf = T.load_labels(tmp_path)
    assert sp == split and set(lf) == set(files)
    ps = T.load_papers(bib, refs, sp, lf)
    assert T.check_labels(ps, members=MEMBERS) == []
    with pytest.raises(FileNotFoundError):
        T.load_labels(tmp_path / "missing")


def test_load_papers_dedups_and_sorts_pool():
    bib, refs, split, files = S.make_dataset(members=MEMBERS)
    refs = pd_concat_dup(refs)
    lf = {k: {"label_source": v["label_source"], "records": v["records"]} for k, v in files.items()}
    ps = T.load_papers(pd_concat_dup(bib), refs, split, lf)
    for p in ps:
        assert p.candidate_ids == sorted(set(p.candidate_ids))
        assert len(p.keys) == len(set(p.keys))


def pd_concat_dup(df):
    import pandas as pd
    return pd.concat([df, df.head(5)], ignore_index=True)


# =============================================================== train: chính sách nhãn (bảng 9.1)
def _pairs(batch):
    return {(q[0], q[1]): (batch.y[o:o + g], None if batch.sample_weight is None else batch.sample_weight[o:o + g])
            for q, o, g in zip(batch.query_ids, batch.offsets, batch.groups)}


def test_policy_A_is_manual_matched_only(papers):
    b = T.build_train_batch(papers, T.TrainPolicy("A"), filled=False)
    train_manual = {p.arxiv_id for p in papers if p.partition == "train" and p.source == "manual"}
    assert {q[0] for q in b.query_ids} <= train_manual
    assert (b.sample_weight == 1.0).all()
    assert all(y.sum() == 1 for y, _ in _pairs(b).values())      # chỉ hàng có đáp án


def _src_counts(batch, papers):
    src = {p.arxiv_id: p.source for p in papers}
    n_auto = sum(src[q[0]] == "auto" for q in batch.query_ids)
    return batch.n_queries - n_auto, n_auto


def test_policy_B_adds_auto_matched_with_weight_and_masks_rule_feature(papers):
    b = T.build_train_batch(papers, T.TrainPolicy("B", True, 0.3, True), filled=False)
    n_manual, n_auto = _src_counts(b, papers)
    w_expected = 0.3 * n_manual / n_auto
    auto_by_key = {(p.arxiv_id, r.citation_key): r for p in papers if p.partition == "train" and p.source == "auto"
                   for r in p.label_records}
    col = F.FEATURE_NAMES.index("arxiv_id_in_fields")
    title_cols = [F.FEATURE_NAMES.index(c) for c in T.TITLE_FEATURES]
    seen_auto, seen_url = 0, 0
    for (aid, key), (y, w), o, g in zip(b.query_ids, [_pairs(b)[q] for q in b.query_ids], b.offsets, b.groups):
        rec = auto_by_key.get((aid, key))
        if rec is None:
            assert (w == 1.0).all()                              # manual: 1.0 mỗi entry
            continue
        seen_auto += 1
        assert rec.status == "matched" and y.sum() == 1          # unresolved KHÔNG vào (không phải mẫu âm)
        assert np.allclose(w, w_expected)
        if rec.rule == "arxiv_in_url":
            seen_url += 1
            assert np.isnan(b.X[o:o + g, col]).all()             # che feature trùng luật URL
        else:
            assert not np.isnan(b.X[o:o + g][:, title_cols]).all()   # B KHÔNG che feature tiêu đề
    assert seen_auto > 0 and seen_url > 0


def test_auto_share_sets_total_auto_weight_relative_to_manual(papers):
    for share in (0.25, 0.5, 1.0):
        b = T.build_train_batch(papers, T.TrainPolicy("B", True, share, True), filled=False)
        n_manual, n_auto = _src_counts(b, papers)
        w = np.array([ww[0] for _, ww in (_pairs(b)[q] for q in b.query_ids)])
        src = np.array([p_src for p_src in ({p.arxiv_id: p.source for p in papers}[q[0]] for q in b.query_ids)])
        assert w[src == "manual"].sum() == pytest.approx(n_manual)
        assert w[src == "auto"].sum() == pytest.approx(share * n_manual)   # tổng auto = ρ × tổng manual
    assert T.auto_row_weight(0, 10, 0.5) == 1.0                  # chỉ có auto: trọng số 1.0
    assert T.auto_row_weight(5, 0, 0.5) == 0.0


def test_policy_grid_is_A_B_C_D_simplest_first():
    assert [p.label for p in T.policy_grid()] == ["A", "B(ρ=0.5)", "C", "D"]
    assert [p.label for p in T.policy_grid((0.25, 0.5, 1.0))] == ["A", "B(ρ=0.25)", "B(ρ=0.5)", "C", "D"]


def test_policy_C_weights_auto_total_equal_to_manual_matched_only(papers):
    c = T.policy_grid()[-2]
    assert c.label == "C" and c.auto_share == 1.0 and c.mask_rule_features and c.include_auto_matched
    assert not c.mask_title_rules
    b = T.build_train_batch(papers, c, filled=False)
    n_manual, n_auto = _src_counts(b, papers)
    sources = {p.arxiv_id: p.source for p in papers}
    assert {sources[q[0]] for q in b.query_ids} == {"manual", "auto"}
    total_auto = sum(w[0] for q, (_, w) in _pairs(b).items() if sources[q[0]] == "auto")
    assert total_auto == pytest.approx(n_manual)
    b03 = T.build_train_batch(papers, T.TrainPolicy("B", True, 0.3, True), filled=False)
    assert b.n_queries == b03.n_queries and np.array_equal(b.X, b03.X, equal_nan=True)  # khác B chỉ ở trọng số


def test_policy_D_masks_all_title_features_for_title_rule_rows(papers):
    from src.m3_matching.modeling.policies import is_title_rule
    d = T.policy_grid()[-1]
    assert d.label == "D" and d.mask_title_rules and d.auto_share == 1.0
    b = T.build_train_batch(papers, d, filled=False)
    c = T.build_train_batch(papers, T.policy_grid()[-2], filled=False)
    assert b.n_queries == c.n_queries and np.array_equal(b.sample_weight, c.sample_weight)
    rule_of = {(p.arxiv_id, r.citation_key): r.rule for p in papers if p.source == "auto" for r in p.label_records}
    masked = [F.FEATURE_NAMES.index(n) for n in F.columns_to_mask(list(T.TITLE_FEATURES))]
    assert {F.FEATURE_NAMES[j] for j in masked} == set(T.TITLE_FEATURES)
    kept = [j for j in range(len(F.FEATURE_NAMES)) if j not in masked]
    n_title = 0
    for q, o, g in zip(b.query_ids, b.offsets, b.groups):
        rule = rule_of.get(tuple(q))
        rows = slice(o, o + g)
        if is_title_rule(rule):
            n_title += 1
            assert np.isnan(b.X[rows][:, masked]).all()
            assert np.array_equal(b.X[rows][:, kept], c.X[rows][:, kept], equal_nan=True)  # cột khác giữ nguyên
        else:
            assert np.array_equal(b.X[rows], c.X[rows], equal_nan=True)  # manual / luật URL: như C
    assert n_title > 0


def test_policy_mask_columns_by_rule():
    a, c, d = T.TrainPolicy("A"), T.policy_grid()[-2], T.policy_grid()[-1]
    assert a.mask_columns("arxiv_in_url") == []
    assert c.mask_columns("arxiv_in_url") == ["arxiv_id_in_fields"]
    assert c.mask_columns("title_lev>=0.90|m0.05|any|mutual") == []
    assert d.mask_columns("title_lev_compact>=1.00|any") == list(T.TITLE_FEATURES)
    assert d.mask_columns(None) == []


def test_policy_rule_names_match_auto_label():
    from src.m3_matching.labeling import auto_label as AL
    from src.m3_matching.modeling import policies as P
    assert P.ARXIV_RULE == AL.ARXIV_RULE
    assert all(P.is_title_rule(r) for r in AL.RULES_NAME if r != AL.ARXIV_RULE)


def test_no_policy_trains_on_unmatched_entries(papers):
    unmatched = {(p.arxiv_id, r.citation_key) for p in papers if p.partition == "train"
                 for r in p.label_records if r.status != "matched"}
    assert unmatched                                               # có cả no-match (manual) và unresolved (auto)
    for pol in T.policy_grid():
        b = T.build_train_batch(papers, pol, False)
        assert not unmatched & set(map(tuple, b.query_ids))
        assert all(y.sum() == 1 for y, _ in _pairs(b).values())    # không có hàng toàn âm


def test_train_batch_never_contains_valid_or_test(papers):
    held = {p.arxiv_id for p in papers if p.partition != "train"}
    for pol in T.policy_grid():
        assert not held & {q[0] for q in T.build_train_batch(papers, pol, True).query_ids}


def test_relative_features_use_all_entries_not_only_labeled(papers):
    p = next(p for p in papers if p.source == "manual")
    assert p.tensor.shape[0] == len(p.entries) > len(p.label_records) or p.tensor.shape[0] >= len(p.label_records)
    assert p.tensor.shape[:2] == (len(p.entries), len(p.candidates))


def test_eval_set_contains_only_matched_entries(papers):
    test = [p for p in papers if p.partition == "test"]
    es = T.build_eval_set(test, filled=False)
    n_matched = sum(r.status == "matched" for p in test for r in p.label_records)
    assert any(r.status != "matched" for p in test for r in p.label_records)  # có no-match để loại
    assert len(es.truth) == es.batch.n_queries == n_matched
    assert all(t is not None for t in es.truth)


def test_manual_threshold_counts_matched_pairs_only():
    def fn(ps):
        p = _first(ps, "manual")
        p.label_records = ([r for r in p.label_records if r.status == "matched"][:19]
                           + [T.LabelRecord(f"nm{i}", None, "no_match_confirmed") for i in range(10)])
    assert any("cặp matched" in e and "cần >= 20" in e for e in _mutate(fn))


@pytest.mark.parametrize("fn, fragment", [
    # m1 góp 2 bài manual vào valid, m0 không góp bài nào
    (lambda ps: setattr(next(p for p in ps if p.partition == "valid" and p.source == "manual"
                             and p.member == "m0"), "member", "m1"), "cần đúng 1"),
    (lambda ps: setattr(next(p for p in ps if p.partition == "test"), "member", None), "thiếu trường member"),
    (lambda ps: [setattr(p, "member", "m0") for p in ps if p.partition in ("valid", "test")], "thành viên"),
])
def test_check_labels_requires_one_pair_per_member(fn, fragment):
    errors = _mutate(fn)
    assert any(fragment in e for e in errors), errors


# =============================================================== train: chọn chính sách
def _ev(rr, groups):
    from src.m3_matching.modeling.selection import Evidence
    return Evidence(np.asarray(rr, float), np.asarray(groups, dtype=object), np.asarray(["valid"] * len(rr), dtype=object))


def test_one_se_choice_prefers_simplest_within_one_se():
    groups = [f"p{i // 4}" for i in range(40)]                 # 10 bài x 4 entry
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 0.8, 40)
    bump = np.repeat([0.1, -0.08] * 5, 4)                       # hơn/kém xen kẽ theo bài: trung bình +0.01
    chosen, rows = T.one_se_choice([("A", _ev(base, groups)), ("C", _ev(base + bump, groups))])
    assert chosen == "A" and rows[1]["is_best"] and rows[0]["within_1se"]


def test_one_se_choice_takes_clear_winner_and_checks_alignment():
    groups = [f"p{i // 4}" for i in range(40)]
    weak, strong = np.full(40, 0.2), np.full(40, 0.9)
    chosen, _ = T.one_se_choice([("A", _ev(weak, groups)), ("C", _ev(strong, groups))])
    assert chosen == "C"
    assert T.one_se_choice([]) == (None, [])
    with pytest.raises(ValueError):
        T.one_se_choice([("A", _ev(weak, groups)), ("C", _ev(strong, groups[::-1]))])


def test_manual_folds_are_disjoint_deterministic_and_manual_train_only(papers):
    train = [p for p in papers if p.partition == "train"]
    folds = T.manual_folds(train, 3, seed=1)
    ids = [p.arxiv_id for f in folds for p in f]
    assert len(ids) == len(set(ids)) == sum(p.source == "manual" for p in train)
    assert all(p.source == "manual" and p.partition == "train" for f in folds for p in f)
    assert [[p.arxiv_id for p in f] for f in folds] == [[p.arxiv_id for p in f] for f in T.manual_folds(train, 3, 1)]
    assert T.manual_folds(train, 1) == [] and T.manual_folds(train[:0], 5) == []


def test_cv_never_trains_on_held_out_fold(papers, monkeypatch):
    from src.m3_matching.modeling import selection as SEL
    calls = []
    real = SEL.fit_policy

    def spy(spec, ps, pol):
        calls.append(frozenset(p.arxiv_id for p in ps))
        return real(spec, ps, pol)

    monkeypatch.setattr(SEL, "fit_policy", spy)
    specs = T.make_specs(0, 20, ["logreg"])
    res = T.run_selection(specs, papers, [T.TrainPolicy("A")], cv_folds=3, n_boot=50)
    folds = T.manual_folds([p for p in papers if p.partition == "train"], 3, 0)
    assert res.n_folds == len(folds) == 3 and len(calls) == 1 + len(folds)  # 1 lần fit cả Train + mỗi fold
    held_out = {p.arxiv_id for p in papers if p.partition != "train"}
    for fold, ids in zip(folds, calls[1:]):
        assert not {p.arxiv_id for p in fold} & ids and not held_out & ids
    ev = res.evidence[("logreg", "A")]
    assert set(ev.parts) == {"cv", "valid"}
    assert np.array_equal(ev.groups, res.baseline_evidence.groups)       # cùng tập entry với baseline


# =============================================================== evaluate: tầng id/no_id, bootstrap
def test_report_strata_split_id_and_no_id():
    rep = E.mrr_report([["a"], ["z", "b"], ["c"]], ["a", "b", "c"], sources=["manual", "manual", "auto"],
                       strata=["id", "no_id", "no_id"])
    assert rep["id"]["mrr"] == 1.0 and rep["no_id"]["n"] == 2 and rep["no_id"]["mrr"] == pytest.approx(0.75)
    assert rep["manual_no_id"]["mrr"] == 0.5 and rep["manual_id"]["n"] == 1 and rep["auto_id"]["n"] == 0


def test_eval_set_strata_follow_arxiv_id_in_entry(papers):
    test = [p for p in papers if p.partition in ("valid", "test")]
    es = T.build_eval_set(test, filled=False)
    assert len(es.strata) == len(es.truth) and set(es.strata) <= set(T.STRATA)
    by_key = {(p.arxiv_id, e.citation_key): e for p in test for e in p.entries}
    keys = [(q[0], q[1]) for q in es.batch.query_ids]
    for k, st in zip(keys, es.strata):
        assert (st == "id") == bool(P.extract_arxiv_ids(by_key[k].url))
    assert "no_id" in es.strata


def test_entry_has_arxiv_id_on_real_ids():
    from src.m3_matching.modeling.batches import entry_has_arxiv_id
    from src.schemas import Bibtex, Reference
    ents = [Bibtex(arxiv_id="2401.00001", citation_key="a", entry_type="misc", title="Attention is all you need",
                   authors=[], url="https://arxiv.org/abs/1706.03762v5"),
            Bibtex(arxiv_id="2401.00001", citation_key="b", entry_type="misc", title="BERT", authors=[])]
    refs = [Reference(arxiv_id="2401.00001", ref_arxiv_id="1706.03762", ref_title="Attention is all you need",
                      ref_authors=[]),
            Reference(arxiv_id="2401.00001", ref_arxiv_id="1810.04805", ref_title="BERT", ref_authors=[])]
    p = T.Paper("2401.00001", "test", "manual", ents, refs)
    p.tensor = F.build_feature_matrix(ents, refs)
    assert entry_has_arxiv_id(p, 0) and not entry_has_arxiv_id(p, 1)


def test_stress_mask_changes_only_masked_groups_and_never_the_cache(papers):
    spec = T.make_specs(0, 20, ["logreg"])["logreg"]
    model = T.fit_policy(spec, [p for p in papers if p.partition == "train"], T.TrainPolicy("A"))
    cache = T.EvalCache(papers)
    before = cache.get("test", True).batch.X.copy()
    rep = T.evaluate_with_stress(model, True, cache, "test")
    assert {"masked_overall", "masked_manual", "no_id", "manual_no_id"} <= set(rep)
    assert np.array_equal(before, cache.get("test", True).batch.X, equal_nan=True)
    assert rep["masked_manual"]["n"] == rep["manual"]["n"]
    plain = T.evaluate_partition(model, True, cache, "test")
    assert plain["overall"] == rep["overall"]


def test_bootstrap_delta_resamples_publications():
    d = E.bootstrap_mrr_delta([1, 1, 1, 1], [1, 1, 1, 1], ["a", "a", "b", "b"], n_boot=200)
    assert d["delta"] == 0 and d["se"] == 0 and d["lo"] == d["hi"] == 0
    d = E.bootstrap_mrr_delta([1, 1, 0.5, 0.5], [0, 0, 0.5, 0.5], ["a", "a", "b", "b"], n_boot=2000, seed=1)
    assert d["delta"] == pytest.approx(0.5) and d["n_groups"] == 2
    assert d["lo"] == 0.0 and d["hi"] == 1.0                    # 2 bài: mẫu toàn "b" cho 0, toàn "a" cho 1
    assert math.isnan(E.bootstrap_mrr_delta([], [], [])["delta"])
    with pytest.raises(ValueError):
        E.bootstrap_mrr_delta([1], [1, 1], ["a"])


# =============================================================== train: pipeline đầu-cuối
def _run(tmp_path, seed=0, shuffle_test_labels=False, models=("logreg", "lgbm"), cv_folds=3, **kw):
    ps, (bib, refs, split, files) = _papers(**kw)
    if shuffle_test_labels:
        rng = np.random.default_rng(123)
        for p in ps:
            if p.partition == "test":
                gts = [r.groundtruth for r in p.label_records]
                rng.shuffle(gts)
                p.label_records = [T.LabelRecord(r.citation_key, g, "matched" if g else r.status if r.status != "matched" else "no_match_confirmed", r.rule, r.annotator)
                                   for r, g in zip(p.label_records, gts)]
    T.build_tensors(ps)
    res = T.run_pipeline(ps, models=list(models), auto_share=(0.5,), cv_folds=cv_folds, n_boot=200, seed=seed,
                         n_estimators=40,
                         out_dir=tmp_path / "m", reports_dir=tmp_path / "r", predictions_path=tmp_path / "pred.parquet")
    return ps, res


def test_pipeline_end_to_end_beats_baseline_and_writes_valid_predictions(tmp_path):
    ps, res = _run(tmp_path, empty_pool_in_test=True)
    assert res["final_model"] in ("logreg", "lgbm")
    assert res["selection"]["comparison"][res["final_model"]]["beats_baseline"]
    for part in ("valid", "test"):
        assert set(res[part]) == {"baseline", "logreg", "lgbm"}
        assert res[part]["baseline"]["overall"]["n"] == sum(r.status == "matched" for p in ps
                                                            if p.partition == part for r in p.label_records)
    # bảng predictions: một dòng cho MỌI entry, kể cả entry chưa gán nhãn
    table = pq.read_table(tmp_path / "pred.parquet")
    assert table.num_rows == sum(len(p.entries) for p in ps) == res["predictions"]["rows"]
    d = table.to_pydict()
    labeled = {(p.arxiv_id, r.citation_key): r for p in ps for r in p.label_records}
    unl = [i for i in range(table.num_rows) if (d["arxiv_id"][i], d["citation_key"][i]) not in labeled]
    assert unl and all(d["groundtruth_arxiv_id"][i] is None for i in unl)
    empty = next(p for p in ps if not p.candidates)
    idx = [i for i in range(table.num_rows) if d["arxiv_id"][i] == empty.arxiv_id]
    assert idx and all(d[f"cand_{k}"][i] is None for i in idx for k in range(1, 6))
    # báo cáo và mô hình đã lưu
    for f in ("m3_results.json", "m3_results.md", "m3_ablation.csv"):
        assert (tmp_path / "r" / f).exists()
    assert (tmp_path / "m" / f"{res['final_model']}.pkl").exists()


def _same(a, b):
    """So sánh cấu trúc lồng nhau, coi nan == nan."""
    return repr(a) == repr(b)


def _no_timing(rows):
    return [{k: v for k, v in r.items() if not k.endswith("_s")} for r in rows]


def test_test_labels_never_influence_any_selection(tmp_path):
    """Đổi toàn bộ nhãn Test không được thay đổi chính sách chọn, mô hình cuối hay kết quả Valid."""
    _, a = _run(tmp_path / "a")
    _, b = _run(tmp_path / "b", shuffle_test_labels=True)
    assert a["chosen_policy"] == b["chosen_policy"] and a["final_model"] == b["final_model"]
    assert _same(_no_timing(a["ablation"]), _no_timing(b["ablation"])) and _same(a["valid"], b["valid"])
    assert _same(a["selection"], b["selection"])
    assert not _same(a["test"], b["test"])                              # chỉ riêng kết quả Test là khác


def test_pipeline_is_deterministic(tmp_path):
    _, a = _run(tmp_path / "a", seed=3)
    _, b = _run(tmp_path / "b", seed=3)
    assert _same(a["valid"], b["valid"]) and _same(a["test"], b["test"]) and a["chosen_policy"] == b["chosen_policy"]


def test_lambdarank_with_cv_run(tmp_path):
    _, res = _run(tmp_path, models=("lgbm_rank",), cv_folds=3)
    assert all(not math.isnan(r["sel_cv_mrr"]) for r in res["ablation"] if r["fitted"])
    assert res["chosen_policy"].keys() == {"lgbm_rank"} and res["selection"]["n_folds"] == 3


def test_selection_without_cv_uses_valid_only(tmp_path):
    _, res = _run(tmp_path, cv_folds=0)
    assert res["selection"]["n_folds"] == 0
    assert all(math.isnan(r["sel_cv_mrr"]) for r in res["ablation"] if r["fitted"])
    c = res["selection"]["comparison"][res["final_model"]]
    assert c["beats_baseline"] and c["ci90_lo"] <= c["delta"] <= c["ci90_hi"]


def test_falls_back_to_baseline_or_raises_when_nothing_beats_it(tmp_path):
    ps, _ = _papers()
    T.build_tensors(ps)
    res = T.run_pipeline(ps, models=[], n_boot=50, predictions_path=tmp_path / "p.parquet")
    assert res["final_model"] == "baseline"
    with pytest.raises(RuntimeError):
        T.run_pipeline(ps, models=[], n_boot=50, require_beat=True)


def test_feature_tensor_cache_is_content_addressed(tmp_path):
    ps, _ = _papers()
    T.build_tensors(ps[:3], cache_dir=tmp_path)
    first = [p.tensor.copy() for p in ps[:3]]
    for p in ps[:3]:
        p.tensor = None
    T.build_tensors(ps[:3], cache_dir=tmp_path)
    assert all(np.array_equal(a, p.tensor, equal_nan=True) for a, p in zip(first, ps[:3]))
    assert len(list(tmp_path.glob("*.npy"))) == 3
    ps[0].entries[0] = copy.copy(ps[0].entries[0])
    ps[0].entries[0].title = "completely different title here"
    T.build_tensors(ps[:1], cache_dir=tmp_path)                # nội dung đổi -> không dùng cache cũ
    assert len(list(tmp_path.glob("*.npy"))) == 4


def test_selection_pool_uses_whole_valid(papers):
    from src.m3_matching.modeling.selection import SelectionPool
    pool = SelectionPool(papers, "manual", cv_folds=2, seed=0)
    valid = [p for p in papers if p.partition == "valid"]
    assert {p.source for p in valid} == {"manual", "auto"}
    assert {p.arxiv_id for p in pool.valid} == {p.arxiv_id for p in valid}


@pytest.mark.parametrize("name", ["rf", "pairwise_lr", "cond_logit", "fusion"])
@pytest.mark.parametrize("policy", ["A", "D"])
def test_new_models_fit_rank_and_beat_chance(papers, name, policy):
    spec = T.make_specs(0, 20, [name])[name]
    pol = T.TrainPolicy("A") if policy == "A" else T.policy_grid()[-1]
    model = T.fit_policy(spec, [p for p in papers if p.partition == "train"], pol)
    assert model is not None
    es = T.EvalCache(papers).get("valid", spec.filled)
    ids = model.rank_ids(es.batch, 5)
    assert len(ids) == len(es.truth)
    rr = E.reciprocal_ranks([list(r) for r in ids], es.truth, 5)
    assert rr.mean() > 0.5                     # dữ liệu tổng hợp dễ: phải vượt xa ngẫu nhiên
    if name != "fusion":
        imp = model.feature_importance()
        assert imp is not None and set(imp) == set(F.FEATURE_NAMES)


def test_model_order_covers_every_trainable_model():
    from src.m3_matching.modeling.selection import MODEL_ORDER
    specs = T.make_specs(0, 20)
    assert set(MODEL_ORDER) == {n for n, s in specs.items() if s.trainable}


def test_validate_predictions_reports_entries_without_a_row():
    rows = [_row("2310.12345", "test", "vaswani2017", "1706.03762", "1706.03762", "1810.04805", "1409.0473",
                 "1512.03385", "1412.6980")]
    expected = {"2310.12345": ["vaswani2017", "supp"]}

    errors = E.validate_predictions(E.predictions_table(rows), POOLS, expected_keys=expected)

    assert any("thiếu dòng" in e and "supp" in e for e in errors)


def test_predictions_cover_empty_entries_and_papers_without_pool(tmp_path):
    import pandas as pd

    bib = pd.DataFrame([
        {"arxiv_id": "2410.00001", "citation_key": "vaswani2017", "entry_type": "article",
         "title": "Attention is all you need", "authors": ["Vaswani, Ashish"], "year": 2017},
        {"arxiv_id": "2410.00001", "citation_key": "supp", "entry_type": "misc"},                       # rỗng
        {"arxiv_id": "2410.00002", "citation_key": "lonely", "entry_type": "misc", "title": "No pool"},  # không pool
    ])
    ref = pd.DataFrame([
        {"arxiv_id": "2410.00001", "ref_arxiv_id": rid, "ref_title": t, "ref_authors": [], "ref_submission_date": None}
        for rid, t in [("1706.03762", "Attention is all you need"), ("1810.04805", "BERT"), ("1409.0473", "NMT")]
    ])
    split = {"2410.00001": {"partition": "test", "label_source": "manual"},
             "2410.00002": {"partition": "train", "label_source": "auto"}}
    papers = T.load_papers(bib, ref, split, {})
    T.build_tensors(papers)
    spec = T.make_specs(0, 10)["baseline"]

    from src.m3_matching.pipeline.stages import export_predictions
    df = export_predictions(spec.factory(), spec, papers, tmp_path / "p.parquet")

    keys = set(zip(df["arxiv_id"], df["citation_key"]))
    assert keys == {("2410.00001", "vaswani2017"), ("2410.00001", "supp"), ("2410.00002", "lonely")}
    supp = df[df["citation_key"] == "supp"].iloc[0]
    assert pd.isna(supp["groundtruth_arxiv_id"]) and not pd.isna(supp["cand_1"])
    lonely = df[df["citation_key"] == "lonely"].iloc[0]
    assert all(pd.isna(lonely[f"cand_{k}"]) for k in range(1, 6))
