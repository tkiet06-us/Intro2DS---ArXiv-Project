"""Kiểm thử src/m3_matching/labeling/split.py: mỗi thành viên góp 1 manual + 1 auto vào Valid và Test."""
import json
from pathlib import Path

import pytest

from src.m3_matching.labeling import split as SP

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
RANGES = SP.load_member_ranges(CONFIG)  # dải thật của nhóm
MEMBERS = [m for m, _, _ in RANGES]

IDS = {  # 3 bài manual + 4 bài auto cho mỗi thành viên, đúng dải ID
    "kiet": "2410.{:05d}", "khang": "2411.{:05d}", "nhi": "2502.{:05d}",
    "bao": "2503.{:05d}", "kien": "2506.{:05d}",
}
BASE = {"kiet": 13100, "khang": 4000, "nhi": 18300, "bao": 17000, "kien": 1000}


def _files(n_manual=3, n_auto=4, matched=8):
    files, planned = {}, {}
    for m, fmt in IDS.items():
        for i in range(n_manual + n_auto):
            aid = fmt.format(BASE[m] + i)
            if i < n_manual:
                planned[aid] = m
            else:
                files[aid] = {"label_source": "auto", "n_matched": matched}
    return files, planned


def test_config_ranges_are_loaded_in_file_order():
    assert MEMBERS == ["kiet", "kien", "bao", "nhi", "khang"]


def test_member_of_ranges():
    mo = lambda a: SP.member_of(a, RANGES)  # noqa: E731
    assert mo("2410.13025") == "kiet" and mo("2410.18024") == "kiet" and mo("2410.18025") is None
    assert mo("2503.01913") == "nhi" and mo("2502.18235") == "nhi" and mo("2502.21321") == "nhi"
    assert mo("2503.16914") == "bao" and mo("2503.05000") is None
    assert mo("hep-th/9901001") is None


@pytest.mark.parametrize("members, fragment", [
    ({"a": "2410.1-2410.5", "b": "2410.4-2410.9"}, "chồng nhau"),
    ({"a": "2410.9-2410.1"}, "lớn hơn cuối"),
    ({"a": "2410.13025"}, "sai dạng"),
    ({}, "rỗng"),
])
def test_bad_ranges_rejected(members, fragment):
    with pytest.raises(SP.SplitError, match=fragment):
        SP.parse_member_ranges(members)


def test_each_member_contributes_one_manual_and_one_auto_per_eval_set():
    files, planned = _files()
    split, warnings = SP.make_split(files, planned, ranges=RANGES)
    assert warnings == []
    for m in MEMBERS:
        for part in ("valid", "test"):
            for src in ("manual", "auto"):
                n = sum(v["member"] == m and v["partition"] == part and v["label_source"] == src
                        for v in split.values())
                assert n == 1, (m, part, src)
    assert all(v["partition"] == "train" for v in split.values()
               if v["partition"] not in ("valid", "test"))


def test_split_is_deterministic_and_independent_per_member():
    files, planned = _files()
    a, _ = SP.make_split(files, planned, ranges=RANGES, seed=1)
    assert a == SP.make_split(files, planned, ranges=RANGES, seed=1)[0]
    # Thêm một bài manual cho kiet không làm đổi lựa chọn của người khác hay bài auto.
    planned2 = dict(planned, **{"2410.13200": "kiet"})
    b, _ = SP.make_split(files, planned2, ranges=RANGES, seed=1)
    for aid, v in a.items():
        if v["member"] != "kiet" or v["label_source"] == "auto":
            assert b[aid] == v


def test_auto_with_too_few_matched_is_not_chosen_for_eval():
    files, planned = _files()
    poor = [aid for aid, f in files.items() if aid.startswith("2410")][:2]
    for aid in poor:
        files[aid] = {"label_source": "auto", "n_matched": 1}
    split, _ = SP.make_split(files, planned, ranges=RANGES, min_auto_matched=5)
    assert all(split[aid]["partition"] == "train" for aid in poor)


def test_missing_papers_raise_or_warn():
    files, planned = _files(n_manual=1)
    with pytest.raises(SP.SplitError):
        SP.make_split(files, planned, ranges=RANGES)
    _, warnings = SP.make_split(files, planned, ranges=RANGES, allow_missing=True)
    assert any("manual" in w for w in warnings)


def test_manual_paper_cannot_also_be_auto():
    files, planned = _files()
    aid = next(iter(planned))
    files[aid] = {"label_source": "auto", "n_matched": 9}
    with pytest.raises(SP.SplitError, match="không được qua pipeline auto"):
        SP.make_split(files, planned, ranges=RANGES)


def test_check_assignment_warns_without_changing_split():
    files, planned = _files()
    some = sorted(planned)[:2]
    files[some[1]] = {"label_source": "auto", "n_matched": 9}
    warns = SP.check_assignment(files, {some[0]: "kiet", some[1]: "kiet"}, RANGES)
    assert any("chưa có file nhãn" in w for w in warns) and any("file nhãn là 'auto'" in w for w in warns)


def test_cli_writes_split_json(tmp_path):
    files, planned = _files()
    for aid in planned:                                  # bài manual: có file nhãn manual
        files[aid] = {"label_source": "manual", "n_matched": 22}
    for aid, f in files.items():
        labels = [{"citation_key": f"k{i}", "groundtruth_arxiv_id": "2001.00001",
                   "label_status": "matched"} for i in range(f["n_matched"])]
        (tmp_path / f"{aid}.json").write_text(json.dumps(
            {"arxiv_id": aid, "label_source": f["label_source"], "labels": labels}), encoding="utf-8")
    SP.main(["--config", str(CONFIG), "--labels", str(tmp_path), "--range-counts", ""])
    split = json.loads((tmp_path / "split.json").read_text(encoding="utf-8"))
    assert len(split) == len(files)
    assert {v["member"] for v in split.values()} == set(MEMBERS)
    assert sum(v["label_source"] == "manual" and v["partition"] == "test" for v in split.values()) == len(MEMBERS)
