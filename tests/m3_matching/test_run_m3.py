"""Kiểm thử src/m3_matching/pipeline/run_m3.py: một lệnh từ bảng + nhãn tới predictions và các file thống kê."""
import json
import random
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import synth as S  # noqa: E402

from src.m3_matching import evaluation as E  # noqa: E402
from src.m3_matching import features as F  # noqa: E402
from src.m3_matching.labeling import split as SP  # noqa: E402
from src.m3_matching.pipeline import run_m3 as R  # noqa: E402

OUTPUTS = ["config.json", "data_stats.csv", "split.json", "split_summary.csv", "label_issues.csv", "dropped_labels.csv",
           "preprocess_stats.csv",
           "feature_stats.csv", "positive_by_source.csv", "policy_stats.csv", "ablation_valid.csv",
           "policy_selection.csv", "selection.csv", "results.csv",
           "per_publication.csv", "feature_importance.csv", "predictions.parquet", "errors.csv",
           "metrics.json", "run.log"]


def _dataset(tmp_path, n_manual=5, n_auto=5, members=("an", "binh"), seed=0):
    """Dữ liệu giả cho 2 thành viên với dải ID riêng; ghi Parquet + file nhãn + config."""
    rng = random.Random(seed)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("m3_labeling:\n  members:\n" + "".join(
        f"    {m}: \"23{i + 1:02d}.10000-23{i + 1:02d}.19999\"\n" for i, m in enumerate(members)), encoding="utf-8")
    labels = tmp_path / "labels"
    labels.mkdir()
    bib, ref = [], []
    for i, _ in enumerate(members):
        for j in range(n_manual + n_auto):
            aid = f"23{i + 1:02d}.{10000 + j:05d}"
            src = "manual" if j < n_manual else "auto"
            n_refs = rng.randint(34, 40) if src == "manual" else rng.randint(18, 26)
            b, r, doc = S.make_paper(rng, aid, src, n_refs, rng.randint(2, 6))
            bib += b
            ref += r
            (labels / f"{aid.replace('.', '-')}.json").write_text(json.dumps(doc), encoding="utf-8")
    proc = tmp_path / "processed"
    proc.mkdir()
    pd.DataFrame(bib).to_parquet(proc / "bibtex.parquet")
    pd.DataFrame(ref).to_parquet(proc / "references.parquet")
    return cfg, labels, proc


def _run(tmp_path, cfg, labels, proc, *extra):
    out = tmp_path / "out"
    metrics = R.main(["--processed-dir", str(proc), "--labels", str(labels), "--config", str(cfg),
                      "--out-dir", str(out), "--predictions", str(out / "predictions.parquet"),
                      "--models", "logreg", "lgbm", "--trees", "40",
                      "--auto-share", "0.3", "--n-boot", "200", "--log-every", "0", *extra])
    return out, metrics


def test_full_run_writes_every_output(tmp_path):
    cfg, labels, proc = _dataset(tmp_path)
    out, metrics = _run(tmp_path, cfg, labels, proc)
    for name in OUTPUTS:
        assert (out / name).exists(), name
    # split: mỗi thành viên đúng 1 manual + 1 auto ở Valid và ở Test
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    for m in ("an", "binh"):
        for part in ("valid", "test"):
            for src in ("manual", "auto"):
                assert sum(v["member"] == m and v["partition"] == part and v["label_source"] == src
                           for v in split.values()) == 1
    assert metrics["primary_group"] == "manual"
    # predictions: hợp lệ schema, đủ mọi entry của mọi bài
    t = E.read_predictions(out / "predictions.parquet")
    bib = pd.read_parquet(proc / "bibtex.parquet")
    assert t.num_rows == len(bib.drop_duplicates(["arxiv_id", "citation_key"]))
    # lưới: 2 mô hình x 4 chính sách (A, B(ρ=0.3), C, D), đều có điểm chọn (CV + Valid) và điểm Valid
    grid = pd.read_csv(out / "ablation_valid.csv")
    assert len(grid) == 8 and set(grid["policy"]) == {"A", "B(ρ=0.3)", "C", "D"} and grid["fitted"].all()
    assert grid["sel_mrr"].notna().all() and grid["sel_cv_mrr"].notna().all() and "valid_manual_no_id_mrr" in grid
    sel = pd.read_csv(out / "selection.csv")
    assert set(sel["model"]) == {"logreg", "lgbm"} and sel["final"].sum() <= 1
    assert {"delta", "ci90_lo", "ci90_hi", "significant", "within_1se_of_best"} <= set(sel.columns)
    ps = pd.read_csv(out / "policy_selection.csv")
    assert len(ps) == 8 and ps.groupby("model")["chosen"].sum().eq(1).all()
    res = pd.read_csv(out / "results.csv")
    assert {"baseline", "logreg", "lgbm"} <= set(res["model"]) and set(res["partition"]) == {"valid", "test"}
    assert res["final"].sum() == 2 * len(R.REPORT_GROUPS)         # 2 tập x mọi nhóm của mô hình cuối
    assert {"no_id", "manual_no_id", "masked_manual"} <= set(res["group"])
    pstats = pd.read_csv(out / "policy_stats.csv")
    c = pstats.set_index("policy").loc["C"]
    assert c["tong_trong_so_auto"] == pytest.approx(c["tong_trong_so_manual"], rel=1e-3)
    assert pstats.set_index("policy").loc["D", "nhom_che_tieu_de"] >= 0
    fs = pd.read_csv(out / "feature_stats.csv")
    assert len(fs) == len(F.FEATURE_NAMES) and (fs.set_index("feature").loc["title_lev_sim", "chenh_lech"] > 0)
    log = (out / "run.log").read_text(encoding="utf-8")
    assert "BƯỚC: 6." in log and "HOÀN TẤT" in log and "lưới mô hình x chính sách" in log


def test_same_seed_same_split_and_predictions(tmp_path):
    cfg, labels, proc = _dataset(tmp_path)
    runs = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        runs.append(_run(tmp_path / name, cfg, labels, proc)[0])
    out1, out2 = runs
    assert (out1 / "split.json").read_text() == (out2 / "split.json").read_text()
    assert pd.read_parquet(out1 / "predictions.parquet").equals(pd.read_parquet(out2 / "predictions.parquet"))


def test_auto_only_needs_flag(tmp_path):
    cfg, labels, proc = _dataset(tmp_path, n_manual=0, n_auto=6)
    with pytest.raises(SP.SplitError):                          # thiếu manual: dừng ngay ở bước chia tập
        _run(tmp_path, cfg, labels, proc)
    out, metrics = _run(tmp_path, cfg, labels, proc, "--allow-missing-manual")
    assert metrics["primary_group"] == "auto"
    issues = pd.read_csv(out / "label_issues.csv")
    assert not issues["fatal"].any()
    assert E.read_predictions(out / "predictions.parquet").num_rows > 0


def test_missing_tables_message(tmp_path):
    cfg, labels, _ = _dataset(tmp_path)
    with pytest.raises(FileNotFoundError, match="--raw-dir"):
        R.main(["--processed-dir", str(tmp_path / "khong_co"), "--labels", str(labels),
                "--config", str(cfg), "--out-dir", str(tmp_path / "o")])
