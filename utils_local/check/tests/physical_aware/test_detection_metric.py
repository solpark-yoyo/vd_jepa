"""detection_metric CPU 시험: 짝 정답률·합의 규칙·bootstrap·점수 파일 계약 (GPU·가중치 없이)."""
import csv
import json
import os

import numpy as np
import pytest

from utils_local.physical_aware.detection_metric import score as SC
from utils_local.physical_aware.detection_metric import violation_pair_accuracy as V


def test_official_pairs_match_paper_columns():
    for ds, n in (("likephys", 800), ("intphys2", 506)):
        ps = V.load_pairs(ds)
        assert len(ps) == n and set(p["group"] for p in ps) == set(V.PAPER_MAIN[ds])
        assert all(p["valid"] != p["invalid"] for p in ps)


def test_pick_100_stratified_and_deterministic():
    from collections import Counter
    for ds, want in (("likephys", {8, 9}), ("intphys2", {25})):
        a, b = V.pick_pairs(ds, 100, 0), V.pick_pairs(ds, 100, 0)
        assert a == b and len({p["pair"] for p in a}) == 100
        c = Counter(p["group"] for p in a); assert set(c.values()) == want and set(c) == set(V.PAPER_MAIN[ds])
    s = [(p["group"], p["sub"]) for p in V.pick_pairs("intphys2", 100, 0)]; assert len(set(s)) == 100
    assert len(V.pick_pairs("likephys", 0, 0)) == 800


def test_paper650_drops_only_invalid_prefix():
    ps = V.paper650(V.all_pairs("likephys")); assert len(ps) == 650 and not any(p["viol"].startswith("invalid_") for p in ps)
    assert set(p["group"] for p in ps) == set(V.PAPER_MAIN["likephys"])
    assert V.geo_col("intphys2", "cornet", {}) == "V1|direct|speedstd" and V.geo_col("intphys2", "cornet", {"x": 1}) == "V1|hf|speedstd|flat"


def test_correct_and_macro():
    c = V.correct([1.0, -1.0, 0.0, 2.0]); assert c.tolist() == [1, 0, 0.5, 1]
    g = np.array(["a", "a", "b", "b"])
    assert V.macro(c, g, ["a", "b"]) == pytest.approx((0.5 + 0.75) / 2)
    with pytest.raises(SystemExit):
        V.correct([np.nan])


def test_majority_rules():
    Z = np.array([[1, 1, 1], [1, -1, -2], [1, -1, 0.5], [-1, 0.5, 0.1]], float)
    s = V.majority(Z)
    assert s[0] == 1                        # 3–1
    assert s[1] == np.sign(Z[:, 1].sum())   # 2–2 → z 합
    assert s[2] == 1                        # 3–1
    assert V.majority(np.array([[1.0], [1.0], [0.0], [0.0]]))[0] == 1 and V.majority(np.array([[1.0], [1.0], [-5.0], [0.0]]))[0] == -1   # 3 표가 안 되면 z 합
    assert V.majority(np.array([[1.0], [1.0], [-5.0]]))[0] == 1   # 3 개: 과반 2


def test_or_is_label_free_and_any_correct_is_upper_bound():
    rng = np.random.default_rng(0); D = [rng.normal(0.2, 1, 200) for _ in range(4)]; Z = np.stack([V.zrms(d) for d in D])
    o = V.by_or(Z); assert (o == Z[np.abs(Z).argmax(0), np.arange(200)]).all()
    assert (V.by_or(-Z) == -o).all()        # 부호 뒤집기에 대칭 → 라벨 정보를 쓰지 않음
    assert (V.any_correct(D) > 0).mean() >= (o > 0).mean()
    assert np.allclose(V.zrms(-D[0]), -V.zrms(D[0]))


def test_bootstrap_ci_deterministic_and_clustered():
    g = np.repeat(V.PAPER_MAIN["likephys"], 10); c = (np.random.default_rng(1).random(120) < 0.8).astype(float)
    a = V.boot_ci(c, g, V.PAPER_MAIN["likephys"], "likephys", 200); b = V.boot_ci(c, g, V.PAPER_MAIN["likephys"], "likephys", 200)
    assert (a == b).all() and a[0] <= 100 * 0 + V.macro(c, g, V.PAPER_MAIN["likephys"]) <= a[1]
    g2 = np.repeat(V.PAPER_MAIN["intphys2"], 30); assert len(V.boot_ci(c, g2, V.PAPER_MAIN["intphys2"], "intphys2", 50)) == 2


def test_auroc_matches_definition():
    assert V.auroc([2, 3], [0, 1]) == 1.0 and V.auroc([1, 1], [1, 1]) == 0.5 and V.auroc([0], [1]) == 0.0


def test_item_path_unique_and_list(tmp_path):
    p = tmp_path / "l.csv"; p.write_text("video\na/b.mp4\na__b.mp4\n")
    assert SC.read_list(str(p)) == ["a/b.mp4", "a__b.mp4"]
    p.write_text("video\na\na\n")
    with pytest.raises(SystemExit):
        SC.read_list(str(p))


def test_table_end_to_end(tmp_path, monkeypatch):
    rec, res, ev = tmp_path / "record", tmp_path / "results", tmp_path / "eval"
    rng = np.random.default_rng(3)
    for ds in ("likephys", "intphys2"):
        ps = V.pick_pairs(ds, 100, 0); d = rec / ds; d.mkdir(parents=True)
        with open(d / "pairs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ps[0])); w.writeheader(); w.writerows(ps)
        vids = list(dict.fromkeys(v for p in ps for v in (p["valid"], p["invalid"]))); bad = {p["invalid"] for p in ps}
        for m, cols in {"geo_dinov2": [V.GEO_COL[ds]["dinov2"]], "geo_cornet": [V.GEO_COL[ds]["cornet"]], "geo_vonenet": [V.GEO_COL[ds]["vonenet"]],
                        "videomae": ["score"], "wm_vitl": ["score"], "voe": ["s4", "s8", "s12", "voe_mean"]}.items():
            with open(d / f"{m}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["video", *cols])
                for v in vids:
                    w.writerow([v, *[float(v in bad) + rng.normal(0, .1) for _ in cols]])
    assert V.main(["table", "--record", str(rec), "--results", str(res), "--eval", str(ev), "--n_boot", "20", "--official", "0", "--any_path"]) == 0
    t = (res / "violation_pair_accuracy.md").read_text()
    assert "ours (VoE)" in t and "wm_vitg" in t and "geo_dinov3" in t and "†" in t and "재현 판정 보류" in t
    assert os.path.exists(ev / "pairs_likephys.csv")
