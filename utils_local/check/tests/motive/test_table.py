"""[motive] table CPU 시험: 주 표 (≥0.5·≥4 비율) · CI 결정성 (arm_eval.boot) · 짝 차이 · FT seed 평균 · 묶음 최고 표시 · VoE vs MOTIVE 판정 ·
manifest 기준 영상 집합 · VideoPhy-2 sentinel 멈춤."""
import csv
import json

import numpy as np
import pytest

from utils_local.motive import table as TB
from utils_local.phyco import arm_eval as AE

VIDS = [f"v{i:02d}_s0.mp4" for i in range(6)]


def write_vp(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
        for v, sa, pc in rows:
            w.writerow([v, "c", sa, pc])
    return str(path)


def write_dd(path, rows):
    with open(path, "w") as f:
        for v, d in rows:
            f.write(json.dumps({"video": v, "dynamic": d, "n_pairs": 3}) + "\n")
    return str(path)


def write_man(path, vids, cap="c"):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption"]); w.writerows([[v, cap] for v in vids])
    return str(path)


def arm(tmp_path, name, vp2, vp, dd, vids=VIDS, man=None, tag="s0"):
    d = tmp_path / name / tag; d.mkdir(parents=True, exist_ok=True)
    return (f"{name}=man:{write_man(d / 'captions.csv', man or VIDS)},"
            f"vp2:{write_vp(d / 'vp2.csv', [(v, a, b) for v, (a, b) in zip(vids, vp2)])},"
            f"vp:{write_vp(d / 'vp.csv', [(v, a, b) for v, (a, b) in zip(vids, vp)])},"
            f"dd:{write_dd(d / 'dd.jsonl', list(zip(vids, dd)))}")


BASE_VP2 = [(3, 2), (4, 3), (2, 2), (5, 4), (3, 3), (4, 2)]
MOT_VP2 = [(3, 3), (4, 4), (3, 2), (5, 5), (3, 4), (4, 4)]


def make(tmp_path):
    b = arm(tmp_path, "base", BASE_VP2, [(0.6, 0.4)] * 6, [0, 1, 0, 0, 1, 0])
    m = arm(tmp_path, "motive", MOT_VP2, [(0.6, 0.7)] * 6, [1, 1, 1, 0, 1, 1])
    return b, m


def run(tmp_path, *arms, n_boot=1000, extra=()):
    out = tmp_path / "t"
    argv = sum((["--arm", a] for a in arms), []) + ["--base", "base", "--n_boot", str(n_boot), "--seed", "0", "--out_dir", str(out)] + list(extra)
    assert TB.main(argv) == 0
    return out, json.load(open(out / "table.json"))


def test_main_table_values_ci_paired(tmp_path):
    out, r = run(tmp_path, *make(tmp_path))
    mb, mm = r["arms"]["base"], r["arms"]["motive"]
    assert mm["vp2_pc4"] == pytest.approx(4 / 6) and mb["vp2_pc4"] == pytest.approx(1 / 6)
    assert mm["vp2_sa4"] == pytest.approx(3 / 6) and mb["vp_pc"] == 0.0 and mm["vp_pc"] == 1.0 and mm["vp_sa"] == 1.0
    assert mb["dd"] == pytest.approx(2 / 6) and mm["dd"] == pytest.approx(5 / 6) and mm["vp2_pc"] == pytest.approx(22 / 6)
    diff = [0, 1, 0, 0, 1, 1]                                                   # PC≥4: motive − base
    assert mm["vp2_pc4_diff"] == pytest.approx(3 / 6)
    assert mm["vp2_pc4_diff_ci95"] == AE.boot(diff, 1000, 0) and mm["vp2_pc4_p"] == pytest.approx(AE.sign_p(diff))
    assert mm["vp2_pc4_ci95"] == AE.boot([0, 1, 0, 1, 1, 1], 1000, 0)
    md = open(out / "table.md").read()
    head = md.splitlines()[0]
    assert head == "| arm | VideoPhy SA↑ | VideoPhy PC↑ | VideoPhy-2 SA↑ | VideoPhy-2 PC↑ |"     # 주 표 4 열만
    assert "| MOTIVE<sup>*</sup> | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.50 [" in md      # 2 자리 + CI, baseline 묶음 최고
    assert "Dynamic degree" not in head and "Dynamic degree" in open(out / "aux_table.md").read()
    assert json.load(open(out / "aux_table.json"))["arms"]["motive"]["dd"] == pytest.approx(5 / 6)
    assert not (out / "compare_voe_surprise_vs_motive.json").exists()           # voe 가 없으면 판정 없음


def test_deterministic(tmp_path):
    b, m = make(tmp_path)
    arms = {}
    for x in (b, m):
        n, s = TB.parse_arm(x); arms.setdefault(n, []).append(s)
    r = [TB.build(arms, "base", 300, 0) for _ in range(2)]
    for x in r:
        x.pop("mats")
    assert r[0] == r[1]
    rng = np.random.default_rng(0); d = np.array([0, 1, 0, 0, 1, 1], float)
    ms = [d[rng.integers(0, 6, 6)].mean() for _ in range(300)]
    assert r[0]["arms"]["motive"]["vp2_pc4_diff_ci95"] == [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]


def test_ft_seed_mean_and_order_best(tmp_path):
    b, m = make(tmp_path)
    m1 = arm(tmp_path, "motive", [(3, 2)] * 6, [(0.6, 0.7)] * 6, [0] * 6, tag="s1")   # seed 1: PC≥4 없음
    v0 = arm(tmp_path, "voe_surprise", [(4, 4)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    r0 = arm(tmp_path, "random", [(4, 5)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    out, r = run(tmp_path, v0, m, b, m1, r0)
    assert list(r["arms"]) == ["base", "random", "motive", "voe_surprise"]          # 행 순서 고정
    assert r["n_ft_seeds"]["motive"] == 2
    assert r["arms"]["motive"]["vp2_pc4"] == pytest.approx(np.mean([(a + 0) / 2 for a in [0, 1, 0, 1, 1, 1]]))
    assert r["arms"]["motive"]["dd"] == pytest.approx(np.mean([(a + 0) / 2 for a in [1, 1, 1, 0, 1, 1]]))
    assert set(r["best"]) == {"random", "voe_surprise"}                            # baseline 묶음 최고 = random (PC≥4 1.0), ours = voe
    assert r["arms"]["voe_surprise"]["group"] == "ours" and r["arms"]["motive"]["group"] == "baseline"
    md = open(out / "table.md").read()
    assert "| random<sup>*</sup> |" in md and "| ours (VoE surprise)<sup>*</sup> |" in md and "| MOTIVE |" in md
    c = json.load(open(out / "compare_voe_surprise_vs_motive.json"))
    d = [1 - x / 2 for x in [0, 1, 0, 1, 1, 1]]
    mv = np.ones((1, 6)); mm = np.array([[0, 1, 0, 1, 1, 1], [0] * 6], float)          # seed × 영상 (motive seed 2 개)
    assert c["metrics"]["vp2_pc4"]["diff"] == pytest.approx(np.mean(d)) and c["metrics"]["vp2_pc4"]["ci95"] == TB.boot2(mv, mm, 1000, 0)
    assert c["metrics"]["vp2_pc4"]["ci_method"] == "seed×video bootstrap"
    assert r["arms"]["motive"]["vp2_pc4_ci95"] == TB.boot2(mm, None, 1000, 0)
    assert "2 단계 bootstrap" in md and "seed 1 개인 arm (random, ours (VoE surprise))" in md
    assert c["verdict"] == "VoE 가 더 높음" and "dd" in c["metrics"]
    cm = open(out / "compare_voe_surprise_vs_motive.md").read()
    assert cm.startswith("판정 (주 지표 VideoPhy-2 PC≥4") and "보조: 움직임을 줄여" in cm


def test_verdict_rules():
    assert TB.verdict([0.1, 0.3], "A", "B") == "A 가 더 높음"
    assert TB.verdict([-0.3, -0.1], "A", "B") == "B 가 더 높음"
    assert TB.verdict([-0.1, 0.2], "A", "B") == "유의한 차이를 확인하지 못함 (CI 가 0 포함)"


def test_tie_marks_all_in_group(tmp_path):
    b, m = make(tmp_path)
    w = arm(tmp_path, "motive_wo_motion_mask", MOT_VP2, [(0.6, 0.7)] * 6, [0] * 6)
    _, r = run(tmp_path, b, m, w)
    assert set(r["best"]) == {"motive", "motive_wo_motion_mask"}


def test_manifest_mismatch(tmp_path):
    b, _ = make(tmp_path)
    m = arm(tmp_path, "motive", MOT_VP2[:5], [(0.6, 0.7)] * 5, [1] * 5, vids=VIDS[:5])    # 영상 하나 빠짐 (manifest 는 6 개)
    with pytest.raises(SystemExit, match="manifest"):
        run(tmp_path, b, m)
    b2 = arm(tmp_path, "base", BASE_VP2[:5], [(0.6, 0.4)] * 5, [0] * 5, vids=VIDS[:5], tag="x")   # 모든 arm 에서 같이 빠져도 manifest 로 잡음
    m2 = arm(tmp_path, "motive", MOT_VP2[:5], [(0.6, 0.7)] * 5, [1] * 5, vids=VIDS[:5], tag="x")
    with pytest.raises(SystemExit, match="manifest"):
        run(tmp_path, b2, m2)


def test_dd_only_mismatch(tmp_path):
    b, m = make(tmp_path)
    with open(m.split("dd:")[1], "a") as f:
        f.write(json.dumps({"video": "extra_s0.mp4", "dynamic": 1}) + "\n")
    with pytest.raises(SystemExit, match="dd"):
        run(tmp_path, b, m)


def test_videophy2_sentinel_stops(tmp_path):
    _, m = make(tmp_path)
    b = arm(tmp_path, "base", [(0, 2)] + BASE_VP2[1:], [(0.6, 0.4)] * 6, [0] * 6, tag="bad")   # 파싱 실패 0
    with pytest.raises(SystemExit, match=r"범위 밖.*v00_s0.mp4"):
        run(tmp_path, b, m)


def test_bad_inputs(tmp_path):
    b, m = make(tmp_path)
    with pytest.raises(SystemExit):                                                # base 없음
        run(tmp_path, m)
    with pytest.raises(SystemExit):                                                # 원천 묶음이 다름
        run(tmp_path, b, m.rsplit(",dd:", 1)[0])
    with pytest.raises(SystemExit):                                                # manifest 없음
        run(tmp_path, b.split(",", 1)[0].split("=")[0] + "=" + b.split(",", 1)[1], m.split(",", 1)[0].split("=")[0] + "=" + m.split(",", 1)[1])
    with pytest.raises(SystemExit):
        TB.parse_arm("x=foo:/a.csv")
    b9 = arm(tmp_path, "base", BASE_VP2, [(0.6, 0.4)] * 6, [0] * 6, tag="s9")
    with pytest.raises(SystemExit):                                                # base 는 seed 하나 (학습 없음)
        run(tmp_path, b, b9, m)
    vp2 = b.split("vp2:")[1].split(",")[0]
    with open(vp2, "a") as f:
        f.write("v99_s0.mp4,c,nan,3\n")
    with pytest.raises(SystemExit, match="유한"):
        run(tmp_path, b, m)


def test_compare_all_criteria_and_no_verdict(tmp_path):
    b, m = make(tmp_path)
    v0 = arm(tmp_path, "voe_surprise", [(4, 4)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    r0 = arm(tmp_path, "random", [(4, 5)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    f0 = arm(tmp_path, "full_ft", [(4, 4)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    w0 = arm(tmp_path, "motive_wo_motion_mask", BASE_VP2, [(0.6, 0.6)] * 6, [0] * 6)
    out, _ = run(tmp_path, b, m, v0, r0, f0, w0)
    c = json.load(open(out / "compare.json"))["criteria"]
    pairs = [(x["a"], x["b"]) for x in c]
    assert pairs == [("voe_surprise", "base"), ("voe_surprise", "random"), ("voe_surprise", "full_ft"), ("voe_surprise", "motive"),
                     ("motive", "base"), ("motive", "random"), ("motive", "full_ft"), ("motive", "motive_wo_motion_mask")]   # motion_mag 없음 → 뺌
    d = {(x["a"], x["b"]): x for x in c}
    assert d[("voe_surprise", "base")]["verdict"] == "VoE 가 더 높음"
    assert d[("voe_surprise", "random")]["verdict"].startswith("유의한 차이를 확인하지 못함")          # 둘 다 PC≥4 = 1
    assert "근거 없음" in d[("voe_surprise", "full_ft")]["reading"]
    assert d[("motive", "random")]["metrics"]["vp2_pc4"]["diff"] == pytest.approx(-2 / 6)
    assert set(d[("motive", "base")]["metrics"]) == {"vp2_pc4", "vp2_sa4", "vp_sa", "vp_pc", "dd"}
    md = open(out / "compare.md").read()
    assert "## motion mask 기여 (MOTIVE 만): MOTIVE − MOTIVE w/o MM" in md
    out2 = tmp_path / "t2"
    assert TB.main(sum((["--arm", x] for x in (b, m, v0)), []) + ["--n_boot", "50", "--verdict", "0", "--out_dir", str(out2)]) == 0
    cv = json.load(open(out2 / "compare_voe_surprise_vs_motive.json"))
    assert cv["verdict"] == "기능 확인, 판정 없음" and all(x["verdict"] == "기능 확인, 판정 없음" for x in cv["metrics"].values())
    assert "diff" in cv["metrics"]["vp2_pc4"]


def test_combined_verdict(tmp_path):
    b, m = make(tmp_path)
    v0 = arm(tmp_path, "voe_surprise", [(4, 4)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    r0 = arm(tmp_path, "random", [(4, 2)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    out, _ = run(tmp_path, b, m, v0, r0)
    c = json.load(open(out / "compare.json"))["combined"]
    assert c["voe_surprise"]["verdict"] == "판정 보류 (arm 없음: motion_magnitude)"
    g = arm(tmp_path, "motion_magnitude", [(4, 2)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    out, _ = run(tmp_path, b, m, v0, r0, g)
    c = json.load(open(out / "compare.json"))["combined"]
    assert c["voe_surprise"]["verdict"].startswith("예")                       # VoE PC≥4 = 1 vs 0·1/6·0
    assert c["motive"]["verdict"].startswith("확인하지 못함") or c["motive"]["verdict"].startswith("예")
    g2 = arm(tmp_path, "motion_magnitude", [(5, 5)] * 6, [(0.6, 0.6)] * 6, [0] * 6, tag="hi")
    out, _ = run(tmp_path, b, m, v0, r0, g2)
    c = json.load(open(out / "compare.json"))["combined"]
    assert c["motive"]["verdict"] == "확인하지 못함 (CI 가 0 포함: motion mag)" and c["voe_surprise"]["verdict"].startswith("확인하지 못함")
    assert "결합 판정" in open(out / "compare.md").read()
    vb = arm(tmp_path, "voe_surprise", [(4, 2)] * 6, [(0.6, 0.6)] * 6, [0] * 6, tag="bad")         # PC≥4 0 vs motion mag 1 → 아니오
    out, _ = run(tmp_path, b, m, vb, r0, g2)
    assert json.load(open(out / "compare.json"))["combined"]["voe_surprise"]["verdict"] == "아니오 (motion mag 보다 낮음)"


def test_seed_note_single(tmp_path):
    out, r = run(tmp_path, *make(tmp_path))
    assert "FT seed 1 개 — seed 변동은 CI 에 반영 안 됨 (조건부 결과" in open(out / "table.md").read()
    assert r["arms"]["motive"]["vp2_pc4_diff_ci95"] == AE.boot([0, 1, 0, 0, 1, 1], 1000, 0)      # seed 하나면 영상 bootstrap 그대로


def test_boot2_resamples_seeds():
    a = np.array([[1.0] * 8, [0.0] * 8])                                         # seed 사이 변동만
    lo, hi = TB.boot2(a, None, 2000, 0)
    assert lo == 0.0 and hi == 1.0                                               # 영상만 재표집하면 [0.5, 0.5]


def test_manifest_caption_mismatch(tmp_path):
    b, m = make(tmp_path)
    man = m.split("man:")[1].split(",")[0]
    write_man(man, VIDS, cap="another prompt")
    with pytest.raises(SystemExit, match="caption"):
        run(tmp_path, b, m)


def test_new_baselines_rows_and_compares(tmp_path):
    b, m = make(tmp_path)
    v0 = arm(tmp_path, "voe_surprise", [(4, 4)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    w0 = arm(tmp_path, "wmreward", [(4, 2)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    j0 = arm(tmp_path, "vjepa_feat", [(4, 5)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    out, r = run(tmp_path, v0, j0, w0, b, m)
    assert list(r["arms"]) == ["base", "vjepa_feat", "wmreward", "motive", "voe_surprise"]
    assert r["arms"]["wmreward"]["group"] == "baseline" and r["arms"]["vjepa_feat"]["display"] == "V-JEPA feat"
    assert set(r["best"]) == {"vjepa_feat", "voe_surprise"}
    for x in ("motive", "wmreward", "vjepa_feat"):
        assert (out / f"compare_voe_surprise_vs_{x}.json").exists()
    assert json.load(open(out / "compare_voe_surprise_vs_wmreward.json"))["verdict"] == "VoE 가 더 높음"
    md = open(out / "compare.md").read()
    assert "참고 VoE − WMReward (PC≥4): VoE 가 더 높음" in md and "참고 VoE − V-JEPA feat" in md


def test_manifest_caption_required(tmp_path):
    b, m = make(tmp_path)
    man = m.split("man:")[1].split(",")[0]
    write_man(man, VIDS, cap="")
    with pytest.raises(SystemExit, match="빈 영상"):
        run(tmp_path, b, m)
    with open(man, "w", newline="") as f:
        csv.writer(f).writerows([["video"]] + [[v] for v in VIDS])
    with pytest.raises(SystemExit, match="caption·prompt 열이 없음"):
        run(tmp_path, b, m)


def test_boot2_seed_pairing():
    a = np.array([[1.0] * 8, [0.0] * 8]); b = a.copy()                          # 같은 seed 끼리 같은 값 → 짝 차이 0
    assert TB.boot2(a, b, 1000, 0) == [0.0, 0.0]
    assert TB.boot2(a, b[:1], 1000, 0) != [0.0, 0.0]                              # seed 수가 다르면 따로 재표집


def test_pairs_seed_table_and_old_outputs_unchanged(tmp_path):
    b, m = make(tmp_path)
    m1 = arm(tmp_path, "motive", [(3, 2)] * 6, [(0.6, 0.7)] * 6, [0] * 6, tag="s1")
    r0 = arm(tmp_path, "random", [(4, 5)] * 6, [(0.6, 0.6)] * 6, [0] * 6)
    r1 = arm(tmp_path, "random", [(4, 5)] * 3 + [(4, 2)] * 3, [(0.6, 0.6)] * 6, [0] * 6, tag="s1")
    base = sum((["--arm", x] for x in (b, m, m1, r0, r1)), []) + ["--n_boot", "1000"] + ["--seed_ids", "motive=0,2", "--seed_ids", "random=0,2"]
    o1, o2 = tmp_path / "old", tmp_path / "new"
    assert TB.main(base + ["--out_dir", str(o1)]) == 0
    assert TB.main(base + ["--out_dir", str(o2), "--pairs", "random:motive"]) == 0
    old = sorted(f.name for f in o1.iterdir())
    assert sorted(f.name for f in o2.iterdir()) == sorted(old + ["seed_table.json", "seed_table.md", "compare_random_vs_motive.json", "compare_random_vs_motive.md"])
    assert all((o1 / f).read_bytes() == (o2 / f).read_bytes() for f in old)                  # 옛 출력은 byte 까지 같음
    st = json.load(open(o2 / "seed_table.json"))
    assert st["arms"]["random"]["per_seed"]["2"]["vp2_pc4"] == 0.5 and st["arms"]["random"]["mean"]["vp2_pc4"] == 0.75
    assert st["pair_diff"]["random:motive"]["0"]["vp2_pc4"] == pytest.approx(1 - 4 / 6)
    c = json.load(open(o2 / "compare_random_vs_motive.json"))["metrics"]["vp2_pc4"]
    mr = np.array([[1] * 6, [1] * 3 + [0] * 3], float); mm = np.array([[0, 1, 0, 1, 1, 1], [0] * 6], float)
    assert c["ci95"] == TB.boot2(mr, mm, 1000, 0) and c["ci_method"] == "seed×video bootstrap" and c["p"] == AE.sign_p(list(mr.mean(0) - mm.mean(0)))
    o3 = tmp_path / "note"
    assert TB.main(base + ["--out_dir", str(o3), "--note", "SEL_SEED=0"]) == 0
    assert (o3 / "table.md").read_text() == (o1 / "table.md").read_text() + "SEL_SEED=0\n"
    for bad in (["--pairs", "random:nope"], ["--seed_ids", "motive=0,2"], ["--pairs", "random:random"]):
        with pytest.raises(SystemExit):
            TB.main(base + ["--out_dir", str(tmp_path / "x")] + bad)


def test_seed_ids_required_and_equal(tmp_path):
    b, m = make(tmp_path)
    m1 = arm(tmp_path, "motive", [(3, 2)] * 6, [(0.6, 0.7)] * 6, [0] * 6, tag="s1")
    r = [arm(tmp_path, "random", [(4, 5)] * 6, [(0.6, 0.6)] * 6, [0] * 6, tag=t) for t in ("s0", "s1")]
    base = sum((["--arm", x] for x in (b, m, m1, *r)), []) + ["--n_boot", "1000", "--out_dir", str(tmp_path / "t")]
    I = lambda x, y: ["--seed_ids", f"motive={x}", "--seed_ids", f"random={y}"]
    for bad in ([], I("0,1", "1,0"), I("0,1", "0,2"), I("0,0", "0,0"), I("0", "0,1"), ["--seed_ids", "motive=0,1"]):
        with pytest.raises(SystemExit, match="seed"):
            TB.main(base + bad)
    assert TB.main(base + I("0,1", "0,1")) == 0
    md = (tmp_path / "t" / "table.md").read_text()
    assert "seed × 영상 2 단계 bootstrap 95% CI" in md and "영상 단위 bootstrap 95% CI" not in md
    with pytest.raises(SystemExit, match="seed"):                          # --pairs 는 seed 수가 달라도 멈춤
        TB.main(sum((["--arm", x] for x in (b, m, m1, r[0])), []) + ["--n_boot", "1000", "--out_dir", str(tmp_path / "u"), "--pairs", "random:motive"] + I("0,1", "0"))


def test_names_min_boot_and_single_seed_words(tmp_path):
    b, m = make(tmp_path)
    for bad in ("../x", "a/b", "1a", "a b", "a\n"):
        with pytest.raises(SystemExit, match="arm 이름"):
            TB.parse_arm(bad + "=vp2:/a.csv")
    argv = ["--arm", b, "--arm", m, "--out_dir", str(tmp_path / "t"), "--n_boot", "999"]
    with pytest.raises(SystemExit, match="1000"):
        TB.main(argv)
    assert TB.main(argv + ["--verdict", "0"]) == 0 and "영상 단위 bootstrap 95% CI" in (tmp_path / "t" / "table.md").read_text()
    with pytest.raises(SystemExit, match="밖"):
        TB.write("/nonexistent_out/x.md", "x")


def test_ftwin_rows_appended_old_rows_identical(tmp_path):
    b, m = make(tmp_path)
    lo, hi = [(3, 2)] * 6, [(5, 5)] * 6                                              # 새 arm 이 더 높아도 기존 행의 최고 표시가 바뀌지 않아야 함
    old = [b, m] + [arm(tmp_path, n, lo, [(0.6, 0.6)] * 6, [0] * 6) for n in ("random", "vjepa_feat", "wmreward", "voe_surprise")]
    new = [arm(tmp_path, n, hi, [(0.9, 0.9)] * 6, [1] * 6) for n in ("voe_ftwin", "wmreward_ftwin", "vjepa_feat_ftwin")]
    go = lambda arms, o, x=(): TB.main(sum((["--arm", z] for z in arms), []) + ["--n_boot", "1000", "--out_dir", str(tmp_path / o)] + list(x))
    cmp = "voe_surprise:motive,voe_surprise:wmreward,voe_surprise:vjepa_feat"
    add = "voe_surprise:voe_ftwin,wmreward:wmreward_ftwin,vjepa_feat:vjepa_feat_ftwin,voe_ftwin:motive,voe_ftwin:random,wmreward_ftwin:random"
    assert go(old, "o9", ["--compare", cmp]) == 0 and go(new + old, "o12", ["--compare", cmp + "," + add]) == 0
    rd = lambda o, f: (tmp_path / o / f).read_text()
    for f in ("table.md", "aux_table.md"):
        a, c = ([l for l in rd(o, f).splitlines() if l.startswith("|")] for o in ("o9", "o12"))
        assert c[:len(a)] == a and [l.split(" |")[0] for l in c[len(a):]] == ["| VoE (FT 구간)", "| WMReward (FT 구간)", "| V-JEPA feat (FT 구간)"]
    ja, jc = (json.loads(rd(o, "table.json")) for o in ("o9", "o12"))
    assert ja["best"] == jc["best"] and all(jc["arms"][n] == r for n, r in ja["arms"].items())
    for f in [f.name for f in (tmp_path / "o9").iterdir() if f.name.startswith("compare_")]:
        assert rd("o9", f) == rd("o12", f)                                            # 기존 짝 판정 파일도 byte 동일
    for p in add.split(","):
        x, y = p.split(":"); assert (tmp_path / "o12" / f"compare_{x}_vs_{y}.md").exists()
    ca, cc = (json.loads(rd(o, "compare.json")) for o in ("o9", "o12"))
    assert cc["criteria"][:len(ca["criteria"])] == ca["criteria"] and len(cc["criteria"]) == len(ca["criteria"]) + 6 and ca["combined"] == cc["combined"]
    assert "(FT 구간) 행" in rd("o12", "table.md") and "(FT 구간)" not in rd("o9", "table.md")


def test_expect_n(tmp_path):
    b, m = make(tmp_path); argv = ["--arm", b, "--arm", m, "--n_boot", "1000"]
    assert TB.main(argv + ["--out_dir", str(tmp_path / "a")]) == 0 and TB.main(argv + ["--out_dir", str(tmp_path / "b"), "--expect_n", "6"]) == 0
    assert all((tmp_path / "b" / f.name).read_bytes() == f.read_bytes() for f in (tmp_path / "a").iterdir())
    with pytest.raises(SystemExit, match="expect_n 50"):
        TB.main(argv + ["--out_dir", str(tmp_path / "c"), "--expect_n", "50"])
    assert not (tmp_path / "c").exists()
