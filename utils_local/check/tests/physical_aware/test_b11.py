"""B11 (VJS 짝 판정 타당성) CPU 시험: prompt 고르기, 짝 방향·동점·이항, top-vs-bottom, u_mag 맞춤, 판정 경계, VideoPhy-2 0 = 결측,
위반 frame index, 위반 영상 만들기 (이어 하기·조건 다름), part1/part2/report 끝까지."""
import csv, json, os, sys

import numpy as np
import pytest

IDEA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, IDEA)

from utils_local.physical_aware import b11_pairs as P  # noqa: E402
from utils_local.physical_aware import b11_violate as Vi  # noqa: E402


def test_select_prompts_even_and_ids():
    lines = [f"prompt {i}" for i in range(344)] + ["", "# c"]
    sel = P.select_prompts(lines, 20)
    assert len(sel) == 20 and sel[0] == ("vp000", "prompt 0", 0)
    assert [s[2] for s in sel] == sorted({int(round(i * 344 / 20)) for i in range(20)})
    assert len({s[0] for s in sel}) == 20
    with pytest.raises(ValueError):
        P.select_prompts(lines, 400)


def _vids(vals):
    """vals: {pid: [(vjs, pc, umag), …]}"""
    out = []
    for pid, g in vals.items():
        for k, (v, p, u) in enumerate(g):
            out.append({"stem": f"{pid}_s{k}", "prompt_id": pid, "vjs": v, "vp_pc": p, "u_mag": u})
    return out


def test_pairs_agreement_ties_and_sign():
    v = _vids({"a": [(1, .1, 1), (2, .2, 1.1), (3, .3, 5)], "b": [(1, .5, 1), (2, .4, 2)]})
    pairs = P.build_pairs(v, "vp_pc")
    assert len(pairs) == 3 + 1
    ag = P.agreement(pairs)
    assert ag["n_valid"] == 4 and ag["agree"] == 3 and ag["rate"] == .75
    # 동점: PC 같음 → 유효 짝에서 빠지고 n_tie_eval
    v2 = _vids({"a": [(1, .1, 1), (2, .1, 1)]})
    ag2 = P.agreement(P.build_pairs(v2, "vp_pc"))
    assert ag2["n_valid"] == 0 and ag2["n_tie_eval"] == 1 and ag2["rate"] is None
    # vjs_sign −1 이면 방향 반대
    assert P.agreement(P.build_pairs(v, "vp_pc", vjs_sign=-1))["agree"] == 1
    # 결측 영상은 짝에서 빠짐
    v3 = _vids({"a": [(1, .1, 1), (None, .2, 1), (3, None, 1)]})
    assert P.build_pairs(v3, "vp_pc") == []


def test_top_bottom_and_umag_matched():
    v = _vids({"a": [(1, .1, 1), (5, .9, 1), (3, .95, 9)], "b": [(1, .5, 1), (2, .4, 1)], "c": [(1, .3, 1), (2, .3, 1)]})
    tb = P.top_bottom(v, "vp_pc")
    assert tb["n_prompts"] == 3 and tb["n_valid"] == 2 and tb["agree"] == 1 and tb["n_tie_eval"] == 1
    um = P.umag_matched(P.build_pairs(v, "vp_pc"))
    assert um["threshold"] is not None and um["n_valid"] <= um["n_candidates"]


def test_kendall_and_permutation():
    rng = np.random.default_rng(0)
    g = {f"p{i}": [(x, x + 0.01 * rng.normal(), 1) for x in rng.normal(size=4)] for i in range(10)}
    v = _vids(g)
    k = P.kendall_by_prompt(v, "vp_pc")
    assert k["n_prompts"] == 10 and k["mean"] > 0.5
    pp = P.permutation_p(v, "vp_pc", n_perm=500)
    assert pp["perm_p_greater"] < 0.01


def _res(k, n, tb_k, tb_n):
    return {"all": {"n_valid": n, "agree": k, "rate": k / n if n else None, "binom_p": P.binom_p(k, n)},
            "top_bottom": {"n_valid": tb_n, "agree": tb_k, "rate": tb_k / tb_n if tb_n else None}}


def test_verdict_rules():
    assert P.verdict(_res(20, 29, 15, 20))[0] == "판단 불가"
    assert P.verdict(_res(80, 120, 13, 20))[0] == "예"
    assert P.verdict(_res(80, 120, 11, 20))[0] == "아니오"      # top-bottom 55 %
    assert P.verdict(_res(19, 30, 15, 20))[0] == "아니오"       # 63 % 이지만 p ≥ 0.05
    assert P.verdict(_res(70, 120, 15, 20))[0] == "아니오"      # 58 %


def test_videophy2_zero_is_missing(tmp_path):
    f = tmp_path / "v.csv"
    f.write_text("video,caption,sa,pc\nx_s0.mp4,c,3.0,0.0\ny_s0.mp4,c,nan,4\n")
    d = P.read_videophy(str(f), zero_missing=True)
    assert d["x_s0"] == {"sa": 3.0, "pc": None} and d["y_s0"] == {"sa": None, "pc": 4.0}
    assert P.read_videophy(str(f))["x_s0"]["pc"] == 0.0


def test_frame_index_frac_bounds():
    for kind in ("freeze", "teleport"):
        assert len(Vi.frame_index(kind, 17, 0.99)) == 17 and len(Vi.frame_index(kind, 2, 0.5)) == 2
    with pytest.raises(ValueError):
        Vi.frame_index("reverse", 1, 0.3)


@pytest.mark.parametrize("kind", ["reverse", "freeze", "teleport", "identity"])
@pytest.mark.parametrize("T", [17, 97])
def test_frame_index(kind, T):
    idx = Vi.frame_index(kind, T, 1 / 3)
    assert len(idx) == T
    k = round(T / 3); a = (T - k) // 2
    if kind == "reverse":
        assert idx == list(range(T))[::-1]
    if kind == "freeze":
        assert idx[a:a + k + 1] == [a] * (k + 1) and np.all(np.diff(idx) >= 0) and idx[-1] == T - 1 - k
    if kind == "teleport":
        assert idx[a - 1] == a - 1 and idx[a] == a + k and idx[-k:] == [T - 1] * k


def test_vanish_keeps_box_when_object_stops():
    T, H, W = 13, 48, 96
    fr = np.zeros((T, H, W, 3), np.uint8) + 60
    for t in range(T):          # 오른쪽으로 움직이다 t=8 부터 멈춤
        x = 4 + 6 * min(t, 8)
        fr[t, 10:22, x:x + 12] = 230
    out, meta = Vi.vanish(fr)
    assert out[T // 2:, 10:22].max() < 150      # 멈춘 뒤에도 다시 나타나지 않음


def _toy_mp4(path, T=9, H=48, W=64, seed=0):
    rng = np.random.default_rng(seed)
    fr = np.zeros((T, H, W, 3), np.uint8) + 60
    for t in range(T):  # 움직이는 밝은 사각형
        fr[t, 10:22, 4 + 5 * t:16 + 5 * t] = 230
    fr += rng.integers(0, 5, fr.shape, dtype=np.uint8)
    Vi.write_mp4(path, fr, 8)
    return fr


def test_violate_make_resume_and_conf(tmp_path):
    src = tmp_path / "gen"; (src / "videos").mkdir(parents=True)
    rows = []
    for p in range(3):
        for s in range(2):
            _toy_mp4(str(src / "videos" / f"p{p}_s{s}.mp4"), seed=p * 10 + s)
            rows.append([f"videos/p{p}_s{s}.mp4", f"p{p}", s, f"prompt {p}"])
    lst = src / "list.csv"
    with open(lst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"]); w.writerows(rows)
    res, rec = tmp_path / "results", tmp_path / "record"
    args = ["--list", str(lst), "--src_root", str(src), "--n_src", "2", "--types", "reverse,freeze,teleport,vanish",
            "--results_dir", str(res), "--record_dir", str(rec), "--batch_size", "1"]
    Vi.main(args)
    srcs = list(csv.DictReader(open(rec / "viol_src.csv")))
    assert [r["video"] for r in srcs] == ["videos/p0_s0.mp4", "videos/p2_s0.mp4"]
    fr, _ = Vi.read_all(str(src / "videos" / "p0_s0.mp4"))
    rv, _ = Vi.read_all(str(res / "reverse" / "p0_s0.mp4"))
    assert np.abs(rv.astype(int) - fr[::-1]).max() <= 3            # 거의 무손실
    van, _ = Vi.read_all(str(res / "vanish" / "p0_s0.mp4"))
    T = fr.shape[0]; t0 = T // 2
    assert np.abs(van[:t0].astype(int) - fr[:t0]).max() <= 3            # t0 앞은 그대로
    assert fr[t0:, 10:22].max() > 200 and van[t0:, 10:22].max() < 150    # t0 부터 밝은 사각형 (물체) 이 모든 frame 에서 사라짐
    caps = list(csv.DictReader(open(rec / "teleport" / "captions.csv")))
    assert caps[0] == {"video": "p0_s0.mp4", "caption": "prompt 0"}
    # 이어 하기: 지운 하나만 다시
    m = {t: os.path.getmtime(res / t / "p2_s0.mp4") for t in ("reverse", "freeze")}
    os.remove(res / "freeze" / "p0_s0.mp4")
    Vi.main(args)
    assert (res / "freeze" / "p0_s0.mp4").exists() and os.path.getmtime(res / "reverse" / "p2_s0.mp4") == m["reverse"]
    # conf 없이 results 에 mp4 가 있으면 멈춤
    with pytest.raises(SystemExit) as e:
        Vi.main(args[:-3] + [str(tmp_path / "record2")] + args[-2:])
    assert e.value.code == 2
    log = list(csv.DictReader(open(rec / "viol_log.csv")))
    assert len(log) == 2 * 4 + 1
    # 조건 다름 → exit 2
    with pytest.raises(SystemExit) as e:
        Vi.main(args[:-6] + ["--frac", "0.25"] + args[-6:])
    assert e.value.code == 2


def test_part1_part2_report_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    gen = tmp_path / "gen"; gen.mkdir(); ev = tmp_path / "eval"; rec = tmp_path / "record"
    rows, vj, vp, vp2, met = [], [], [], [], []
    for p in range(12):
        for s in range(4):
            st = f"vp{p:03d}_s{s}"; x = rng.normal()
            rows.append([f"videos/{st}.mp4", f"vp{p:03d}", s, "c"])
            vj.append({"id": f"videos/{st}.mp4", "score": x * 100})
            vp.append([f"{st}.mp4", "c", 0.5, 1 / (1 + np.exp(-(x + 0.3 * rng.normal())))])
            vp2.append([f"{st}.mp4", "c", 3, int(rng.integers(0, 6))])
            met.append({"id": f"videos/{st}.mp4", "u_mag": float(abs(rng.normal()))})
    with open(gen / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"]); w.writerows(rows)
    (rec / "orig" / "vjs").mkdir(parents=True); (ev / "orig").mkdir(parents=True)
    with open(rec / "orig" / "vjs" / "scores.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in vj) + "\n{\"id\": \"broken")
    for name, data in (("videophy", vp), ("videophy2", vp2)):
        with open(ev / "orig" / f"{name}_per_video.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"]); w.writerows(data)
    with open(ev / "orig" / "metrics.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in met) + "\n")
    P.main(["part1", "--list", str(gen / "list.csv"), "--vjs", str(rec / "orig" / "vjs"), "--videophy", str(ev / "orig" / "videophy_per_video.csv"),
            "--videophy2", str(ev / "orig" / "videophy2_per_video.csv"), "--metrics", str(ev / "orig" / "metrics.jsonl"), "--out_dir", str(ev), "--n_perm", "200"])
    p1 = json.load(open(ev / "B11_part1.json"))
    a = p1["evaluators"]["videophy_pc"]["all"]
    assert a["n_pairs"] == 72 and a["n_valid"] == 72 and a["rate"] > 0.6
    assert p1["n_missing"]["vp2_pc"] == sum(r[3] == 0 for r in vp2)
    # Part 2: 원본보다 낮은 VJS
    for t in ("reverse", "freeze"):
        (rec / t / "vjs").mkdir(parents=True); (ev / t).mkdir(parents=True)
        with open(rec / t / "vjs" / "scores.jsonl", "w") as f:
            for r in vj[:5]:
                f.write(json.dumps({"id": os.path.basename(r["id"]), "score": r["score"] - (1 if t == "reverse" else -1)}) + "\n")
        with open(ev / t / "videophy_per_video.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"]); w.writerows([[r[0], "c", .5, 0.0] for r in vp[:5]])
    P.main(["part2", "--orig_vjs", str(rec / "orig" / "vjs"), "--orig_videophy", str(ev / "orig" / "videophy_per_video.csv"), "--types", "reverse,freeze",
            "--record_dir", str(rec), "--eval_dir", str(ev), "--out_dir", str(ev)])
    p2 = json.load(open(ev / "B11_part2.json"))
    assert p2["types"]["reverse"]["vjs"]["n_orig_higher"] == 5 and p2["types"]["freeze"]["vjs"]["n_orig_higher"] == 0
    out = P.main(["report", "--eval_dir", str(ev), "--min_pairs", "30"])
    assert out["verdict"]["verdict"] in ("예", "아니오")
    assert (ev / "B11_table.csv").exists() and (ev / "B11.png").exists()
    assert P.main(["report", "--eval_dir", str(ev), "--min_pairs", "100"])["verdict"]["verdict"] == "판단 불가"
