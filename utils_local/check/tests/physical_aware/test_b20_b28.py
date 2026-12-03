"""B20·B21·B24·B26·B28 (261124 meeting TODO): 순위·상관·BoN 선택·저VRAM arm·triplet DB·경로·shell DRY_RUN (CPU, 가중치 없이)."""
import csv
import json
import os
import subprocess

import pytest

from utils_local.physical_aware import b20_rank as R20
from utils_local.physical_aware import b21_corr as R21
from utils_local.physical_aware import b24_bon as R24
from utils_local.physical_aware import b26_lowvram as R26
from utils_local.physical_aware import b28_triplets as R28
from utils_local.physical_aware import wmreward_bon as W

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def _w(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def _b20_fixture(tmp, n_seeds=6, vjs=None, pc=None, umag=None):
    """gen list.csv (2 prompt × n_seeds) + measure scores.jsonl + videophy per_video + b5 metrics."""
    vjs = vjs or (lambda p, s: (10 if p == "p00" else 20) + s)
    rows = [[f"../results/videophy/v{p}_s{s}.mp4", p, s, f"prompt {p}"] for p in ("p00", "p01") for s in range(n_seeds)]
    _w(str(tmp / "gen" / "list.csv"), ["video", "prompt_id", "seed", "prompt"], rows)
    os.makedirs(tmp / "results" / "videophy", exist_ok=True)
    for v, _, _, _ in rows:
        (tmp / "gen" / v).write_bytes(f"video {v}".encode())
    os.makedirs(tmp / "vjs", exist_ok=True)
    assert R20.main(["fp", "--list", str(tmp / "gen" / "list.csv"), "--vjs", str(tmp / "vjs")]) == 0      # measure 전에 지문
    with open(tmp / "vjs" / "scores.jsonl", "w") as f:
        for _, p, s, _ in rows:
            f.write(json.dumps({"id": f"v{p}_s{s}", "score": float(vjs(p, s))}) + "\n")
    pc = pc or (lambda p, s: s / 10)
    _w(str(tmp / "vp" / "videophy_per_video.csv"), ["video", "caption", "sa", "pc"],
       [[f"v{p}_s{s}.mp4", "c", 0.5, pc(p, s)] for _, p, s, _ in rows])
    umag = umag or (lambda p, s: 1.0)
    with open(tmp / "metrics.jsonl", "w") as f:
        for _, p, s, _ in rows:
            f.write(json.dumps({"id": f"v{p}_s{s}", "u_mag": umag(p, s)}) + "\n")
    return rows


# ---------------------------------------------------------------- B20
def test_b20_rank_top_bottom(tmp_path):
    _b20_fixture(tmp_path)
    assert R20.main(["rank", "--list", str(tmp_path / "gen" / "list.csv"), "--vjs", str(tmp_path / "vjs"), "--out_dir", str(tmp_path / "ev"), "--k", "2"]) == 0
    r = list(csv.DictReader(open(tmp_path / "ev" / "b20_ranks.csv")))
    top = [x for x in r if x["group"] == "top" and x["prompt_id"] == "p00"]
    bot = [x for x in r if x["group"] == "bottom" and x["prompt_id"] == "p00"]
    assert sorted(int(x["seed"]) for x in top) == [4, 5] and sorted(int(x["seed"]) for x in bot) == [0, 1]
    assert len(list(csv.DictReader(open(tmp_path / "ev" / "b20_top.csv")))) == 4
    s = json.load(open(tmp_path / "ev" / "b20_summary.json"))
    assert s["n_videos"] == 12 and s["per_prompt"]["p00"]["top_minus_bottom"] == pytest.approx(4.0)


def test_b20_rank_missing_vjs_writes_nothing(tmp_path):
    _b20_fixture(tmp_path)
    lines = open(tmp_path / "vjs" / "scores.jsonl").read().splitlines()
    open(tmp_path / "vjs" / "scores.jsonl", "w").write("\n".join(lines[:-1]) + "\n")
    assert R20.main(["rank", "--list", str(tmp_path / "gen" / "list.csv"), "--vjs", str(tmp_path / "vjs"), "--out_dir", str(tmp_path / "ev"), "--k", "2"]) == 3
    assert not (tmp_path / "ev" / "b20_ranks.csv").exists()


def test_b20_rank_k_too_big(tmp_path):
    _b20_fixture(tmp_path, n_seeds=3)
    with pytest.raises(SystemExit):
        R20.main(["rank", "--list", str(tmp_path / "gen" / "list.csv"), "--vjs", str(tmp_path / "vjs"), "--out_dir", str(tmp_path / "ev"), "--k", "2"])


def test_b20_rank_sign_and_tie_order():
    items = [("a", "p", 0, ""), ("b", "p", 1, ""), ("c", "p", 2, ""), ("d", "p", 3, "")]
    rows, _ = R20.rank_rows(items, {"a": 1.0, "b": 1.0, "c": 3.0, "d": 0.0}, 1, sign=-1)
    assert [r["video"] for r in rows] == ["d", "a", "b", "c"]        # sign −1 = 작을수록 위, 동점은 seed 순


# ---------------------------------------------------------------- B21
def _b21(tmp, judge=0, wm=True):
    R20.main(["rank", "--list", str(tmp / "gen" / "list.csv"), "--vjs", str(tmp / "vjs"), "--out_dir", str(tmp / "ev"), "--k", "2"])
    assert R21.main(["cands", "--list", str(tmp / "gen" / "list.csv"), "--out", str(tmp / "wm" / "candidates.csv")]) == 0
    c = list(csv.DictReader(open(tmp / "wm" / "candidates.csv")))
    assert all(r["cand_k"] == "0" and r["slot_seed"] == r["cand_seed"] for r in c)
    if wm:
        with open(tmp / "wm" / "scores.jsonl", "w") as f:
            for r in c:     # surprise 가 VJS 와 반대 (reward = −surprise 가 VJS 와 같은 순서)
                s = int(r["slot_seed"]); f.write(json.dumps({"cand_video": r["cand_video"], "surprise": 1.0 - s / 10}) + "\n")
    args = ["corr", "--ranks", str(tmp / "ev" / "b20_ranks.csv"), "--list", str(tmp / "gen" / "list.csv"),
            "--videophy", str(tmp / "vp" / "videophy_per_video.csv"), "--out_dir", str(tmp / "corr"), "--n_perm", "200", "--judge", str(judge),
            "--min_prompts", "2"]
    if wm:
        args += ["--wmreward", str(tmp / "wm" / "scores.jsonl")]
    return R21.main(args)


def test_b21_corr_perfect_and_no_judge(tmp_path):
    _b20_fixture(tmp_path)
    assert _b21(tmp_path) == 0
    r = json.load(open(tmp_path / "corr" / "b21_corr.json"))
    pc = r["evaluators"]["videophy_pc"]
    assert pc["rho_within_mean"] == pytest.approx(1.0) and pc["top_bottom"]["diff"] > 0
    assert r["evaluators"]["wmreward"]["rho_within_mean"] == pytest.approx(1.0)
    assert r["verdict"]["verdict"] == "판정 안 함"
    v = list(csv.DictReader(open(tmp_path / "corr" / "b21_videos.csv")))
    assert len(v) == 12 and v[0]["wmreward"] != ""


def test_b21_judge_yes_and_no(tmp_path):
    _b20_fixture(tmp_path, n_seeds=8)
    assert _b21(tmp_path, judge=1) == 0
    assert json.load(open(tmp_path / "corr" / "b21_corr.json"))["verdict"]["verdict"] == "예"
    t2 = tmp_path / "neg"; os.makedirs(t2)
    _b20_fixture(t2, n_seeds=8, pc=lambda p, s: 1 - s / 10)
    assert _b21(t2, judge=1) == 0
    assert json.load(open(t2 / "corr" / "b21_corr.json"))["verdict"]["verdict"] == "아니오"


def test_b21_missing_pc_stops(tmp_path):
    _b20_fixture(tmp_path)
    rows = list(csv.reader(open(tmp_path / "vp" / "videophy_per_video.csv")))
    _w(str(tmp_path / "vp" / "videophy_per_video.csv"), rows[0], rows[1:-1])
    assert _b21(tmp_path) == 3 and not (tmp_path / "corr" / "b21_corr.json").exists()


# ---------------------------------------------------------------- B24
def _b24_fixture(tmp, surprise, vjs):
    from utils_local.jepa_reward.wan import file_fp
    prompts = tmp / "p.txt"; prompts.write_text("ball falls\nwater pours\n")
    cands = tmp / "pool" / "candidates.csv"
    W.main(["plan", "--prompts", str(prompts), "--limit_prompts", "2", "--n_seeds", "2", "--seed0", "0", "--n_cand", "3",
            "--seed_stride", "1000", "--out", str(cands)])
    rows = list(csv.DictReader(open(cands)))
    root = tmp / "pool" / "cand"
    for k in range(3):
        os.makedirs(root / f"c{k}" / "videos", exist_ok=True)
    os.makedirs(tmp / "pool" / "vjs", exist_ok=True)
    for r in rows:
        (root / r["cand_video"]).write_bytes(f"video {r['cand_video']}".encode())
    assert R24.main(["cand_list", "--cands", str(cands), "--cand_root", str(root), "--vjs", str(tmp / "pool" / "vjs"),
                     "--out", str(tmp / "pool" / "cand_list.csv")]) == 0                      # VJS 측정 전에 지문
    with open(tmp / "pool" / "wm.jsonl", "w") as f, open(tmp / "pool" / "vjs" / "scores.jsonl", "w") as g:
        for r in rows:
            p = root / r["cand_video"]; k = int(r["cand_k"])
            f.write(json.dumps({"cand_video": r["cand_video"], "surprise": surprise[k], "video_fp": file_fp(str(p))}) + "\n")
            g.write(json.dumps({"id": os.path.basename(r["cand_video"])[:-4], "score": vjs[k]}) + "\n")
    return cands, root


def _sel(tmp, rule, cands, root):
    d = tmp / rule
    return R24.main(["select", "--rule", rule, "--cands", str(cands), "--cand_root", str(root), "--wm_scores", str(tmp / "pool" / "wm.jsonl"),
                     "--vjs", str(tmp / "pool" / "vjs"), "--gen_out", str(d / "rec" / "gen"), "--results", str(d / "results"),
                     "--captions", str(d / "rec" / "captions.csv"), "--selection", str(d / "rec" / "selection.csv")])


def test_b24_three_rules_pick_from_same_pool(tmp_path):
    from utils_local.common.video_out import video_id
    cands, root = _b24_fixture(tmp_path, surprise=[0.5, 0.3, 0.4], vjs=[1.0, 2.0, 3.0])
    for rule, k in (("base", 0), ("wmreward", 1), ("vjs", 2)):
        assert _sel(tmp_path, rule, cands, root) == 0
        sel = list(csv.DictReader(open(tmp_path / rule / "rec" / "selection.csv")))
        assert len(sel) == 4 and all(int(r["chosen_k"]) == k for r in sel)
        name = video_id("ball falls", 0) + ".mp4"
        assert (tmp_path / rule / "results" / name).read_bytes() == f"video c{k}/videos/p00_s{k * 1000}.mp4".encode()
        lst = list(csv.DictReader(open(tmp_path / rule / "rec" / "gen" / "list.csv")))
        assert all(os.path.isfile(os.path.join(tmp_path / rule / "rec" / "gen", r["video"])) for r in lst)
        assert _sel(tmp_path, rule, cands, root) == 0                # 다시 돌려도 같음 (이어 하기)
    assert json.load(open(tmp_path / "vjs" / "rec" / "selection.json"))["wm_vjs_same_choice"] == 0.0


def test_b24_missing_score_stops(tmp_path):
    cands, root = _b24_fixture(tmp_path, surprise=[0.5, 0.3, 0.4], vjs=[1.0, 2.0, 3.0])
    lines = open(tmp_path / "pool" / "vjs" / "scores.jsonl").read().splitlines()
    open(tmp_path / "pool" / "vjs" / "scores.jsonl", "w").write("\n".join(lines[1:]) + "\n")
    with pytest.raises(SystemExit):
        _sel(tmp_path, "vjs", cands, root)


def test_b24_selection_change_refuses_overwrite(tmp_path):
    cands, root = _b24_fixture(tmp_path, surprise=[0.5, 0.3, 0.4], vjs=[1.0, 2.0, 3.0])
    assert _sel(tmp_path, "vjs", cands, root) == 0
    _b24_fixture(tmp_path, surprise=[0.5, 0.3, 0.4], vjs=[3.0, 2.0, 1.0])    # 점수가 바뀌어 다른 후보를 고름
    with pytest.raises(SystemExit):
        _sel(tmp_path, "vjs", cands, root)


def test_b24_table(tmp_path):
    cands, root = _b24_fixture(tmp_path, surprise=[0.5, 0.3, 0.4], vjs=[1.0, 2.0, 3.0])
    args = []
    for rule, pc in (("base", 0.2), ("wmreward", 0.5), ("vjs", 0.8)):
        _sel(tmp_path, rule, cands, root)
        sel = list(csv.DictReader(open(tmp_path / rule / "rec" / "selection.csv")))
        vp = tmp_path / rule / "vp.csv"
        _w(str(vp), ["video", "caption", "sa", "pc"], [[r["video"], "c", 0.9, pc] for r in sel])
        args += ["--arm", f"{rule}={tmp_path / rule / 'rec' / 'selection.csv'},{vp}"]
    assert R24.main(["table", *args, "--out_dir", str(tmp_path / "tab")]) == 0
    t = json.load(open(tmp_path / "tab" / "b24_table.json"))["arms"]
    assert t["base"]["pc"] == 0.0 and t["vjs"]["pc"] == 1.0                     # 공식 집계 = 점수 ≥ 0.5 비율
    assert t["vjs"]["pc_minus_base"] == pytest.approx(1.0) and t["vjs"]["pc_raw_minus_base"] == pytest.approx(0.6)
    assert t["vjs"]["pc_win_tie_loss_vs_base"] == [4, 0, 0] and t["vjs"]["sa_minus_base"] == 0.0
    assert t["wmreward"]["surprise"] == pytest.approx(0.3)


# ---------------------------------------------------------------- B26
def test_b26_arm_parse_and_resize():
    import torch
    assert R26.parse_arm("lv_bf16_r256_c8") == {"dtype": "bf16", "res": 256, "chunk": 8}
    for bad in ("lv_fp16_r256_c8", "lv_bf16_r250_c8", "js_k3_p2_q2_fd1e-4", "lv_bf16_r256_c0"):
        with pytest.raises(ValueError):
            R26.parse_arm(bad)
    x = torch.randn(1, 2, 3, 32, 32)
    assert R26.resize(x, 16).shape == (1, 2, 3, 16, 16) and R26.resize(x, 32) is x


def test_b26_verdict_rules():
    ev = {"complete": True, "b_pass": True, "pair_direction_agreement": 0.85}
    ok = {"n_timed": 5, "vram_ratio": 0.4, "time_ratio": 0.3}
    assert R26.arm_verdict(ev, ok)[0] == "예"
    assert R26.arm_verdict(ev, {**ok, "vram_ratio": 0.6})[0] == "아니오"
    assert R26.arm_verdict({**ev, "b_pass": False}, ok)[0] == "아니오"
    assert R26.arm_verdict({**ev, "complete": False}, ok)[0] == "판단 불가"


def test_b26_report_end_to_end(tmp_path):
    # B7 꼴: 1 scene 2 짝 = video 4 개, 정확·arm 점수와 timing
    vids = ["v0", "v1", "v2", "v3"]
    _w(str(tmp_path / "list.csv"), ["video", "scene", "pair", "label", "condition", "difficulty"],
       [["v0", "s0", "0", "1", "c", "d"], ["v1", "s0", "0", "0", "c", "d"], ["v2", "s0", "1", "1", "c", "d"], ["v3", "s0", "1", "0", "c", "d"]])
    ex = {"v0": 3.0, "v1": 1.0, "v2": 2.0, "v3": 4.0}
    with open(tmp_path / "exact.jsonl", "w") as f:  # noqa
        for v in vids:
            f.write(json.dumps({"id": v, "score": ex[v]}) + "\n")
    from utils_local.jepa_score import videos
    from utils_local.jepa_score import vjepa2_score as V
    from utils_local.jepa_score.measure import model_fingerprint
    pre = f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}"
    mk = tmp_path / "vjepa2-vitl-fpc64-256"; os.makedirs(mk); dr = tmp_path / "ip2"; os.makedirs(dr)
    json.dump({"model": "vjepa2-vitl-fpc64-256", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "transform": "none", "transform_seed": 0,
               "eps": 1e-6, "preprocess": pre}, open(tmp_path / "cond.json", "w"))
    json.dump({"data_root": str(dr), "model_key": str(mk)}, open(tmp_path / "args.json", "w"))      # B7 정확의 출처 (exact 와 같은 폴더)
    _w(str(tmp_path / "ext.csv"), ["id", "batch_size", "total_s", "peak_vram_mib", "device", "gpu"], [[v, 1, 50.0, 5000, "cuda", "g"] for v in vids])
    arm = "lv_bf16_r256_c8"; d = tmp_path / "rec" / arm; os.makedirs(d)
    with open(d / "scores.jsonl", "w") as f:
        for v in vids:
            f.write(json.dumps({"id": v, "score": ex[v] * 2 + 1}) + "\n")
    _w(str(d / "timing.csv"), ["id", "batch_size", "total_s", "peak_vram_mib", "device", "gpu"], [[v, 1, 10.0, 2000, "cuda", "g"] for v in vids])
    from utils_local.physical_aware.b10_approx import list_sha
    from utils_local.jepa_score.measure import read_list
    cond = {"model": "vjepa2-vitl-fpc64-256", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "eps": 1e-6, "transform": "none",
            "list_sha": list_sha(read_list(str(tmp_path / "list.csv"))), "arm": arm, "batch_size": 1, "preprocess": pre,
            "model_fingerprint": model_fingerprint(str(mk)), "data_root": str(dr)}
    args = ["report", "--list", str(tmp_path / "list.csv"), "--exact", str(tmp_path / "exact.jsonl"), "--exact_cond", str(tmp_path / "cond.json"),
            "--exact_timing", str(tmp_path / "ext.csv"), "--record_dir", str(tmp_path / "rec"), "--arms", arm, "--eval_dir", str(tmp_path / "ev")]
    assert R26.main(args) == 3                                          # --model_key·--data_root 없음 → 비교 안 함
    args += ["--model_key", str(mk), "--data_root", str(dr)]
    assert R26.main(args) == 3                                          # arm condition.json 없음 → 비교 안 함
    json.dump(cond, open(d / "condition.json", "w"))
    assert R26.main(args + ["--timing_batch", "4", "--check_only", "1"]) == 3   # 정확 timing 에 batch 4 줄 없음
    assert R26.main(args + ["--check_only", "1"]) == 0
    json.dump({**cond, "preprocess": "other"}, open(d / "condition.json", "w"))
    assert R26.main(args) == 3                                          # 전처리가 정확과 다름
    json.dump(cond, open(d / "condition.json", "w"))
    rc = R26.main(args)
    assert rc == 0
    t = json.load(open(tmp_path / "ev" / "B26_table.json"))
    a = t["arms"][arm]
    assert a["pair_direction_agreement"] == pytest.approx(1.0) and a["vram_ratio"] == pytest.approx(0.4) and a["time_ratio"] == pytest.approx(0.2)
    assert t["verdict"] == "예"


# ---------------------------------------------------------------- B28
def test_b28_margin_and_umag_filters(tmp_path):
    # p00: VJS 10..15 (seed 순), u_mag 은 seed 0–2 가 1.0, 3–5 가 2.0 → 다른 묶음 짝은 u_mag 에서 빠짐
    _b20_fixture(tmp_path, umag=lambda p, s: 1.0 if s < 3 else 2.0)
    R20.main(["rank", "--list", str(tmp_path / "gen" / "list.csv"), "--vjs", str(tmp_path / "vjs"), "--out_dir", str(tmp_path / "ev"), "--k", "2"])
    rc = R28.main(["build", "--ranks", str(tmp_path / "ev" / "b20_ranks.csv"), "--list", str(tmp_path / "gen" / "list.csv"),
                   "--metrics", str(tmp_path / "metrics.jsonl"), "--videophy", str(tmp_path / "vp" / "videophy_per_video.csv"),
                   "--db_dir", str(tmp_path / "db"), "--eval_dir", str(tmp_path / "e28"), "--margin_std", "0.7", "--umag_rel", "0.2"])
    assert rc == 0
    s = json.load(open(tmp_path / "e28" / "b28_summary.json"))["stages"]
    assert s["all"]["n_pairs"] == 30                                  # 2 prompt × C(6,2)
    # σ_p = pstdev(0..5) ≈ 1.708 → margin 0.7·σ ≈ 1.196: |Δ| = 1 짝 (5 개/prompt) 은 빠짐 → 10 짝/prompt
    assert s["margin"]["n_pairs"] == 20
    # u_mag 같은 묶음 (0–2 끼리, 3–5 끼리) 이면서 |Δ| ≥ 2: (0,2), (3,5) → prompt 마다 2
    assert s["margin_umag"]["n_pairs"] == 4 and s["margin_umag"]["rate"] == pytest.approx(1.0)
    assert 0 < s["all"]["perm_p"] <= 1 and s["all"]["perm_p"] < 0.05           # PC 가 VJS 와 같은 순서 → prompt 안 순열 p 작음
    db = [json.loads(l) for l in open(tmp_path / "db" / "triplets.jsonl")]
    assert len(db) == 4 and all(t["vjs_chosen"] > t["vjs_rejected"] for t in db)
    assert all(os.path.normpath(t["chosen"]).startswith(os.path.normpath("../results/videophy")) for t in db)


def test_b28_missing_umag_stops(tmp_path):
    _b20_fixture(tmp_path)
    R20.main(["rank", "--list", str(tmp_path / "gen" / "list.csv"), "--vjs", str(tmp_path / "vjs"), "--out_dir", str(tmp_path / "ev"), "--k", "2"])
    open(tmp_path / "metrics.jsonl", "w").write("")
    rc = R28.main(["build", "--ranks", str(tmp_path / "ev" / "b20_ranks.csv"), "--list", str(tmp_path / "gen" / "list.csv"),
                   "--metrics", str(tmp_path / "metrics.jsonl"), "--db_dir", str(tmp_path / "db"), "--eval_dir", str(tmp_path / "e28")])
    assert rc == 3 and not (tmp_path / "db" / "triplets.jsonl").exists()


# ---------------------------------------------------------------- 경로·shell
def test_new_methods_same_in_shell_and_python():
    from utils_local.common import wd_layout as L
    for m in ("vjs_rank", "bon_base", "bon_wmreward", "bon_vjs"):
        assert m in L.NO_TRAIN and L.CODE2METHOD[m] == m
        out = subprocess.run(["bash", "-c", f'source shells/others/_paths.sh && wd_method {m}'], cwd=ROOT, capture_output=True, text=True)
        assert out.stdout.strip() == m, out.stderr


B2X = {"B20": "exp_add/vjs_phy/_gen_rank_stage.sh", "B21": "exp_add/vjs_phy/_rank_corr_stage.sh",   # 2026-11-20 이름 바꾸기
       "B24": "exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon.sh", "B26": "exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh", "B28": "exp_main/phy_aware/vjs/ours/vjs_triplets_agree_pc.sh"}


@pytest.mark.parametrize("mode", ["online", "offline"])
@pytest.mark.parametrize("tid", ["B20", "B21", "B24", "B26", "B28"])
def test_shell_dry_run(mode, tid, tmp_path):
    env = {**os.environ, "DRY_RUN": "1", "ROOT": ROOT}
    p = subprocess.run(["bash", f"shells/{mode}/{B2X[tid]}"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    first = [l for l in p.stdout.splitlines() if l.startswith("[")][0]
    assert f"({tid}" in first and first.startswith("[")                              # log 첫 줄 = "<ID>: <짧은 이름>"
    assert "DRY_RUN: 결과 안 씀" in p.stdout
    head = open(os.path.join(ROOT, f"shells/{mode}/{B2X[tid]}")).read().splitlines()[1]
    assert head.rstrip().endswith(f"({tid})") or f"({tid}," in head


def test_b24_candidate_changed_after_vjs_stops(tmp_path):
    cands, root = _b24_fixture(tmp_path, surprise=[0.5, 0.3, 0.4], vjs=[1.0, 2.0, 3.0])
    p = root / "c1" / "videos" / "p00_s1000.mp4"; p.write_bytes(b"regenerated")
    assert R24.main(["cand_list", "--cands", str(cands), "--cand_root", str(root), "--vjs", str(tmp_path / "pool" / "vjs"),
                     "--out", str(tmp_path / "pool" / "cand_list.csv")]) == 2
    with pytest.raises(SystemExit):
        _sel(tmp_path, "vjs", cands, root)


def test_b28_need_pc_and_conf_guard(tmp_path):
    _b20_fixture(tmp_path)
    R20.main(["rank", "--list", str(tmp_path / "gen" / "list.csv"), "--vjs", str(tmp_path / "vjs"), "--out_dir", str(tmp_path / "ev"), "--k", "2"])
    base = ["build", "--ranks", str(tmp_path / "ev" / "b20_ranks.csv"), "--list", str(tmp_path / "gen" / "list.csv"),
            "--metrics", str(tmp_path / "metrics.jsonl"), "--db_dir", str(tmp_path / "db"), "--eval_dir", str(tmp_path / "e28"), "--n_perm", "50"]
    assert R28.main(base + ["--need_pc", "1"]) == 3                     # PC 없음
    assert R28.main(base) == 0 and R28.main(base) == 0                   # 같은 설정 → 다시 써도 됨
    assert R28.main(base + ["--margin_std", "1.0"]) == 2                 # 같은 DB 폴더에 다른 설정 → 멈춤


def test_b20_video_changed_after_vjs_stops(tmp_path):
    _b20_fixture(tmp_path)
    (tmp_path / "results" / "videophy" / "vp00_s0.mp4").write_bytes(b"regenerated")
    assert R20.main(["fp", "--list", str(tmp_path / "gen" / "list.csv"), "--vjs", str(tmp_path / "vjs")]) == 2
    assert R20.main(["rank", "--list", str(tmp_path / "gen" / "list.csv"), "--vjs", str(tmp_path / "vjs"), "--out_dir", str(tmp_path / "ev"), "--k", "2"]) == 2


def test_b20_rank_conf_guard(tmp_path):
    _b20_fixture(tmp_path)
    args = ["rank", "--list", str(tmp_path / "gen" / "list.csv"), "--vjs", str(tmp_path / "vjs"), "--out_dir", str(tmp_path / "ev")]
    assert R20.main(args + ["--k", "1"]) == 0 and R20.main(args + ["--k", "1"]) == 0
    assert R20.main(args + ["--k", "2"]) == 2


def test_b21_seed_block_perm_keeps_prompt_dependency():
    import numpy as np
    g = {"a": [(s, float(s), float(s)) for s in range(4)], "b": [(s, float(s), float(-s)) for s in range(4)]}
    out = R21.seed_block_perm(g, np.random.default_rng(0))
    pa = [x for _, x, _ in out["a"]]; pb = [x for _, x, _ in out["b"]]
    assert pa == pb                                           # 같은 seed 순열이 두 prompt 에 똑같이


def test_b26_report_rejects_other_data_root(tmp_path):
    test_b26_report_end_to_end(tmp_path)
    other = tmp_path / "other"; os.makedirs(other)
    args = ["report", "--list", str(tmp_path / "list.csv"), "--exact", str(tmp_path / "exact.jsonl"), "--exact_cond", str(tmp_path / "cond.json"),
            "--exact_timing", str(tmp_path / "ext.csv"), "--record_dir", str(tmp_path / "rec"), "--arms", "lv_bf16_r256_c8",
            "--eval_dir", str(tmp_path / "ev2"), "--model_key", str(tmp_path / "vjepa2-vitl-fpc64-256"), "--data_root", str(other)]
    assert R26.main(args) == 3


def test_videophy_trim_partial(tmp_path):
    from utils_local.physbench.videophy_eval import trim_partial
    p = tmp_path / "x.csv"; p.write_bytes(b"a,b\n1,0.5\n2,0.")
    trim_partial(str(p)); assert p.read_bytes() == b"a,b\n1,0.5\n"


def test_b21_top_bottom_perm_p_is_seed_block():
    import numpy as np
    g = {"a": [(s, float(s), float(s)) for s in range(6)], "b": [(s, float(s), float(s)) for s in range(6)]}
    p = R21.tb_perm_p(g, 2, 4.0, 300, 0)
    assert p is not None and p < 0.1
