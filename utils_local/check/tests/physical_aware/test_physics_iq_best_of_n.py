"""Physics-IQ best-of-N CPU 시험: 장면 층화, seed, batch 묶음, 공식 지표 (작은 영상), 합산 식 = 공식 calculate_iq_score, 선택 규칙, 표, shell DRY_RUN."""
import csv
import json
import os
import subprocess

import numpy as np
import pytest

from utils_local.physical_aware.detection_metric.score import item_name
from utils_local.physical_aware.physics_iq_best_of_n import gen as G
from utils_local.physical_aware.physics_iq_best_of_n import official_eval as OE
from utils_local.physical_aware.physics_iq_best_of_n import physics_iq_best_of_n as T
from utils_local.physical_aware.physics_iq_best_of_n import scenes as SC

SH = os.path.join(SC.ROOT, "shells/online/exp_add/detection_metric/physics_iq_best_of_n/verifier_bon_improves_physics_iq.sh")


def test_scenes_stratified_deterministic(tmp_path):
    rows = SC.all_scenes(); assert len(rows) == 198
    a, b = SC.pick(rows, 66, 0), SC.pick(rows, 66, 0)
    assert a == b and len({r["id"] for r in a}) == 66 and len({r["scenario"] for r in a}) == 66
    assert {v: sum(r["view"] == v for r in a) for v in SC.VIEWS} == dict.fromkeys(SC.VIEWS, 22)
    full = {c: sum(r["category"] == c for r in rows) for c in {r["category"] for r in rows}}
    assert all(sum(r["category"] == c for r in a) * 3 == n for c, n in full.items())
    assert SC.pick(rows, 66, 1) != a and len(SC.pick(rows, 198)) == 198
    for n in (3, 30, 99, 132):
        p = SC.pick(rows, n); assert len({r["id"] for r in p}) == n and {sum(r["view"] == v for r in p) for v in SC.VIEWS} == {n // 3}
    with pytest.raises(SystemExit):
        SC.pick(rows, 67)
    r = rows[0]; assert r["gen_name"] == "0001_perspective-left_trimmed-ball-and-block-fall.mp4" and r["id_take2"] == "0199"
    assert r["cond_image"] == "0001_switch-frames_anyFPS_perspective-left_trimmed-ball-and-block-fall.jpg"
    out = str(tmp_path / "s.csv"); assert SC.main(["--test_any_out", "--n_scenes", "66", "--out", out]) == 0 and SC.main(["--test_any_out", "--n_scenes", "66", "--out", out]) == 0
    with pytest.raises(SystemExit):
        SC.main(["--test_any_out", "--n_scenes", "66", "--seed", "1", "--out", out])


def test_cond_names_match_wmreward_prompts():
    txt = open(os.path.join(SC.ROOT, "baselines/WMReward/prompts/physics_iq.json"), encoding="utf-8").read()
    j = json.loads("\n".join(x for x in txt.splitlines() if not x.startswith("#")))
    assert {os.path.basename(x["input_image"]) for x in j} == {r["cond_image"] for r in SC.all_scenes()}


def test_seeds_and_chunks():
    sc = SC.pick(SC.all_scenes(), 6); rows = G.cand_rows(sc, 8)
    assert len({r["seed"] for r in rows}) == 48 and rows[0]["seed"] == G.cand_seed(sc[0]["gen_name"], 0) and all(0 <= r["seed"] < 2 ** 31 for r in rows)
    assert G.cand_rows(sc, 16)[:8] == rows[:8]                                     # N 을 늘려도 앞 후보는 그대로
    c = G.chunks(sc, 8, 3); assert [k for _, k in c[:3]] == [[0, 1, 2], [3, 4, 5], [6, 7]] and len(c) == 18 and c[3][0] is sc[1]


def test_gen_stops_without_switch_frames(tmp_path, capsys):
    s = str(tmp_path / "s.csv"); SC.main(["--test_any_out", "--n_scenes", "3", "--out", s])
    assert G.main(["--test_any_out", "--scenes", s, "--exp", str(tmp_path / "e"), "--data_root", str(tmp_path), "--n_cand", "2"]) == 3
    with pytest.raises(SystemExit):
        G.main(["--test_any_out", "--scenes", s, "--exp", str(tmp_path / "e"), "--data_root", str(tmp_path), "--T", "81"])


def _video(path, shift, n=10, fps=2, size=(64, 32)):
    from utils_local.jepa_reward import wan
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = np.zeros((n, size[1], size[0], 3), np.float32)
    for t in range(n):
        f[t, 8:24, (4 * t + shift) % 48:(4 * t + shift) % 48 + 16] = 1
    wan.write_mp4(path, f, fps)


def _exp(tmp_path, n=3, N=3):
    """작은 가짜 data (fps 2, 10 frame): 실제 영상·mask 는 공식 generate_mask 로, 후보 k = 물체가 k 만큼 어긋남."""
    M, _, _ = OE.official(); data, exp, s = str(tmp_path / "data"), str(tmp_path / "exp"), str(tmp_path / "exp/record/scenes.csv")
    SC.main(["--test_any_out", "--n_scenes", str(n), "--out", s]); sc = SC.read_csv(s); rd, md = OE.real_dirs(data, 2); os.makedirs(md)
    for r in sc:
        for take, i, sh in (("take-1", r["id"], 0), ("take-2", r["id_take2"], 2)):
            p = os.path.join(rd, f"{i}_testing-videos_2FPS_{r['view']}_{take}_{r['scenario']}"); _video(p, sh); M.generate_mask(p, os.path.join(md, os.path.basename(p)), True)
        for k in range(N):
            _video(os.path.join(exp, "results/cand", G.cand_video(r["gen_name"], k)), 0 if k == 1 else 3 * k + 6)
    return data, exp, s, sc


def test_official_eval_resume_and_table(tmp_path, capsys):
    n, N = 3, 3; data, exp, s, sc = _exp(tmp_path, n, N)
    av = ["--test_any_out", "--scenes", s, "--exp", exp, "--data_root", data, "--n_cand", str(N), "--fps", "2", "--num_workers", "2"]
    assert OE.main(av) == 0
    raw = open(os.path.join(exp, "eval/raw.jsonl")).read(); rows = SC.read_csv(os.path.join(exp, "eval/candidate_scores.csv"))
    assert len(rows) == n * N and OE.main(av) == 0 and open(os.path.join(exp, "eval/raw.jsonl")).read() == raw           # 이어 하기: 다시 재지 않음
    best = [r for r in rows if r["k"] == "1"]; assert all(float(r["sp"]) > 0.9 and float(r["mse"]) < 0.01 for r in best)  # 같은 움직임 = 거의 완벽
    sd = tmp_path / "scores"; sd.mkdir()
    def wr(m, cols, f):
        with open(sd / f"{m}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["video", *cols]); [w.writerow([r["video"], *f(int(r["k"]))]) for r in rows]
        os.makedirs(sd / m / "items", exist_ok=True)
        for r in rows:
            q = sd / m / "items" / item_name(r["video"]); np.savez(q, video_sha=np.array(OE.sha(os.path.join(exp, "results/cand", r["video"])))); os.utime(q, (1, 1))
    wr("videomae", ["score"], lambda k: [abs(k - 1)]); wr("voe", ["s4", "s8", "s12", "voe_mean"], lambda k: [abs(k - 1), k, abs(k - 1), 0])
    wr("geo_dinov2", ["12|direct|angcons"], lambda k: [abs(k - 1)])
    tv = ["--test_any_out", "--exp", exp, "--scenes", s, "--n_cand", str(N), "--scores_dir", str(sd), "--n_boot", "200", "--data_root", data, "--fps", "2"]
    ss = tmp_path / "score_state.txt"; ms = ["videomae", "voe", "geo_dinov2", "geo_dinov3"]; st = lambda **k: ss.write_text("".join(f"{m} {k.get(m, 'skip' if m == 'geo_dinov3' else 'ok')}\n" for m in ms))
    tv += ["--score_state", str(ss), "--metrics", ",".join(ms)]
    with pytest.raises(SystemExit):                                                # score 가 끝나지 않음
        T.main(tv)
    st()
    assert T.main(tv) == 0
    md = open(os.path.join(exp, "results/physics_iq_best_of_n.md"), encoding="utf-8").read()
    out = {r["method"]: r for r in SC.read_csv(os.path.join(exp, "results/physics_iq_best_of_n.csv"))}
    assert "GEOPHYS 에 쓴 backbone 1 개: geo_dinov2" in md and "없는 것: geo_cornet, geo_vonenet, geo_dinov3" in md and "| + WMReward (ViT-g) | - |" in md and "| † Oracle (Wan2.1 14B I2V) | - | - | - | - | 39.7 |" in md
    assert out["+ VideoMAE"]["piq"] == out["Oracle (per-video piq_raw max)"]["piq"] == out["+ ours (VoE)"]["piq"] == out["+ GEOPHYS (OR)"]["piq"] and float(out["+ VideoMAE"]["piq_delta"]) >= 0
    sel = {(r["gen_name"], r["method"]): r["k"] for r in SC.read_csv(os.path.join(exp, "eval/selection.csv"))}
    assert all(sel[(r["gen_name"], "Oracle (per-video piq_raw max)")] == "1" and sel[(r["gen_name"], "Baseline (k=0)")] == "0" for r in sc)
    assert abs(float(out["Baseline (k=0)"]["official_fn"]) - float(out["Baseline (k=0)"]["piq"])) < 0.0101
    sp = {r["score"]: r for r in SC.read_csv(os.path.join(exp, "eval/spearman.csv"))}; assert float(sp["videomae:score"]["within_scene"]) < 0
    assert "UB" not in md
    st(geo_dinov2="skip"); assert T.main(tv) == 0 and "backbone 0 개" in open(os.path.join(exp, "results/physics_iq_best_of_n.md"), encoding="utf-8").read()   # 건너뜀: 있는 csv 도 안 씀
    st(geo_dinov3="ok")                                                            # ok 인데 csv 없음
    with pytest.raises(SystemExit):
        T.main(tv)
    st()
    with pytest.raises(SystemExit):                                                # 목록이 줄었는데 score 를 다시 안 함
        T.main(tv[:-1] + ["videomae,voe"])
    q = sd / "videomae" / "items" / item_name(rows[0]["video"]); os.utime(q, None); os.utime(sd / "videomae.csv", (2, 2))           # csv 보다 새 item
    with pytest.raises(SystemExit):
        T.main(tv)
    os.utime(q, (1, 1)); assert T.main(tv) == 0
    np.savez(q, video_sha=np.array("other")); os.utime(q, (1, 1))                  # 채점 뒤 바뀐 영상
    with pytest.raises(SystemExit):
        T.main(tv)
    wr("videomae", ["score"], lambda k: [abs(k - 1)]); cs = os.path.join(exp, "eval/candidate_scores.csv"); keep = open(cs).read()
    SC.atomic_csv(cs, OE.CSV_COLS, [dict(r, piq_raw="inf") if r["k"] == "0" and r["gen_name"] == sc[0]["gen_name"] else r for r in rows])
    with pytest.raises(SystemExit):                                                # 유한하지 않은 장면
        T.main(tv)
    open(cs, "w").write(keep.replace(rows[0]["fp"], "x"))
    with pytest.raises(SystemExit):
        T.main(tv)
    open(cs, "w").write(keep)
    gm = OE.view_paths(sc[0], "", "", data, 2).mask_v2; keep_b = open(gm, "rb").read()
    open(gm, "ab").write(b"x")                                                     # 실제 mask 가 바뀜 → eval 을 다시
    with pytest.raises(SystemExit):
        T.main(tv)
    open(gm, "wb").write(keep_b); assert T.main(tv) == 0
    (sd / "videomae.csv").write_text("video,score\n")                             # 빠진 영상 → 멈춤
    with pytest.raises(SystemExit):
        T.main(tv)
    _video(os.path.join(exp, "results/cand", G.cand_video(sc[0]["gen_name"], 0)), 1)   # 다시 만든 영상은 다시 잼
    assert OE.main(av) == 0 and len([x for x in open(os.path.join(exp, "eval/raw.jsonl")) if x.strip()]) == n * N + 1
    vp = OE.view_paths(sc[1], "", "", data, 2); n0 = open(os.path.join(exp, "eval/raw.jsonl")).read()
    _video(vp.real_v2, 4); assert OE.main(av) == 0 and open(os.path.join(exp, "eval/raw.jsonl")).read().count('"fp"') == n0.count('"fp"') + N   # 실제 영상이 바뀐 장면만
    os.unlink(os.path.join(exp, "results/cand", G.cand_video(sc[0]["gen_name"], 0))); assert OE.main(av) == 3


def test_agg_matches_official_on_random_metrics(tmp_path):
    """시점 수가 같으면 우리 합산 = 공식 calculate_iq_score (반올림 오차 안)."""
    rng = np.random.default_rng(0); n, N = 12, 4; views = [SC.VIEWS[i % 3] for i in range(n)]; vids = [[f"{i}_{k}" for k in range(N)] for i in range(n)]; raw = {}
    for i in range(n):
        var = {k: (rng.uniform(.5, .9, 20).tolist() if k in OE.LISTS else float(rng.uniform(.5, .9))) for k in OE.VALS if k.startswith("var_")}; var["var_mse"] = rng.uniform(0, .02, 20).tolist()
        for k in range(N):
            raw[vids[i][k]] = {"val": {"sp": float(rng.uniform(.1, .5)), "wsp": float(rng.uniform(.1, .4)), "st": rng.uniform(.1, .4, 20).tolist(), "mse": rng.uniform(0, .05, 20).tolist(), **var}}
    D = {k: np.array([[OE.summarize(raw[v]["val"])[k] for v in r] for r in vids]) for k in OE.VALS}
    sel = rng.integers(0, N, n); ours = float(T.agg(T.take(D, sel), np.ones((1, n)))["piq"][0])
    assert abs(ours - T.official_fn(sel, views, vids, raw)) < 0.0101 and T.official_fn(sel, views[:-1] + [SC.VIEWS[0]], vids, raw) is None
    W = T.weights(["a"] * 6 + ["b"] * 6, 50); assert W.shape == (50, 12) and (W[:, :6] == W[:, :1]).all() and set(W.sum(1)) == {12.0}


def test_outputs_only_under_workdir(tmp_path):
    s, e = str(tmp_path / "s.csv"), str(tmp_path / "e"); SC.main(["--test_any_out", "--n_scenes", "3", "--out", s]); x = ["--scenes", s, "--exp", e]
    for f, av in ((SC.main, ["--n_scenes", "3", "--out", s]), (G.main, x), (OE.main, x), (T.main, x + ["--scores_dir", e, "--score_state", e, "--metrics", "voe"]),
                  (SC.main, ["--out", os.path.join(SC.ROOT, "workdir/../x.csv")])):
        with pytest.raises(SystemExit, match="workdir"):
            f(av)
    assert not os.path.exists(e)


def test_agg_stops_on_zero_denominator():
    M = {k: np.full(4, .5) for k in OE.VALS}; M["var_sp"] = np.array([1., 0, 0, 0])
    assert np.isfinite(T.agg(M, np.ones((1, 4)))["piq"]).all()
    with pytest.raises(SystemExit):                                                # bootstrap 표본 하나의 분모가 0
        T.agg(M, np.array([[1., 1, 1, 1], [0, 2, 1, 1]]))
    with pytest.raises(SystemExit):
        T.agg({**M, "mse": np.array([np.nan, 0, 0, 0])}, np.ones((1, 4)))


def test_gen_resume_checks_image_and_caption(tmp_path, monkeypatch):
    s, e, d = str(tmp_path / "s.csv"), str(tmp_path / "e"), tmp_path / "d"; SC.main(["--test_any_out", "--n_scenes", "3", "--out", s]); sc = SC.read_csv(s)
    os.makedirs(d / "switch-frames"); [(d / "switch-frames" / r["cond_image"]).write_bytes(r["id"].encode()) for r in sc]
    monkeypatch.setattr(G, "conf_of", lambda a: {"x": 1}); av = ["--test_any_out", "--scenes", s, "--exp", e, "--data_root", str(d), "--n_cand", "1"]; v = [os.path.join(e, "results/cand", G.cand_video(r["gen_name"], 0)) for r in sc]
    for p in v:
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").close()
    with pytest.raises(SystemExit):                                                # 지문 없이 있는 영상
        G.main(av)
    os.rename(os.path.join(e, "results"), os.path.join(e, "r0")); monkeypatch.setattr(G.MG, "run_on_gpus", lambda *a, **k: 7)
    assert G.main(av + ["--num_gpus", "2"]) == 7; os.rename(os.path.join(e, "r0"), os.path.join(e, "results"))
    assert G.main(av) == 0                                                         # 같은 입력: 다 끝남
    (d / "switch-frames" / sc[1]["cond_image"]).write_bytes(b"new")
    for x in ([], ["--shard_id", "0", "--num_shards", "2"]):                       # 그림이 바뀜 (worker 도)
        with pytest.raises(SystemExit):
            G.main(av + x)
    (d / "switch-frames" / sc[1]["cond_image"]).write_bytes(sc[1]["id"].encode()); SC.atomic_csv(s, SC.COLS, [dict(r, caption="other") if r is sc[0] else r for r in sc])
    with pytest.raises(SystemExit):
        G.main(av)


def test_selection_rules():
    X = np.array([[0., 1, 5, 2]]); Y = np.array([[3., 0, 1, 9]]); Z = np.array([[4., 0, 1, 5]])
    g = T.geo_scores([X, Y, Z])
    assert g["majority"].argmin(1)[0] == 1 and g["fuse"].argmin(1)[0] == 1 and g["or"].shape == (1, 4)
    one = T.geo_scores([X]); assert all(v.argmin(1)[0] == 0 for v in one.values())
    z = np.stack([T.ensemble().z_scale(x) for x in (X, Y, Z)]); b = np.abs(z).argmax(0); assert np.allclose(g["or"][0], [z[b[0, j], 0, j] for j in range(4)])
    assert T.rank_mean([np.array([[1., 1, 2]])]).tolist() == [[1.5, 1.5, 3.0]]
    w, l, p = T.sign_test([1, 1, 1, 1, 1, 0, -1]); assert (w, l) == (5, 1) and 0.2 < p < 0.23
    assert T.sign_test([-1, -1], bigger=False)[:2] == (2, 0)


def test_shell_dry_run():
    assert subprocess.run(["bash", "-n", SH]).returncode == 0
    env = {k: v for k, v in os.environ.items() if k not in ("STAGES", "NUM_GPUS")}
    r = subprocess.run(["bash", SH], env={**env, "DRY_RUN": "1", "GPU": "2,3", "NUM_GPUS": "2"}, capture_output=True, text=True); o = r.stdout
    assert r.returncode == 0, r.stderr
    assert "/physics_iq_best_of_n/66x8_704x1280x121/" in o and "--num_gpus 2" in o and o.count("detection_metric.score") == 8 and o.count("--preps direct") == 4 and "time" not in o.split("stages='")[1].split("'")[0]
    for bad in ({"GPU": "1"}, {"GPU": "2", "NUM_GPUS": "2"}, {"GPU": "2", "STAGES": "nope"}):
        assert subprocess.run(["bash", SH], env={**env, "DRY_RUN": "1", **bad}, capture_output=True).returncode == 2
