"""B10 (근사 VJS 개선, js_gd rSVD top-k 만) 의 CPU 시험: arm 이름, q 가 늘면 rSVD top-k 가 정확 top-k 에 다가감, 이어 하기 (건너뜀·끊긴 줄·
조건 다름), gradient 시간 기록, report 판정·scene 정규화·정확 σ top-k 상한."""
import csv, json, math, os, sys

import numpy as np
import pytest
import torch

IDEA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, IDEA)

from utils_local.physical_aware import b10_approx as A  # noqa: E402
from utils_local.physical_aware import b10_report as R  # noqa: E402
from utils_local.physical_aware.b6_approx import rsvd_topk_score, seed_for  # noqa: E402
from utils_local.physical_aware.b6_report import sv_name  # noqa: E402


class Lin(torch.nn.Module):
    """get_vision_features: x [B, T, 3, H, W] → tokens [B, 1, K] = W x (선형 → J = W)."""
    dtype = torch.float32

    def __init__(self, W):
        super().__init__(); self.W = W

    def get_vision_features(self, x):
        return (x.reshape(x.shape[0], -1) @ self.W.T)[:, None, :]


class Tanh(Lin):
    """비선형 (tanh(W x)): gradient (2 차 미분) 시험용."""
    def get_vision_features(self, x):
        return torch.tanh(x.reshape(x.shape[0], -1) @ self.W.T)[:, None, :]


def _mat(K, N, s, seed=0):
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(K, K, generator=g)); V, _ = torch.linalg.qr(torch.randn(N, K, generator=g))
    return (U * s) @ V.T


def test_arm_names_js_gd_only():
    assert A.parse_arm("js_k3_p2_q2_fd1e-4") == {"k": 3, "p": 2, "q": 2, "eps_fd": 1e-4}
    assert A.parse_arms(",".join(A.JS_ARMS)) == A.JS_ARMS and A.JS_ARMS[0] == "js_k3_p2_q2_fd1e-4"
    for bad in ("slq_n8_m32", "js_k0_p2_q2_fd1e-4", "js_k3_p2_q2", "hutch_n8"):
        with pytest.raises(ValueError):
            A.parse_arm(bad)
    with pytest.raises(ValueError):
        A.parse_arms("js_k3_p2_q2_fd1e-4,js_k3_p2_q2_fd1e-4")
    assert A.passes(3, 2, 2) == 30 and A.passes(16, 2, 1) == 72


def test_rsvd_topk_approaches_exact_topk_as_q_grows():
    """천천히 줄어드는 spectrum (top-k 와 나머지가 붙어 있음): q=0 은 top-k 를 덜 잡고, q 가 늘수록 정확 top-k 합에 다가감."""
    torch.manual_seed(0)
    K, N, k = 24, 2 * 3 * 4 * 4, 4
    s = torch.tensor([10.0 * 0.85 ** i for i in range(K)])
    W = _mat(K, N, s).float()
    x = torch.randn(1, 2, 3, 4, 4)
    want = float(torch.log(s[:k]).sum())
    errs = []
    for q in (0, 1, 2, 4, 8):
        e = []
        for sd in range(5):
            gens = [torch.Generator().manual_seed(seed_for(sd, "v"))]
            S, _ = rsvd_topk_score(Lin(W), x, k=k, p=2, q=q, gens=gens, eps_fd=1e-2)
            e.append(abs(float(S[0]) - want))
        errs.append(float(np.mean(e)))
    assert errs[0] > errs[2] > errs[4] - 1e-6, errs
    assert errs[3] < 0.05 * errs[0] and errs[4] < 1e-2, errs
    # 근사는 위 k 개 σ 를 아래로만 추정 (Rayleigh-Ritz): S_k ≤ 정확 top-k
    gens = [torch.Generator().manual_seed(seed_for(0, "v"))]
    assert float(rsvd_topk_score(Lin(W), x, k=k, p=2, q=0, gens=gens, eps_fd=1e-2)[0][0]) <= want + 1e-3


def _setup(tmp_path, monkeypatch, n=3, K=6, cls=Lin):
    N = 2 * 3 * 4 * 4
    W = _mat(K, N, torch.tensor([5.0, 3.0, 2.0, 1.0, 0.5, 0.2])).float()
    calls = {"clip": 0}
    monkeypatch.setattr(A, "load_model", lambda key, dev: (cls(W), lambda fr: fr))

    def clip(root, name, T, fps, stride, window):
        calls["clip"] += 1
        g = torch.Generator().manual_seed(seed_for(1, name))
        return torch.randn(2, 3, 4, 4, generator=g), {"frames": [0, 1]}
    monkeypatch.setattr(A, "read_clip", clip)
    lst = tmp_path / "l.csv"
    with open(lst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video"]); [w.writerow([f"V/{i}.mp4"]) for i in range(n)]
    rec = tmp_path / "record"
    base = ["--data_root", str(tmp_path), "--list", str(lst), "--model_key", "m", "--record_dir", str(rec), "--T", "2",
            "--device", "cpu", "--batch_size", "2"]
    return base, rec, calls


def _lines(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def test_resume_skips_done_videos_and_partial_line(tmp_path, monkeypatch):
    base, rec, calls = _setup(tmp_path, monkeypatch)
    arms = "js_k2_p1_q2_fd1e-2,js_k3_p1_q1_fd1e-2"
    assert A.main(base + ["--arms", arms, "--limit", "2"]) == 0          # 앞 2 video 만
    a0 = rec / "js_k2_p1_q2_fd1e-2" / "scores.jsonl"
    first = _lines(a0)
    assert [r["id"] for r in first] == ["V/0.mp4", "V/1.mp4"] and calls["clip"] == 4
    # 끊긴 마지막 줄 (쓰다 만 줄) → 무시하고 그 video 를 다시 잼
    with open(a0, "a") as f:
        f.write('{"id": "V/2.mp4", "sco')
    calls["clip"] = 0
    assert A.main(base + ["--arms", arms]) == 0
    assert calls["clip"] == 2                                             # 두 arm 모두 V/2 만
    rows = _lines_tolerant(a0)
    assert [r["id"] for r in rows] == ["V/0.mp4", "V/1.mp4", "V/2.mp4"]
    assert rows[0]["score"] == first[0]["score"]                         # 끝난 것은 그대로
    calls["clip"] = 0
    assert A.main(base + ["--arms", arms]) == 0 and calls["clip"] == 0   # 다 끝남 → 아무것도 안 잼
    prog = json.load(open(rec / "progress.json"))
    assert prog["status"] == "completed"
    tm = list(csv.DictReader(open(rec / "js_k3_p1_q1_fd1e-2" / "timing.csv")))
    assert [r["id"] for r in tm] == ["V/0.mp4", "V/1.mp4", "V/2.mp4"] and tm[0]["arm"] == "js_k3_p1_q1_fd1e-2"
    # 같은 Ω (seed, video) → batch 와 무관하게 같은 값: batch 1 로 새 폴더에서 다시 재도 같음
    base1 = [x if x != str(rec) else str(tmp_path / "rec1") for x in base]
    base1[base1.index("--batch_size") + 1] = "1"
    assert A.main(base1 + ["--arms", arms]) == 0
    r1 = _lines(tmp_path / "rec1" / "js_k2_p1_q2_fd1e-2" / "scores.jsonl")
    assert all(abs(u["score"] - v["score"]) < 1e-4 for u, v in zip(r1, rows))


def _lines_tolerant(p):
    out = []
    for x in open(p):
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            pass
    return out


def test_condition_mismatch_stops(tmp_path, monkeypatch):
    base, rec, _ = _setup(tmp_path, monkeypatch, n=2)
    assert A.main(base + ["--arms", "js_k2_p1_q1_fd1e-2"]) == 0
    assert A.main(base + ["--arms", "js_k2_p1_q1_fd1e-2", "--seed", "7"]) == 2   # 다른 seed 로 같은 arm 폴더 → 섞지 않고 멈춤


def test_grad_timing_recorded_and_skipped(tmp_path, monkeypatch):
    base, rec, calls = _setup(tmp_path, monkeypatch, n=3, cls=Tanh)
    assert A.main(base + ["--arms", "js_k2_p1_q1_fd1e-2", "--grad_n", "2"]) == 0
    g = list(csv.DictReader(open(rec / "js_k2_p1_q1_fd1e-2" / "grad_timing.csv")))
    assert [r["id"] for r in g] == ["V/0.mp4", "V/1.mp4"] and all(float(r["grad_s"]) >= 0 for r in g)
    calls["clip"] = 0
    assert A.main(base + ["--arms", "js_k2_p1_q1_fd1e-2", "--grad_n", "2"]) == 0 and calls["clip"] == 0


def _report_case(tmp, n_scene=6):
    """scene 마다 짝 2 개 (타당·위반). 정확 = 타당이 늘 높음. arm A = 정확/10 (같은 순서·방향), arm B = 짝 방향을 뒤집음 (scene 사이 순서는 같음)."""
    lst = tmp / "l.csv"; ex = tmp / "ex"; (ex / "sv").mkdir(parents=True); rec = tmp / "record"
    arms = {"js_k3_p2_q2_fd1e-4": lambda f, lab: f / 10, "js_k9_p2_q2_fd1e-4": lambda f, lab: f / 10 - (1.0 if lab == "1" else 0.0)}
    for a in arms:
        (rec / a).mkdir(parents=True)
    rng = np.random.default_rng(0)
    with open(lst, "w", newline="") as g, open(ex / "scores.jsonl", "w") as e:
        w = csv.writer(g); w.writerow(["video", "label", "scene", "pair", "condition", "difficulty"])
        hs = {a: open(rec / a / "scores.jsonl", "w") for a in arms}
        for i in range(n_scene):
            for pr in ("1", "2"):
                base = np.sort(np.exp(rng.normal(0, 1, 16)))[::-1] * math.exp(i)   # 짝 안 두 video 는 위 15 개 σ 가 같음, scene 마다 크기 다름
                base[-1] = 1e-3 * math.exp(i)
                for lab in ("1", "0"):
                    v = f"V/{i}_{pr}_{lab}.mp4"; w.writerow([v, lab, f"s{i}/x", pr, "solidity", "Easy"])
                    sv = base.copy()
                    sv[-1] *= 1.5 if lab == "1" else 0.5                          # 짝 차이는 가장 작은 σ 에만 (타당이 늘 높음)
                    np.save(ex / "sv" / sv_name(v), sv.astype(np.float32))
                    full = float(np.log(np.clip(sv, 1e-6, None)).sum())
                    e.write(json.dumps({"id": v, "score": full}) + "\n")
                    for a, fn in arms.items():
                        hs[a].write(json.dumps({"id": v, "score": fn(full, lab)}) + "\n")
        for h in hs.values():
            h.close()
    vids = [r["video"] for r in csv.DictReader(open(lst))]
    for a in arms:   # 같은 id 가 두 번 (이어 하기 중복) + 다른 batch 줄 + 끊긴 줄: id 마다 마지막 줄, 같은 batch 의 공통 id 만 씀
        body = "".join(f"{v},{a},9.0,6000,2\n" for v in vids) + "".join(f"{v},{a},1.5,6000,2\n" for v in vids)
        (rec / a / "timing.csv").write_text("id,arm,total_s,peak_vram_mib,batch_size\n" + body + "zz,%s,1.0,9999,1\nV/0_1_1.mp4,%s,7" % (a, a))
    (ex / "timing.csv").write_text("id,total_s,peak_vram_mib,batch_size\n" + "".join(f"{v},60.0,9000,2\n" for v in vids[:-1]))
    return lst, ex, rec, ",".join(arms)


def test_report_verdict_scene_norm_and_oracle(tmp_path):
    lst, ex, rec, arms = _report_case(tmp_path)
    res = R.run(R_args(lst, ex, rec, " " + arms.replace(",", " , ") + " ,js_k64_p2_q2_fd1e-4", tmp_path))   # 공백도 정규화
    by = {r["method"]: r for r in res["rows"]}
    good, bad = by["js_k3_p2_q2_fd1e-4"], by["js_k9_p2_q2_fd1e-4"]
    assert good["verdict"] == "예" and good["pair_direction_agreement"] == 1.0
    assert bad["verdict"] == "아니오" and bad["pair_direction_agreement"] == 0.0 and not bad["c_pass"]
    assert by["js_k64_p2_q2_fd1e-4"]["verdict"] == "판단 불가" and res["verdict"] == "예"
    # 시간: id 마다 마지막 완전한 줄 (1.5 s), 정확과 공통인 batch 2 의 목록 video 23 개만 (잘린 줄·다른 batch·목록 밖 id 는 뺌)
    assert good["n_timed"] == 23 and math.isclose(good["time_s_per_video"], 1.5) and math.isclose(good["speedup_vs_exact"], 40.0)
    # scene 평균을 빼도 짝 diff 는 그대로 → (b) 는 같고, scene 정규화 판정도 (b) 에서 떨어짐
    assert bad["verdict_scene_norm"] == "아니오" and good["verdict_scene_norm"] == "예"
    assert math.isclose(good["spearman_scene_centered_all"], 1.0)
    # 정확 σ top-k 상한: 짝 차이가 가장 작은 σ 에만 있으므로 k < 16 은 짝 방향을 못 잡고 k=16 (= 전체) 만 예
    orc = {r["k"]: r for r in res["rows"] if r["kind"] == "topk_baseline"}
    assert orc[16]["verdict"] == "예" and orc[3]["verdict"] == "아니오" and orc[15]["verdict"] == "아니오"
    assert orc[15]["mean_diff"] == 0.0 and not orc[15]["b_pass"]          # 위 15 개는 짝 안에서 같음 → 짝 diff 0
    assert res["topk_baseline_first_pass_k"] == 16 and orc[15]["pair_direction_agreement"] == 0.0   # 동률 (diff 0) 도 셈
    ev = tmp_path / "eval"
    for f in ("B10_table.csv", "B10_table.json", "B10_oracle_topk.csv", "B10_oracle_topk.png", "B10.png", "B10_pairdiff.png",
              "B10_hist.png", "B10_hist_scene_centered.png"):
        assert (ev / f).exists(), f
    json.load(open(ev / "B10_table.json"))   # NaN 없이 표준 JSON


def R_args(lst, ex, rec, arms, tmp):
    import argparse
    return argparse.Namespace(list=str(lst), exact=str(ex / "scores.jsonl"), exact_sv_dir=str(ex / "sv"),
                              exact_timing=[str(ex / "timing.csv")], record_dir=str(rec), arms=arms,
                              b7_approx_dir=str(tmp / "none"), b7_ks="3", oracle_ks="3,8,15,16", timing_batch=2,
                              min_rho=0.8, min_agree=0.8, alpha=0.05, eval_dir=str(tmp / "eval"), name="B10", model_key="", T=8,
                              fps=4.0, window="center", data_root="", skip_cond_check=1)


def test_scene_standardized():
    meta = {"a": {"scene": "s"}, "b": {"scene": "s"}, "c": {"scene": "t"}}
    z = R.scene_standardized(list(meta), meta, {"a": 1.0, "b": 3.0, "c": 5.0})
    assert z == {"a": -1.0, "b": 1.0, "c": 0.0}


def _meta_pairs(n=10):
    meta = {}
    for i in range(n):
        for lab in ("1", "0"):
            meta[f"v{i}_{lab}"] = {"scene": f"s{i // 2}", "pair": str(i % 2), "label": lab, "condition": "c", "difficulty": "Easy"}
    return meta


def test_ties_count_in_pair_agreement():
    """codex r1: 근사 짝 diff 가 동률 (0) 이면 빼지 않고 불일치로 셈, 분모 = 목록의 짝 수."""
    meta = _meta_pairs(10)
    ex = {v: (float(i) * 10 + (1.0 if m["label"] == "1" else 0.0)) for i, (v, m) in enumerate(sorted(meta.items()))}
    sc = {v: float(int(v[1:].split("_")[0])) for v in meta}        # 짝 안 두 video 가 같음 → 모든 짝 동률
    for k, v in list(sc.items())[:6]:
        if meta[k]["label"] == "1":
            sc[k] = v + 0.5                                         # 3 짝만 정확과 같은 방향
    r = R.evaluate(meta, ex, sc)
    assert r["pair_direction_n"] == 10 and math.isclose(r["pair_direction_agreement"], 0.3) and not r["b_pass"]


def test_incomplete_exact_or_nonfinite_is_undecidable():
    meta = _meta_pairs(6)
    ex = {v: (1.0 if m["label"] == "1" else 0.0) + i for i, (v, m) in enumerate(sorted(meta.items()))}
    r = R.evaluate(meta, ex, dict(ex))
    assert r["complete"] and r["verdict"] in ("예", "아니오")
    ex2 = dict(ex); ex2.pop("v0_1")
    assert R.evaluate(meta, ex2, dict(ex))["verdict"] == "판단 불가"           # 정확이 빠짐
    sc = dict(ex); sc["v1_0"] = float("nan")
    r = R.evaluate(meta, ex, sc)
    assert r["verdict"] == "판단 불가" and r["n_videos"] == len(meta) - 1          # NaN 은 잰 것이 아님


def test_nonfinite_not_done_and_exit_1(tmp_path, monkeypatch):
    base, rec, calls = _setup(tmp_path, monkeypatch, n=3)
    real = A.rsvd_topk_score
    state = {"bad": True}

    def flaky(model, x, **kw):
        S, sig = real(model, x, **kw)
        if state["bad"]:
            S = S.clone(); S[0] = float("nan")
        return S, sig
    monkeypatch.setattr(A, "rsvd_topk_score", flaky)
    assert A.main(base + ["--arms", "js_k2_p1_q1_fd1e-2"]) == 1
    sp = rec / "js_k2_p1_q1_fd1e-2" / "scores.jsonl"
    assert "V/0.mp4" not in {r["id"] for r in _lines(sp)}                   # 비유한 score 는 끝난 것으로 쓰지 않음
    assert (rec / "js_k2_p1_q1_fd1e-2" / "nonfinite.jsonl").exists()
    state["bad"] = False; calls["clip"] = 0
    assert A.main(base + ["--arms", "js_k2_p1_q1_fd1e-2"]) == 0
    ids = [r["id"] for r in _lines(sp)]
    assert sorted(ids) == ["V/0.mp4", "V/1.mp4", "V/2.mp4"] and all(math.isfinite(r["score"]) for r in _lines(sp))


def test_truncated_timing_and_grad_rows_repaired(tmp_path, monkeypatch):
    base, rec, calls = _setup(tmp_path, monkeypatch, n=2, cls=Tanh)
    arm = "js_k2_p1_q1_fd1e-2"
    assert A.main(base + ["--arms", arm, "--grad_n", "2"]) == 0
    d = rec / arm
    with open(d / "timing.csv", "a") as f:
        f.write("V/9.mp4,js_k2")                       # newline 없이 잘린 줄
    with open(d / "grad_timing.csv", "a") as f:
        f.write("V/1.mp4,%s,0.5\n" % arm)              # 칸이 덜 찬 줄 (끝나지 않은 것)
    lines = (d / "grad_timing.csv").read_text().splitlines()
    (d / "grad_timing.csv").write_text("\n".join([lines[0], lines[1], lines[3]]) + "\n")   # V/1 의 완전한 줄을 빼고 덜 찬 줄만 남김
    assert A.read_done_csv(str(d / "grad_timing.csv")) == {"V/0.mp4"}
    calls["clip"] = 0
    assert A.main(base + ["--arms", arm, "--grad_n", "2"]) == 0 and calls["clip"] == 1        # V/1 gradient 만 다시
    assert any(p.name.startswith("timing.csv.partial_") for p in d.iterdir())               # 잘린 줄은 떼어 냄 (지우지 않음)
    assert all(r["batch_size"] for r in csv.DictReader(open(d / "timing.csv")))


def test_condition_has_data_root_list_and_model_fingerprint(tmp_path, monkeypatch):
    base, rec, _ = _setup(tmp_path, monkeypatch, n=2)
    mk = tmp_path / "ckpt"; mk.mkdir(); (mk / "config.json").write_text('{"a": 1}')
    b = list(base); b[b.index("--model_key") + 1] = str(mk)
    assert A.main(b + ["--arms", "js_k2_p1_q1_fd1e-2"]) == 0
    c = json.load(open(rec / "js_k2_p1_q1_fd1e-2" / "condition.json"))
    assert {"data_root", "list_sha", "model_key", "model_fingerprint"} <= set(c) and c["model_fingerprint"]["config.json"] != "missing"
    (mk / "config.json").write_text('{"a": 2}')                       # 같은 이름의 다른 checkpoint → 멈춤
    assert A.main(b + ["--arms", "js_k2_p1_q1_fd1e-2"]) == 2
    (mk / "config.json").write_text('{"a": 1}')
    b2 = list(b); b2[b2.index("--data_root") + 1] = str(tmp_path / "other")   # 다른 data_root → 멈춤
    assert A.main(b2 + ["--arms", "js_k2_p1_q1_fd1e-2"]) == 2


def _b7_dirs(tmp_path, T=8):
    """B7 정확·근사 폴더 (condition.json = measure.condition_of 그대로, args.json 의 checkpoint·data_root·목록)."""
    from utils_local.jepa_score import measure as M
    mk = tmp_path / "ckpt" / "vjepa2-vitl-fpc64-256"; mk.mkdir(parents=True); (mk / "config.json").write_text('{"a": 1}')
    data = tmp_path / "data"; data.mkdir()
    lst = tmp_path / "B6_list_Main.csv"
    with open(lst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "label", "scene", "pair", "condition", "difficulty"])
        w.writerow(["V/0.mp4", "1", "s", "1", "c", "Easy"]); w.writerow(["V/1.mp4", "0", "s", "1", "c", "Easy"])
    ex = tmp_path / "exact"; ex.mkdir(); ap = tmp_path / "approx"; ap.mkdir()
    cond = M.condition_of(M.parse(["--data_root", str(data), "--model_key", str(mk), "--out", ".", "--T", str(T), "--fps", "4"]))
    (ex / "condition.json").write_text(json.dumps(cond))
    args = {"model_key": str(mk), "data_root": str(data), "list": str(lst)}
    (ex / "args.json").write_text(json.dumps(args)); (ap / "args.json").write_text(json.dumps(args))
    (ap / "condition.json").write_text(json.dumps({**{k: cond[k] for k in ("model", "T", "fps", "stride", "window", "preprocess")},
                                                    "p": 2, "q": 1, "eps_fd": 1e-3, "eps": 1e-8, "seed": 0}))
    base = ["--check_only", "1", "--exact", str(ex / "scores.jsonl"), "--b7_approx_dir", str(ap), "--list", str(lst),
            "--data_root", str(data), "--model_key", str(mk), "--T", "8", "--fps", "4"]
    return base, mk, data, lst, ex, ap


def test_check_b7_condition(tmp_path):
    base, mk, data, lst, ex, ap = _b7_dirs(tmp_path)
    R.main(base)                                                            # 같음 → 그냥 끝
    for bad in ([x if x != "8" else "16" for x in base],                    # T 다름
                [x if x != str(data) else str(tmp_path) for x in base]):    # data_root 다름
        with pytest.raises(SystemExit) as e:
            R.main(bad)
        assert e.value.code == 3
    other = tmp_path / "other" / "vjepa2-vitl-fpc64-256"; other.mkdir(parents=True)   # 이름 (basename) 은 같고 경로가 다른 checkpoint
    with pytest.raises(SystemExit):
        R.main([x if x != str(mk) else str(other) for x in base])
    lst2 = tmp_path / "l2.csv"; lst2.write_text("video,label,scene,pair,condition,difficulty\nV/1.mp4,0,s,1,c,Easy\nV/0.mp4,1,s,1,c,Easy\n")   # 같은 id, 다른 순서
    with pytest.raises(SystemExit):
        R.main([x if x != str(lst) else str(lst2) for x in base])
    c = json.load(open(ex / "condition.json")); c["eps"] = 1e-3                       # condition 의 어느 칸이든 다르면
    (ex / "condition.json").write_text(json.dumps(c))
    with pytest.raises(SystemExit):
        R.main(base)


def test_report_checks_arm_condition_before_reading(tmp_path, monkeypatch):
    """report 는 arm 의 condition.json (checkpoint fingerprint·목록 sha·T…) 이 지금 조건과 다르면 점수를 읽지 않고 exit 3."""
    base, mk, data, lst, ex, ap = _b7_dirs(tmp_path)
    (ex / "scores.jsonl").write_text('{"id": "V/0.mp4", "score": 1.0}\n{"id": "V/1.mp4", "score": 0.0}\n')
    rec = tmp_path / "record"; arm = "js_k2_p1_q1_fd1e-2"
    W = _mat(6, 2 * 3 * 4 * 4, torch.tensor([5.0, 3.0, 2.0, 1.0, 0.5, 0.2])).float()
    monkeypatch.setattr(A, "load_model", lambda key, dev: (Lin(W), lambda fr: fr))
    monkeypatch.setattr(A, "read_clip", lambda root, name, T, fps, stride, window: (torch.randn(2, 3, 4, 4), {"frames": [0, 1]}))
    am = ["--data_root", str(data), "--list", str(lst), "--model_key", str(mk), "--record_dir", str(rec), "--T", "8", "--device", "cpu",
          "--arms", arm]
    assert A.main(am) == 0
    rargs = ["--list", str(lst), "--exact", str(ex / "scores.jsonl"), "--exact_sv_dir", "", "--record_dir", str(rec), "--arms", arm,
             "--b7_approx_dir", str(ap), "--b7_ks", "", "--oracle_ks", "", "--eval_dir", str(tmp_path / "eval"),
             "--model_key", str(mk), "--data_root", str(data), "--T", "8", "--fps", "4"]
    R.main(rargs)                                                           # 같은 조건 → 표까지
    assert (tmp_path / "eval" / "B10_table.json").exists()
    (mk / "config.json").write_text('{"a": 2}')                             # 같은 경로·다른 가중치 → fingerprint 다름
    with pytest.raises(SystemExit) as e:
        R.main(rargs)
    assert e.value.code == 3


def test_grad_nonfinite_not_written(tmp_path, monkeypatch):
    base, rec, calls = _setup(tmp_path, monkeypatch, n=2, cls=Tanh)
    from utils_local.jepa_reward import jepa_grad
    real = jepa_grad.rsvd_topk_grad
    state = {"bad": True}

    def flaky(*aa, **kw):
        S, g, s = real(*aa, **kw)
        return (S, g * float("nan"), s) if state["bad"] else (S, g, s)
    monkeypatch.setattr(jepa_grad, "rsvd_topk_grad", flaky)
    arm = "js_k2_p1_q1_fd1e-2"
    assert A.main(base + ["--arms", arm, "--grad_n", "2"]) == 1
    assert A.read_done_csv(str(rec / arm / "grad_timing.csv")) == set()
    with open(rec / arm / "grad_timing.csv", "a") as f:                     # 손으로 쓴 nan 줄도 끝난 것으로 치지 않음
        f.write(f"V/0.mp4,{arm},0.1,0,nan,1,1,2,cpu,t\n")
    assert A.read_done_csv(str(rec / arm / "grad_timing.csv")) == set()
    state["bad"] = False
    assert A.main(base + ["--arms", arm, "--grad_n", "2"]) == 0
    assert A.read_done_csv(str(rec / arm / "grad_timing.csv")) == {"V/0.mp4", "V/1.mp4"}
