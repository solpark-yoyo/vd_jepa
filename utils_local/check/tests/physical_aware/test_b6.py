"""B6 (근사 JEPA-SCORE) 의 CPU 함수 시험: 순위 상관, top-k log 합, 목록 합치기, seed, rSVD 근사 (작은 선형 model)."""
import csv, json, math, os, subprocess, sys

import numpy as np
import torch

IDEA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, IDEA)

from utils_local.physical_aware import b6_approx as A  # noqa: E402
from utils_local.physical_aware import b6_report as R  # noqa: E402


def test_rankdata_ties_and_spearman():
    assert R.rankdata([10, 20, 20, 5]) == [2.0, 3.5, 3.5, 1.0]
    assert math.isclose(R.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    assert math.isclose(R.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
    assert math.isnan(R.spearman([1, 1, 1], [1, 2, 3]))


def test_top_logsum_sorts_and_clips():
    assert math.isclose(R.top_logsum([1.0, math.e, math.e ** 2], 2), 3.0)
    assert math.isclose(R.top_logsum([0.0, 1.0], 2, eps=1e-8), math.log(1e-8))


def test_seed_and_ks():
    assert A.seed_for(0, "a.mp4") == A.seed_for(0, "a.mp4") != A.seed_for(1, "a.mp4")
    assert A.seed_for(0, "a.mp4") != A.seed_for(0, "b.mp4")
    assert A.parse_ks("16,3,8,3") == [3, 8, 16]


def test_merge_lists_union_in_order(tmp_path):
    f = ["video", "label", "scene", "pair", "condition", "difficulty"]
    for name, vids in (("a.csv", ["v1", "v2"]), ("b.csv", ["v2", "v3"])):
        with open(tmp_path / name, "w", newline="") as g:
            w = csv.writer(g); w.writerow(f)
            for v in vids:
                w.writerow([v, "1", "s", "1", "c", "Easy"])
    rows, fields = R.merge_lists([tmp_path / "a.csv", tmp_path / "b.csv"])
    assert [r["video"] for r in rows] == ["v1", "v2", "v3"] and fields == f


class Lin(torch.nn.Module):
    """get_vision_features: x [B, T, 3, H, W] → tokens [B, 1, K] = W x (선형이라 J = W)."""
    def __init__(self, W):
        super().__init__(); self.W = W
    dtype = torch.float32

    def get_vision_features(self, x):
        return (x.reshape(x.shape[0], -1) @ self.W.T)[:, None, :]


def test_rsvd_topk_matches_exact_on_linear_model():
    torch.manual_seed(0)
    K, N, k = 12, 2 * 3 * 4 * 4, 3
    U, _ = torch.linalg.qr(torch.randn(K, K)); Vt, _ = torch.linalg.qr(torch.randn(N, K))
    s = torch.tensor([50.0, 20.0, 8.0] + [0.01] * (K - 3))  # 위 3 개가 뚜렷 → rSVD 가 거의 정확
    W = (U * s) @ Vt.T
    x = torch.randn(2, 2, 3, 4, 4)
    gens = [torch.Generator().manual_seed(A.seed_for(0, n)) for n in ("a", "b")]
    S, sig = A.rsvd_topk_score(Lin(W), x, k=k, p=2, q=1, gens=gens, eps_fd=1e-2)
    want = float(np.log([50.0, 20.0, 8.0]).sum())
    assert S.shape == (2,) and sig.shape == (2, k + 2)
    assert all(abs(float(v) - want) < 1e-2 for v in S)
    # 같은 seed → 같은 값 (batch 와 무관: 한 video 씩 해도 같음)
    S1, _ = A.rsvd_topk_score(Lin(W), x[1:], k=k, p=2, q=1, gens=[torch.Generator().manual_seed(A.seed_for(0, "b"))], eps_fd=1e-2)
    assert abs(float(S1[0]) - float(S[1])) < 1e-4


def test_report_merge_and_table(tmp_path):
    f = ["video", "label", "scene", "pair", "condition", "difficulty"]
    lst = tmp_path / "l.csv"; ex = tmp_path / "ex.jsonl"; sv = tmp_path / "sv"; sv.mkdir()
    ad = tmp_path / "ap"; (ad / "k=3").mkdir(parents=True)
    with open(lst, "w", newline="") as g:
        w = csv.writer(g); w.writerow(f)
        with open(ex, "w") as e, open(ad / "k=3" / "scores.jsonl", "w") as a:
            for i in range(4):
                for lab in ("1", "0"):
                    v = f"V/{i}_{lab}.mp4"; w.writerow([v, lab, f"s{i}", "1", "c", "Easy"])
                    sc = i + (5.0 if lab == "1" else 0.0)
                    e.write(json.dumps({"id": v, "score": sc}) + "\n")
                    np.save(sv / R.sv_name(v), np.array([3.0, 2.0, 1.0, 0.5], dtype=np.float32))
                    a.write(json.dumps({"id": v, "score": sc / 10, "sigmas": [3.0, 2.0, 1.0, 0.5, 0.1]}) + "\n")
    with open(ad / "k=3" / "timing.csv", "w") as t:   # timing 은 유한 score 가 있는 id 만 셈 (2026-11-17)
        t.write("id,k,total_s,peak_vram_mib\nV/0_1.mp4,3,2.0,1000\n")
    with open(tmp_path / "et.csv", "w") as t:
        t.write("id,total_s,peak_vram_mib\nV/0_1.mp4,50.0,5000\n")
    from utils_local.jepa_score import videos, vjepa2_score as V   # merge 는 B1 condition.json 을 봄
    json.dump({"model": "m", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "transform": "none", "transform_seed": 0, "eps": 1e-6,
               "preprocess": f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}"}, open(tmp_path / "condition.json", "w"))
    env = dict(os.environ, PYTHONPATH=IDEA)
    run = lambda *a: subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b6_report", *a], env=env, capture_output=True, text=True, check=True)
    run("merge", "--lists", str(lst), "--exact", str(ex), "--sv_dirs", str(sv), "--ks", "3", "--out_list", str(tmp_path / "m.csv"), "--out_exact", str(tmp_path / "m.jsonl"))
    m = [json.loads(l) for l in open(tmp_path / "m.jsonl")]
    assert len(m) == 8 and math.isclose(m[0]["exact_top"]["3"], math.log(6.0), rel_tol=1e-6)
    run("table", "--list", str(tmp_path / "m.csv"), "--exact", str(tmp_path / "m.jsonl"), "--approx_dir", str(ad), "--pairs_dir", str(tmp_path / "pd"),
        "--exact_timing", str(tmp_path / "et.csv"), "--ks", "3", "--out_prefix", str(tmp_path / "B6"))
    rows = json.load(open(tmp_path / "B6_table.json"))["rows"]
    assert [r["method"] for r in rows] == ["exact", "approx_k3"]
    a3 = rows[1]
    assert math.isclose(a3["spearman_vs_exact"], 1.0) and a3["auroc_all_videos"] == 1.0
    assert math.isclose(a3["sigma_relerr_median"], 0.0, abs_tol=1e-9) and math.isclose(a3["speedup_vs_exact"], 25.0)
    assert (tmp_path / "B6.png").exists() and (tmp_path / "B6_table.csv").exists()


def test_timing_at_batch_size():
    tm = [(1, 50.0, 5000.0), (2, 60.0, 9000.0), (2, 58.0, 9100.0)]
    assert R.timing_at(tm, 2) == (59.0, 9100.0, 2) and R.timing_at(tm, 1) == (50.0, 5000.0, 1)
    assert math.isnan(R.timing_at(tm, 4)[0])


def test_bytype_table_and_direction(tmp_path):
    f = ["video", "label", "scene", "pair", "condition", "difficulty"]
    lst = tmp_path / "l.csv"; ad = tmp_path / "ap" / "k=8"; ad.mkdir(parents=True)
    with open(lst, "w", newline="") as g, open(ad / "scores.jsonl", "w") as a:
        w = csv.writer(g); w.writerow(f)
        for i in range(6):
            for pr in ("1", "2"):
                for lab in ("1", "0"):
                    v = f"V/{i}_{pr}_{lab}.mp4"; cond = "solidity" if i % 2 else "permanence"
                    w.writerow([v, lab, f"s{i}", pr, cond, "Easy" if i < 3 else "Hard"])
                    a.write(json.dumps({"id": v, "score": 10.0 + i + (1.0 if lab == "0" else 0.0)}) + "\n")  # 위반이 높음
    with open(ad / "timing.csv", "w") as t:
        t.write("id,k,total_s,peak_vram_mib,batch_size\nV/0_1_1.mp4,8,1.5,6600,2\n")
    env = dict(os.environ, PYTHONPATH=IDEA)
    subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b6_report", "bytype", "--list", str(lst), "--approx_dir", str(tmp_path / "ap"),
                    "--pairs_dir", str(tmp_path / "pd"), "--ks", "8", "--out_prefix", str(tmp_path / "M")], env=env, check=True, capture_output=True)
    d = json.load(open(tmp_path / "M_bytype.json"))
    al = [r for r in d["rows"] if r["group"] == "all"][0]
    assert al["direction"] == "Impossible" and al["n_pairs"] == 12 and al["pairs_possible_gt_impossible"] == 0
    assert al["n_scene_complete"] == 6 and al["scene_possible_gt"] == 0 and math.isclose(al["mean_diff"], -1.0)
    assert al["timing_batch"] == 2 and al["time_s_per_video"] == 1.5
    assert {r["value"] for r in d["rows"] if r["group"] == "condition"} == {"solidity", "permanence"}
    assert any(r["value"] == "solidity|Hard" for r in d["rows"]) and (tmp_path / "M.png").exists()


def test_null_score_not_done(tmp_path):
    """2026-11-17 Codex r2: score null (못 읽은 video·유한하지 않은 score) 은 끝난 것이 아님 → measure·b6_approx 가 다시 잼."""
    import json as _json
    from utils_local.jepa_score import measure as _M
    (tmp_path / "scores.jsonl").write_text(_json.dumps({"id": "a", "score": 1.0}) + "\n" + _json.dumps({"id": "b", "score": None}) + "\n"
                                           + _json.dumps({"id": "c", "score": None, "error": "x"}) + "\n")
    (tmp_path / "scores_s1of2.jsonl").write_text(_json.dumps({"id": "b", "score": 2.0}) + "\n")
    assert _M.read_done(str(tmp_path)) == {"a", "b"}
    assert _M.is_finite_score(0.0) and not _M.is_finite_score(None) and not _M.is_finite_score(float("nan")) and not _M.is_finite_score(True)
    import inspect
    from utils_local.physical_aware import b6_approx as _A
    assert "is_finite_score(r.get(\"score\"))" in inspect.getsource(_A.main)


def test_read_best_prefers_finite(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"id": "a", "score": None}) + "\n" + json.dumps({"id": "a", "score": 2.0}) + "\n"
                 + json.dumps({"id": "b", "score": 1.0}) + "\n" + json.dumps({"id": "b", "score": None}) + "\n" + '{"id": "c", "sc')
    b = R.read_best(str(p))
    assert b["a"]["score"] == 2.0 and b["b"]["score"] == 1.0 and "c" not in b


def _b1_dir(d, rows, cond=None):
    d.mkdir(parents=True); (d / "sv").mkdir()
    cond = cond or {"model": "m", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "transform": "none", "transform_seed": 0,
                    "eps": 1e-6, "preprocess": "x"}
    json.dump(cond, open(d / "condition.json", "w"))
    with open(d / "scores.jsonl", "w") as f:
        for i, s in rows:
            f.write(json.dumps({"id": i, "score": s}) + "\n")
            np.save(d / "sv" / R.sv_name(i), np.array([2.0, 1.0] if s is not None else [9.0, 9.0], dtype=np.float32))
    return d


def test_merge_takes_finite_and_checks_conditions(tmp_path, monkeypatch):
    from utils_local.jepa_score import videos, vjepa2_score as V
    pre = f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}"
    base = {"model": "m", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "transform": "none", "transform_seed": 0, "eps": 1e-6, "preprocess": pre}
    a = _b1_dir(tmp_path / "a", [("v1", None), ("v2", 1.0)], base)
    b = _b1_dir(tmp_path / "b", [("v1", 3.0)], base)
    lst = tmp_path / "l.csv"; lst.write_text("video,label,scene,pair,condition,difficulty\nv1,1,s,1,c,E\nv2,0,s,1,c,E\n")
    args = ["merge", "--lists", str(lst), "--exact", str(a / "scores.jsonl"), str(b / "scores.jsonl"), "--sv_dirs", str(a / "sv"), str(b / "sv"),
            "--ks", "1", "--out_list", str(tmp_path / "m.csv"), "--out_exact", str(tmp_path / "m.jsonl"), "--model", "m", "--T", "8", "--fps", "4", "--window", "center"]
    R.main(args)
    m = {json.loads(l)["id"]: json.loads(l) for l in open(tmp_path / "m.jsonl")}
    assert m["v1"]["score"] == 3.0 and math.isclose(m["v1"]["exact_top"]["1"], math.log(2.0), rel_tol=1e-6)   # b 의 유한 score·그 sv
    import pytest
    with pytest.raises(SystemExit):
        R.main(args[:-6] + ["--model", "other", "--T", "8", "--fps", "4"])            # 근사와 다른 model
    json.dump({**base, "transform": "reverse"}, open(b / "condition.json", "w"))
    with pytest.raises(SystemExit):
        R.main(args)                                                                     # B1 폴더끼리 다른 조건


def test_timing_skips_truncated_and_dedups(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("id,k,total_s,peak_vram_mib,batch_size,device,gpu\na,3,2.0,100,2,cuda,G\na,3,4.0,100,2,cuda,G\nb,3,1.0,50,1,cuda,G\nc,3,9.\n")
    m = R.read_timing_map([str(p)], k=3)
    assert m[("a", 2)][1] == 4.0 and ("b", 1) in m and len(m) == 2
    assert sorted(R.read_timing([str(p)], k=3, ids={"a"})) == [(2, 4.0, 100.0)]
    ex = {("a", 2): (2, 40.0, 1.0, "cuda|G"), ("b", 1): (1, 10.0, 1.0, "cuda|H")}
    te, ta, n, hw = R.matched_timing(ex, m, 2)
    assert (te, ta, n, hw) == (40.0, 4.0, 1, "cuda|G")
    assert R.matched_timing(ex, m, 1)[2] == 0                                            # 다른 GPU 는 맞대지 않음


def test_row_for_drops_nonfinite():
    meta = {f"v{i}": {"label": "1" if i % 2 else "0"} for i in range(5)}
    exact = {f"v{i}": {"score": float(i)} for i in range(5)}
    exact["v4"]["score"] = float("nan")
    sc = {"v0": 0.0, "v1": 1.0, "v2": float("nan"), "v3": 3.0, "v4": 4.0}
    r = R.row_for("x", sc, exact, meta, "/nope", "/nope", [], 1)
    assert r["n_common_with_exact"] == 3 and math.isclose(r["spearman_vs_exact"], 1.0)
    assert r["n_videos"] == 4   # AUROC·개수는 이 방법의 유한 score 전체 (v4 는 정확이 NaN 이어도 들어감; Codex r2)
    assert math.isclose(r["auroc_all_videos"], R.auroc([1.0, 3.0], [0.0, 4.0]))


def test_overall_verdict_keeps_undecidable():
    assert R.overall_verdict(["아니오", "예"]) == "예"
    assert R.overall_verdict(["아니오", "판단 불가"]) == "판단 불가"
    assert R.overall_verdict(["아니오", None]) == "판단 불가" and R.overall_verdict([]) == "판단 불가"
    assert R.overall_verdict(["아니오", "아니오"]) == "아니오"


def test_b6_approx_args_and_rank():
    import pytest
    for bad in (["--batch_size", "0"], ["--p", "-1"], ["--q", "-1"], ["--eps_fd", "0"]):
        with pytest.raises(SystemExit):
            A.parse(["--data_root", "d", "--list", "l", "--model_key", "m", "--out", "o", *bad])
    W = torch.randn(4, 2 * 3 * 2 * 2)
    x = torch.randn(1, 2, 3, 2, 2)
    S, sig = A.rsvd_topk_score(Lin(W), x, k=3, p=5, q=1, gens=[torch.Generator().manual_seed(0)], eps_fd=1e-2)
    assert sig.shape == (1, 4)                                                            # r = min(k + p, K)
    with pytest.raises(ValueError):
        A.rsvd_topk_score(Lin(W), x, k=5, p=0, q=1)


def test_b6_approx_condition_batch_legacy(tmp_path):
    a = A.parse(["--data_root", str(tmp_path), "--list", "l", "--model_key", "m", "--out", str(tmp_path), "--batch_size", "2"])
    old = {"model": "m", **{k: getattr(a, k) for k in A.COND_KEYS if k != "batch_size"}, "preprocess": None}
    from utils_local.jepa_score import videos, vjepa2_score as V
    old["preprocess"] = f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}"
    json.dump(old, open(tmp_path / "condition.json", "w")); json.dump({"batch_size": 2}, open(tmp_path / "args.json", "w"))
    assert A.check_condition(a) == {} and json.load(open(tmp_path / "condition.json"))["batch_size"] == 2   # 옛 폴더: args 로 채움
    a1 = A.parse(["--data_root", str(tmp_path), "--list", "l", "--model_key", "m", "--out", str(tmp_path), "--batch_size", "1"])
    assert A.check_condition(a1) == {"batch_size": (2, 1)}                                # 다른 batch 로 이어 쓰기 거절


def test_b6_approx_nonfinite_is_incomplete(tmp_path, monkeypatch):
    """2026-11-17 Codex r1: 유한하지 않은 근사 score 는 끝난 것이 아님 → exit 3·progress incomplete, 다시 실행하면 그 video 만."""
    data = tmp_path / "data"; data.mkdir(); mk = tmp_path / "model"; mk.mkdir(); (mk / "config.json").write_text("{}")
    lst = tmp_path / "l.csv"; lst.write_text("video\na.mp4\nb.mp4\n")
    monkeypatch.setattr(A.V, "load_vjepa2", lambda *a, **k: None)
    monkeypatch.setattr(A.V, "load_processor", lambda *a, **k: None)
    monkeypatch.setattr(A.V, "preprocess", lambda proc, fr: torch.zeros(2, 3, 2, 2))
    monkeypatch.setattr(A.videos, "read_clip", lambda *a, **k: (None, {"frames": [0, 1]}))
    seen = []
    def fake(model, xs, k=3, p=2, q=1, gens=None, eps_fd=1e-3, eps=1e-8):
        n = xs.shape[0]; seen.append(n)
        S = torch.tensor([float("nan") if len(seen) == 1 and j == n - 1 else 1.0 for j in range(n)], dtype=torch.float64)
        return S, torch.ones(n, k + p)
    monkeypatch.setattr(A, "rsvd_topk_score", fake)
    out = tmp_path / "o"
    argv = ["--data_root", str(data), "--list", str(lst), "--model_key", str(mk), "--out", str(out), "--ks", "3", "--batch_size", "2", "--device", "cpu"]
    monkeypatch.chdir(tmp_path)
    assert A.main(argv) == A.INCOMPLETE
    pr = json.load(open(out / "progress.json"))
    assert pr["status"] == "incomplete" and pr["missing"] == ["b.mp4"]
    assert A.main(argv) == 0 and seen == [2, 2]          # b 만 다시 기록하되 처음과 같은 묶음 (a, b) 으로 계산 (Codex r2)
    rows = [json.loads(l) for l in open(out / "k=3" / "scores.jsonl")]
    assert [r["id"] for r in rows] == ["a.mp4", "b.mp4", "b.mp4"] and [r["batch"] for r in rows] == [2, 2, 2]
    assert os.path.exists(out / "source.json")


def test_merge_checks_sources(tmp_path):
    from utils_local.jepa_score import videos, vjepa2_score as V
    pre = f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}"
    cond = {"model": "m", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "transform": "none", "transform_seed": 0, "eps": 1e-6, "preprocess": pre}
    mk = tmp_path / "m"; mk.mkdir(); (mk / "config.json").write_text("{}")
    mk2 = tmp_path / "m2"; mk2.mkdir(); (mk2 / "config.json").write_text('{"x": 1}')
    data = tmp_path / "data"; data.mkdir()
    a = _b1_dir(tmp_path / "a", [("v1", 1.0)], cond)
    json.dump({"data_root": str(data), "model_key": str(mk)}, open(a / "args.json", "w"))      # 옛 폴더: args.json 경로
    b = _b1_dir(tmp_path / "b", [("v2", 2.0)], cond)
    from utils_local.jepa_score.measure import model_fingerprint
    json.dump({"data_root": str(data), "model_key": str(mk), "model_fingerprint": model_fingerprint(str(mk))}, open(b / "source.json", "w"))
    assert R.check_exact_sources([a / "scores.jsonl", b / "scores.jsonl"], str(mk), str(data)) == []
    bad = R.check_exact_sources([a / "scores.jsonl", b / "scores.jsonl"], str(mk2), str(data))
    assert len(bad) == 2                                                                   # 경로·fingerprint 둘 다 다름
    assert len(R.check_exact_sources([a / "scores.jsonl"], str(mk), str(tmp_path))) == 1    # data_root 다름
