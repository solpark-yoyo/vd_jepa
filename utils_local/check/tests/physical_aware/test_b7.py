"""B7 (근사 VJS 타당성) 의 CPU 함수 시험: Kendall, Cohen κ, scene 잔차, 짝 diff, 경향 결론, top-k 겹침, seed 복사, analyze 판정."""
import csv, json, math, os, subprocess, sys

IDEA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, IDEA)

from utils_local.physical_aware import b7_report as B  # noqa: E402


def _pre():
    """measure 가 condition.json 에 적는 preprocess (seed 는 실행 조건 전체를 비교)."""
    from utils_local.jepa_score import measure as M
    return M.condition_of(M.parse(["--data_root", ".", "--model_key", "m", "--out", "."]))["preprocess"]


def test_kendall_and_kappa():
    assert math.isclose(B.kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]), 1.0)
    assert math.isclose(B.kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
    assert math.isclose(B.kendall_tau_b([1, 2, 3], [1, 3, 2]), 1 / 3)
    assert math.isclose(B.cohen_kappa([True, False, True, False], [True, False, True, False]), 1.0)
    assert math.isclose(B.cohen_kappa([True, True, False, False], [True, False, True, False]), 0.0)
    assert B.cohen_kappa([True, True], [True, True]) == 1.0


def test_residual_pairs_trend_overlap():
    meta = {"a": {"scene": "s1", "pair": "1", "label": "1"}, "b": {"scene": "s1", "pair": "1", "label": "0"},
            "c": {"scene": "s2", "pair": "1", "label": "1"}, "d": {"scene": "s2", "pair": "1", "label": "0"}}
    s = {"a": 3.0, "b": 1.0, "c": 10.0, "d": 12.0}
    r = B.scene_residual(list(meta), meta, s)
    assert r == {"a": 1.0, "b": -1.0, "c": -1.0, "d": 1.0}
    assert B.pair_diffs(meta, s) == {("s1", "1"): 2.0, ("s2", "1"): -2.0}
    assert B.trend_call({"mean_diff": 0.5, "pair_sign_p": 0.01}) == (True, "Possible")
    assert B.trend_call({"mean_diff": -0.5, "pair_sign_p": 0.5}) == (False, "Impossible")
    x = {i: v for i, v in zip("abcdef", [1, 2, 3, 4, 5, 6])}; y = {i: v for i, v in zip("abcdef", [6, 5, 4, 3, 2, 1])}
    assert B.topk_overlap(list(x), x, x, 2) == 2 and B.topk_overlap(list(x), x, y, 2) == 0


def _case(tmp, n_scene=6):
    f = ["video", "label", "scene", "pair", "condition", "difficulty"]
    lst = tmp / "l.csv"; ex = tmp / "ex" ; ex.mkdir(); ap = tmp / "ap"
    for k in (3, 8):
        (ap / f"k={k}").mkdir(parents=True)
    with open(lst, "w", newline="") as g, open(ex / "scores.jsonl", "w") as e:
        w = csv.writer(g); w.writerow(f)
        aps = {k: open(ap / f"k={k}" / "scores.jsonl", "w") for k in (3, 8)}
        for i in range(n_scene):
            for pr in ("1", "2"):
                for lab in ("1", "0"):
                    v = f"V/{i}_{pr}_{lab}.mp4"; w.writerow([v, lab, f"s{i}/x", pr, "solidity", "Easy"])
                    full = 100.0 * i + 10 * int(pr) + (5.0 if lab == "1" else 0.0)  # 타당이 늘 높음
                    e.write(json.dumps({"id": v, "score": full}) + "\n")
                    aps[3].write(json.dumps({"id": v, "score": full / 10}) + "\n")               # 순서·방향 같음
                    aps[8].write(json.dumps({"id": v, "score": full / 10 - (1.0 if lab == "1" else 0.0)}) + "\n")  # 짝 방향 뒤집힘
        for h in aps.values():
            h.close()
    ids = [r["video"] for r in csv.DictReader(open(lst))]
    for k in (3, 8):
        (ap / f"k={k}" / "timing.csv").write_text("id,k,total_s,peak_vram_mib,batch_size\n" + "".join(f"{i},{k},1.0,6000,2\n" for i in ids)
                                                 + f"x,{k},9.0,6000,2\n")      # 목록 밖 id 는 시간에 안 들어감
    (ex / "timing.csv").write_text("id,total_s,peak_vram_mib,batch_size\n" + "".join(f"{i},58.0,9000,2\n" for i in ids))
    return lst, ex, ap


def test_analyze_verdict_per_k(tmp_path):
    lst, ex, ap = _case(tmp_path)
    env = dict(os.environ, PYTHONPATH=IDEA)
    subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b7_report", "analyze", "--list", str(lst), "--exact", str(ex / "scores.jsonl"),
                    "--approx_dir", str(ap), "--ks", "3,8", "--exact_timing", str(ex / "timing.csv"), "--out_prefix", str(tmp_path / "B7")],
                   env=env, check=True, capture_output=True)
    d = json.load(open(tmp_path / "B7_table.json"))
    c3, c8 = d["criterion"]["k3"], d["criterion"]["k8"]
    assert c3["verdict"] == "예" and c3["b_pair_agreement"] == 1.0 and c3["c_pass"]
    assert c8["verdict"] == "아니오" and c8["b_pair_agreement"] == 0.0 and not c8["c_pass"]
    full = d["trend"][0]
    assert full["trend_significant"] and full["trend_direction"] == "Possible" and full["frac_pairs_possible_gt"] == 1.0
    assert d["verdict"] == "예" and math.isclose(d["trend"][1]["speedup_vs_full"], 58.0)
    o3 = [o for o in d["order"] if o["k"] == 3 and o["group"] == "Possible"][0]
    assert math.isclose(o3["spearman"], 1.0) and math.isclose(o3["spearman_scene_resid"], 1.0) and o3["top5_overlap"] == 5
    assert (tmp_path / "B7.png").exists() and (tmp_path / "B7_pairdiff.png").exists()


def test_seed_copies_only_same_condition(tmp_path):
    lst, ex, _ = _case(tmp_path, n_scene=2)
    cond = {"model": "m", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "transform": "none", "transform_seed": 0, "eps": 1e-6, "preprocess": _pre()}
    (ex / "condition.json").write_text(json.dumps(cond))
    other = tmp_path / "other"; other.mkdir()
    (other / "condition.json").write_text(json.dumps(dict(cond, T=16)))
    (other / "scores.jsonl").write_text(json.dumps({"id": "V/0_1_1.mp4", "score": -1.0}) + "\n")
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=IDEA)
    run = lambda T=8: subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b7_report", "seed", "--list", str(lst), "--src_dirs", str(ex),
                                      str(other), "--out", str(out), "--model", "m", "--T", str(T), "--fps", "4"],
                                     env=env, capture_output=True, text=True)
    assert run().returncode == 0 and run().returncode == 0  # 두 번째는 이어 하기 (복사 0)
    rows = [json.loads(l) for l in open(out / "scores.jsonl")]
    assert len(rows) == 8 and all(r["score"] >= 0 for r in rows) and json.load(open(out / "condition.json"))["T"] == 8
    assert len(open(out / "timing.csv").read().strip().splitlines()) == 9  # 목록 id 8 개 + header (목록 밖 x 는 안 함)
    assert run(16).returncode != 0                                        # out 의 조건 (T=8) 과 다른 실행 조건이면 멈춤


def test_seed_intended_condition_null_and_truncated(tmp_path):
    """실행 조건 (T=16) 과 같은 원본만 복사 (out 이 비었을 때 첫 원본 T=8 을 따르지 않음), score null 은 끝난 것이 아님, 잘린 마지막 줄은 떼어 냄."""
    lst, ex, _ = _case(tmp_path, n_scene=1)
    cond = {"model": "m", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "transform": "none", "transform_seed": 0, "eps": 1e-6, "preprocess": _pre()}
    (ex / "condition.json").write_text(json.dumps(cond))
    t16 = tmp_path / "t16"; t16.mkdir()
    (t16 / "condition.json").write_text(json.dumps(dict(cond, T=16)))
    ids = [r["video"] for r in csv.DictReader(open(lst))]
    (t16 / "scores.jsonl").write_text("".join(json.dumps({"id": i, "score": 1.0 + n}) + "\n" for n, i in enumerate(ids)))
    out = tmp_path / "out"; out.mkdir()
    (out / "scores.jsonl").write_text(json.dumps({"id": ids[0], "score": None}) + "\n" + '{"id": "' + ids[1][:5])   # null + 잘린 줄
    env = dict(os.environ, PYTHONPATH=IDEA)
    r = subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b7_report", "seed", "--list", str(lst), "--src_dirs", str(ex), str(t16),
                        "--out", str(out), "--model", "m", "--T", "16", "--fps", "4"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.load(open(out / "condition.json"))["T"] == 16
    sc = B.read_jsonl(str(out / "scores.jsonl"))
    assert all(B.fin(sc[i]["score"]) for i in ids) and sc[ids[0]]["score"] == 1.0            # null 이던 id 도 복사됨 (마지막 줄이 이김)
    assert all(json.loads(l) for l in open(out / "scores.jsonl"))                            # 모든 줄이 읽힘
    assert len(list(out.glob("scores.jsonl.partial_*"))) == 1


def test_analyze_incomplete_and_tie_agreement(tmp_path):
    lst, ex, ap = _case(tmp_path)
    ids = [r["video"] for r in csv.DictReader(open(lst))]
    lines = open(ap / "k=3" / "scores.jsonl").read().splitlines()
    (ap / "k=3" / "scores.jsonl").write_text("\n".join(lines[:4]) + "\n")                    # 4/24 만 → 판단 불가
    m = {i: json.loads(l)["score"] for i, l in zip(ids, open(ap / "k=8" / "scores.jsonl").read().splitlines())}
    for i in ids:                                                                           # k=8: 짝 diff 모두 0 (동률)
        if i.endswith("_1.mp4"):
            m[i] = m[i.replace("_1.mp4", "_0.mp4")]
    (ap / "k=8" / "scores.jsonl").write_text("".join(json.dumps({"id": i, "score": v}) + "\n" for i, v in m.items()))
    env = dict(os.environ, PYTHONPATH=IDEA)
    subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b7_report", "analyze", "--list", str(lst), "--exact", str(ex / "scores.jsonl"),
                    "--approx_dir", str(ap), "--ks", "3,8", "--out_prefix", str(tmp_path / "B7")], env=env, check=True, capture_output=True)
    d = json.load(open(tmp_path / "B7_table.json"))
    assert d["criterion"]["k3"]["verdict"] == "판단 불가" and not d["criterion"]["k3"]["complete"]
    assert d["criterion"]["k8"]["b_pair_agreement"] == 0.0 and d["trend"][2]["pair_direction_n"] == 12   # 동률 짝도 모두 셈 (0 ≠ +1)
    assert d["verdict"] == "판단 불가"


def test_hist_bins_counts_and_files(tmp_path):
    e = B.hist_bins([0.0, 1.0, 2.0, 4.0], nb=4)
    assert e == [0.0, 1.0, 2.0, 3.0, 4.0] and B.hist_counts([0.0, 1.0, 2.0, 4.0, 3.99], e) == [1, 1, 1, 2]
    lst, ex, ap = _case(tmp_path)
    env = dict(os.environ, PYTHONPATH=IDEA)
    subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b7_report", "analyze", "--list", str(lst), "--exact", str(ex / "scores.jsonl"),
                    "--approx_dir", str(ap), "--ks", "3,8", "--out_prefix", str(tmp_path / "B7")], env=env, check=True, capture_output=True)
    for n in ("B7_hist", "B7_hist_scene_centered"):
        assert (tmp_path / "eval" / f"{n}.png").exists()
        rows = list(csv.DictReader(open(tmp_path / "eval" / f"{n}_bins.csv")))
        full = [r for r in rows if r["method"] == "full" and r["bin_lo"] != "mean"]
        assert sum(int(r["count_possible"]) for r in full) == 12 and sum(int(r["count_impossible"]) for r in full) == 12
    cen = [r for r in csv.DictReader(open(tmp_path / "eval" / "B7_hist_scene_centered_bins.csv")) if r["method"] == "full" and r["bin_lo"] == "mean"][0]
    assert float(cen["auroc"]) == 0.75  # 잔차: 타당 {-2.5, 7.5}, 위반 {-7.5, 2.5} → 3/4


# ---------------------------------------------------------------- 2026-11-17 Codex r2
def test_seed_full_condition_excludes_other_transform(tmp_path):
    """실행 조건 4 개가 같아도 transform·preprocess 등이 다르면 복사하지 않음 (measure 가 뒤에 기본 조건으로 돎)."""
    lst, ex, _ = _case(tmp_path, n_scene=1)
    cond = {"model": "m", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "transform": "shuffle", "transform_seed": 0, "eps": 1e-6,
            "preprocess": _pre()}
    (ex / "condition.json").write_text(json.dumps(cond))
    old = tmp_path / "old"; old.mkdir()
    (old / "condition.json").write_text(json.dumps({k: v for k, v in cond.items() if k != "preprocess"} | {"transform": "none"}))
    (old / "scores.jsonl").write_text(open(ex / "scores.jsonl").read())
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b7_report", "seed", "--list", str(lst), "--src_dirs", str(ex), str(old),
                        "--out", str(out), "--model", "m", "--T", "8", "--fps", "4"], env=dict(os.environ, PYTHONPATH=IDEA), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert not (out / "scores.jsonl").exists() and r.stdout.count("건너뜀") == 2


def test_repair_tail_keeps_whole_last_line(tmp_path):
    p = tmp_path / "scores.jsonl"
    p.write_text(json.dumps({"id": "a", "score": 1.0}) + "\n" + json.dumps({"id": "b", "score": 2.0}))   # 온전한 줄, newline 만 없음
    assert B.repair_tail(str(p)) and p.read_text().endswith("\n") and len(B.read_jsonl(str(p))) == 2
    assert not list(tmp_path.glob("*.partial_*"))
    t = tmp_path / "timing.csv"
    t.write_text("id,total_s\na,1.0\nb,2")                        # 열 수가 같으면 온전
    assert B.repair_tail(str(t)) and t.read_text() == "id,total_s\na,1.0\nb,2\n"
    t.write_text("id,total_s\na,1.0\nb")                          # 잘린 줄 → 떼어 냄
    assert B.repair_tail(str(t)) and t.read_text() == "id,total_s\na,1.0\n" and len(list(tmp_path.glob("timing.csv.partial_*"))) == 1


def test_seed_counts_have_after_repair(tmp_path):
    """out 의 마지막 줄 (유한 score, newline 없음) 은 고친 뒤 끝난 것으로 셈 → 다시 복사하지 않음."""
    lst, ex, _ = _case(tmp_path, n_scene=1)
    cond = {"model": "m", "T": 8, "fps": 4.0, "stride": 0, "window": "center", "transform": "none", "transform_seed": 0, "eps": 1e-6, "preprocess": _pre()}
    (ex / "condition.json").write_text(json.dumps(cond))
    ids = [r["video"] for r in csv.DictReader(open(lst))]
    out = tmp_path / "out"; out.mkdir()
    (out / "scores.jsonl").write_text(json.dumps({"id": ids[0], "score": 7.0}))
    r = subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b7_report", "seed", "--list", str(lst), "--src_dirs", str(ex),
                        "--out", str(out), "--model", "m", "--T", "8", "--fps", "4"], env=dict(os.environ, PYTHONPATH=IDEA), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in open(out / "scores.jsonl")]
    assert len(rows) == len(ids) and [x["score"] for x in rows if x["id"] == ids[0]] == [7.0]


def test_malformed_pairs_incomplete(tmp_path):
    meta = {"a": {"scene": "s", "pair": "1", "label": "1"}, "b": {"scene": "s", "pair": "1", "label": "0"},
            "c": {"scene": "s", "pair": "2", "label": "1"},                                          # 상대 없음
            "d": {"scene": "t", "pair": "1", "label": "1"}, "e": {"scene": "t", "pair": "1", "label": "1"}, "f": {"scene": "t", "pair": "1", "label": "0"}}
    exp = B.expected_pairs(meta)
    assert exp == [("s", "1"), ("s", "2"), ("t", "1")]
    c = B.completeness(meta, {i: 1.0 for i in meta}, exp)
    assert not c["complete"] and c["n_malformed_pairs"] == 2 and c["n_missing_pairs"] == 2


def test_common_timing_same_hardware():
    tms = [{"a": (2, 10.0, 1.0, "cuda|4090"), "b": (2, 20.0, 1.0, "cuda|H100"), "c": (2, 30.0, 1.0, "cuda|4090")},
           {"a": (2, 1.0, 1.0, "cuda|4090"), "b": (2, 2.0, 1.0, "cuda|4090"), "c": (2, 3.0, 1.0, "cuda|4090")}]
    sel, n, hw = B.common_timing_hw(tms, ["a", "b", "c"], 2)
    assert n == 2 and hw == "cuda|4090" and [x[1] for x in sel[0]] == [10.0, 30.0]          # b 는 정확·근사 하드웨어가 달라 빠짐
