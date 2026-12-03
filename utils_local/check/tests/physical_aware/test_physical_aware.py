"""TODO 261105 주제 B 의 목록·판정 code 시험 (CPU, 합성 data, 수 초)."""
import csv, json, os, random, subprocess, sys

IDEA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def run(mod, *args, check=True):
    env = dict(os.environ, PYTHONPATH=IDEA)
    return subprocess.run([sys.executable, "-m", mod, *args], env=env, capture_output=True, text=True, check=check)


def write_case(tmp, n_scene, score):
    """scene 마다 4 video (pair 1·2 × 타당·위반). score(scene_i, pair, label) -> float or None."""
    lst, sc = tmp / "list.csv", tmp / "scores.jsonl"
    with open(lst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "label", "scene", "pair", "condition", "difficulty"])
        with open(sc, "w") as g:
            for i in range(n_scene):
                for pr in ("1", "2"):
                    for lab in ("1", "0"):
                        v = f"v{i}_{pr}_{lab}.mp4"
                        w.writerow([v, lab, f"g/{i}/e", pr, "solidity" if i % 2 else "permanence", "Easy"])
                        s = score(i, pr, lab)
                        g.write(json.dumps({"id": v, "score": s, "frame_diff": 1.0, "png_bpp": 2.0 + (lab == "1")}) + "\n")
    return lst, sc


def b2(tmp, lst, sc, rc=0):
    out = tmp / "b2.json"
    p = run("utils_local.physical_aware.b2_compare", "--list", str(lst), "--scores", str(sc), "--out", str(out), "--n_boot", "200", check=False)
    assert p.returncode == rc, p.stderr
    return json.loads(open(out).read())  # 표준 JSON (NaN 없음) 이어야 읽힘


def test_clear_effect_is_yes_and_sign(tmp_path):
    lst, sc = write_case(tmp_path, 40, lambda i, p, l: (10.0 if l == "1" else 0.0) + random.Random(i * 7 + int(p)).random())
    r = b2(tmp_path, lst, sc)
    assert r["verdict"] == "예" and r["reward_sign"] == 1 and r["pair_acc"] == 1.0 and r["directions_agree"]
    assert r["n_scene_complete"] == 40 and r["aux"]["nuisance_paired"]["png_bpp"]["pos_scene"] == 40


def test_no_effect_is_no(tmp_path):
    rng = random.Random(0)
    lst, sc = write_case(tmp_path, 40, lambda i, p, l: rng.gauss(0, 1))
    r = b2(tmp_path, lst, sc)
    assert r["verdict"] == "아니오" and r["reward_sign"] == 0


def test_direction_disagreement_is_no(tmp_path):
    # review round 1 의 반례: 63/100 scene 은 타당이 조금 높고 (p≈0.012), pooled AUROC 는 0.397 (반대 방향)
    def f(i, p, l):
        if i < 63:
            return 1.01 if l == "1" else 1.0
        return 0.0 if l == "1" else 2.0
    lst, sc = write_case(tmp_path, 100, f)
    r = b2(tmp_path, lst, sc)
    assert r["sign_p"] < 0.05 and abs(r["auroc"] - 0.3969) < 1e-3
    assert r["direction_sign_test"] == 1 and r["direction_auroc"] == -1 and not r["directions_agree"]
    assert r["verdict"] == "아니오" and r["reward_sign"] == 0


def test_incomplete_and_nonfinite_scenes_are_dropped(tmp_path):
    lst, sc = write_case(tmp_path, 10, lambda i, p, l: None if (i == 0 and l == "0" and p == "1") else (1.0 if l == "1" else 0.0))
    with open(sc, "a") as g:
        g.write('{"id": "v1_1_1.mp4", "sc')  # 끊긴 마지막 줄
    r = b2(tmp_path, lst, sc)
    assert r["n_scene_complete"] == 9 and r["n_scored"] == 39


def test_no_complete_quartet_is_no(tmp_path):
    # 모든 scene 에서 pair 2 가 빠지면 complete quartet 은 0 개 → '판단 불가', exit 6 (refine round 2·code round 1)
    lst, sc = write_case(tmp_path, 40, lambda i, p, l: None if p == "2" else (10.0 if l == "1" else 0.0))
    r = b2(tmp_path, lst, sc, rc=6)
    assert r["n_scene_complete"] == 0 and r["verdict"] == "판단 불가" and r["reward_sign"] == 0


def test_b1_list_pairs_and_limit(tmp_path):
    meta = tmp_path / "metadata.csv"
    with open(meta, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["SceneIndex", "name", "file_name", "game_name", "condition", "env", "type", "occluder", "Difficulty", "Camera"])
        for s in range(3):
            for t in ("1_Possible", "1_Impossible", "2_Impossible", "2_Possible"):
                w.writerow([s, "x", f"Videos/{s}_{t}.mp4", "G", "solidity", "E", t, "None", "Easy", "Fixed"])
    out = tmp_path / "l.csv"
    run("utils_local.physical_aware.b1_list", "--meta", str(meta), "--out", str(out), "--limit_scenes", "2")
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 8 and {r["pair"] for r in rows} == {"1", "2"} and sum(r["label"] == "1" for r in rows) == 4


def test_b1_list_stratified(tmp_path):
    meta = tmp_path / "metadata.csv"
    with open(meta, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["SceneIndex", "name", "file_name", "game_name", "condition", "env", "type", "occluder", "Difficulty", "Camera"])
        for s in range(20):
            c = "solidity" if s < 14 else "permanence"   # 70 % / 30 %
            for t in ("1_Possible", "1_Impossible", "2_Impossible", "2_Possible"):
                w.writerow([s, "x", f"Videos/{s}_{t}.mp4", "G", c, "E", t, "None", "Easy", "Fixed"])
    out = tmp_path / "l.csv"
    run("utils_local.physical_aware.b1_list", "--meta", str(meta), "--out", str(out), "--n_scenes", "10", "--seed", "0")
    rows = list(csv.DictReader(open(out)))
    sc = {r["scene"]: r["condition"] for r in rows}
    assert len(sc) == 10 and sum(c == "solidity" for c in sc.values()) == 7 and len(rows) == 40
    run("utils_local.physical_aware.b1_list", "--meta", str(meta), "--out", str(tmp_path / "l2.csv"), "--n_scenes", "10", "--seed", "0")
    assert open(out).read() == open(tmp_path / "l2.csv").read()


def test_auroc_gap_boundary_inclusive(tmp_path):
    # 5 group × 2 scene, group 안 base 같음: scene 마다 타당 > 위반 (p ≈ 0.002), pooled AUROC 정확히 0.6 / 0.4
    for sign, au in ((1, 0.6), (-1, 0.4)):
        d = tmp_path / str(sign); d.mkdir()
        lst, sc = write_case(d, 10, lambda i, p, l: (i // 2) * 10.0 + (0.01 * sign if l == "1" else 0.0))
        r = b2(d, lst, sc)
        assert abs(r["auroc"] - au) < 1e-12 and r["directions_agree"] and r["verdict"] == "예" and r["reward_sign"] == sign


def test_b2_pairs_table_tests_and_plot(tmp_path):
    # 3 scene × 2 pair: pair 마다 타당 − 위반 = +1 (scene 2 pair 2 만 −1), scene 1 pair 2 위반 score 없음 (짝에서 빠짐)
    def f(i, p, l):
        if (i, p, l) == (1, "2", "0"):
            return None
        d = -1.0 if (i, p) == (2, "2") else 1.0
        return 5.0 + i + (d if l == "1" else 0.0)
    lst, sc = write_case(tmp_path, 3, f)
    out = tmp_path / "b2"
    run("utils_local.physical_aware.b2_pairs", "--list", str(lst), "--scores", str(sc), "--out_dir", str(out))
    rows = list(csv.DictReader(open(out / "B2_pairs.csv")))
    assert len(rows) == 5 and sorted(float(r["diff"]) for r in rows) == [-1.0, 1.0, 1.0, 1.0, 1.0]
    r = json.loads(open(out / "B2_pairs.json").read())
    assert r["n_pairs"] == 5 and r["n_pos"] == 4 and r["n_neg"] == 1 and abs(r["sign_p"] - 0.375) < 1e-9
    assert abs(r["wilcoxon_p"] - 0.375) < 1e-9  # 모든 |d| 동순위 → 부호 검정과 같음
    assert (out / "B2_pairs.png").stat().st_size > 0


def test_b2_pairs_wilcoxon_exact_matches_normal_scale():
    from utils_local.physical_aware.b2_pairs import wilcoxon_p
    p, w = wilcoxon_p([1, 2, 3, 4, 5, 6])  # 모두 양수: 정확 p = 2/64
    assert w == 21 and abs(p - 2 / 64) < 1e-12
    p2, _ = wilcoxon_p([float(i) for i in range(1, 41)])  # 정규 근사 (n > 25)
    assert p2 < 1e-6
    assert wilcoxon_p([0.0, 0.0])[0] != wilcoxon_p([0.0, 0.0])[0]  # 모두 0 → nan


def test_b2_pairs_scene_level_test(tmp_path):
    """2026-11-17 Codex r1: 같은 scene 의 두 짝을 독립으로 세지 않는 scene 단위 검정 (scene 마다 짝 diff 평균)."""
    def f(i, p, l):
        if (i, p, l) == (1, "2", "0"):
            return None
        d = -1.0 if (i, p) == (2, "2") else 1.0
        return 5.0 + i + (d if l == "1" else 0.0)
    lst, sc = write_case(tmp_path, 3, f)
    out = tmp_path / "b2"
    run("utils_local.physical_aware.b2_pairs", "--list", str(lst), "--scores", str(sc), "--out_dir", str(out))
    r = json.loads(open(out / "B2_pairs.json").read())
    # scene 0: [1, 1] → +, scene 1: [1] → +, scene 2: [1, −1] → 0 (평균 0)
    assert r["n_scenes"] == 3 and r["scene_n_pos"] == 2 and r["scene_n_neg"] == 0 and abs(r["scene_sign_p"] - 0.5) < 1e-12
    assert abs(r["sign_p"] - 0.375) < 1e-9  # 짝 독립 값은 그대로 (v1)


def _cov_setup(tmp_path, monkeypatch):
    from utils_local.physical_aware import b1_coverage as C
    import numpy as np
    calls = []
    def gray(path, size=128):
        calls.append(path); n = 300
        a = np.zeros((n, 4, 4), np.int16)
        if "_0" in os.path.basename(path):
            a[150:] = 50   # 위반 video 는 150 번째 frame 부터 다름
        return a
    monkeypatch.setattr(C, "gray_frames", gray)
    monkeypatch.setattr(C.videos, "probe", lambda p: {"n_frames": 300, "fps": 30.0})
    lst, _ = write_case(tmp_path, 2, lambda i, p, l: 1.0)
    return C, lst, calls


def test_b1_coverage_resume_drops_truncated_and_checks_condition(tmp_path, monkeypatch):
    C, lst, calls = _cov_setup(tmp_path, monkeypatch)
    out = tmp_path / "cov.csv"
    base = ["--list", str(lst), "--data_root", str(tmp_path), "--out", str(out), "--T", "8", "--fps", "4"]
    C.main(base)
    assert len(calls) == 8 and len(list(csv.DictReader(open(out)))) == 4
    summ = json.load(open(tmp_path / "cov_summary.json"))
    assert summ["pairs"] == 4 and summ["version"] == 2
    calls.clear(); C.main(base); assert calls == []                      # 같은 조건 → 모두 건너뜀
    txt = open(out).read().splitlines()
    open(out, "w").write("\n".join(txt[:-1] + [txt[-1].split(",")[0] + ",2"]) + "\n")   # 끊긴 마지막 줄
    calls.clear(); C.main(base)
    rows = list(csv.DictReader(open(out)))
    assert len(calls) == 2 and len(rows) == 4 and all(C.valid_row(r) for r in rows)   # 그 짝만 다시
    import pytest
    with pytest.raises(SystemExit):
        C.main(base[:-2] + ["--fps", "2"])                                 # 다른 조건 → 멈춤
    lst2 = tmp_path / "list2.csv"   # 목록이 줄면 요약도 그 짝만
    rr = list(csv.DictReader(open(lst)))
    with open(lst2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(r for r in rr if r["scene"] == "g/0/e")
    calls.clear(); C.main(["--list", str(lst2)] + base[2:])
    assert calls == [] and json.load(open(tmp_path / "cov_summary.json"))["pairs"] == 2


def _body(root, name):
    """몸통 shell 본체: shells/others/physical_aware/ (2026-11-18 옮김; shells/others/physical_aware/ 는 전달 script) 를 먼저 봄."""
    for d in (("shells", "others", "physical_aware"), ("shells", "common", "physical_aware")):
        p = os.path.join(root, *d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def test_b1b2_shell_rules():
    """B1: 목록 모든 video 에 유한 score 여야 예, B2: 유한 score 만 측정 완료·shard 병합은 유한 score 우선·입력 fingerprint 캐시."""
    sh = open(_body(IDEA, "full_vjs_measure_body.sh")).read()
    assert "${nmiss} == 0" in sh and 'source "${COMMON_DIR}/_paths.sh"' in sh
    sh2 = open(_body(IDEA, "full_vjs_separate_body.sh")).read()
    assert "math.isfinite(v)" in sh2 and "B2_inputs.json" in sh2 and 'exit 6' in sh2 and 'source "${COMMON_DIR}/_paths.sh"' in sh2
    assert "fin(r.get(\"score\")) or not fin(" in sh2


def test_b1_coverage_v1_file_is_recomputed(tmp_path, monkeypatch):
    """Codex r2: 조건 sidecar 가 없는 옛 csv 는 조건을 확인할 수 없으니 쓰지 않고 다시 잼; 개행 없이 끊긴 끝에 바로 붙이지 않음."""
    C, lst, calls = _cov_setup(tmp_path, monkeypatch)
    out = tmp_path / "cov.csv"
    base = ["--list", str(lst), "--data_root", str(tmp_path), "--out", str(out), "--T", "8", "--fps", "4"]
    C.main(base); os.remove(tmp_path / "cov_condition.json")
    calls.clear(); C.main(base)
    assert len(calls) == 8 and len(list(csv.DictReader(open(out)))) == 4 and (tmp_path / "cov_condition.json").exists()
    txt = open(out).read().rstrip("\n"); open(out, "w").write(txt[:-3])                # 마지막 줄을 개행 전에 자름
    calls.clear(); C.main(base)
    rows = list(csv.DictReader(open(out)))
    assert len(calls) == 2 and len(rows) == 4 and all(C.valid_row(r) for r in rows)


def test_coverage_rows_must_match_current_videos(tmp_path):
    lst, sc = write_case(tmp_path, 2, lambda i, p, l: 5.0 + (l == "1"))
    cov = tmp_path / "cov.csv"
    from utils_local.physical_aware.b1_coverage import HEADER
    with open(cov, "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEADER)
        w.writerow(["g/0/e", "1", "v0_1_1.mp4", "v0_1_0.mp4", 300, 300, 10, 0, 20, 0, 20, 1, 0])
        w.writerow(["g/1/e", "1", "old_p.mp4", "old_i.mp4", 300, 300, 10, 0, 20, 0, 20, 1, 0])   # 옛 video 의 줄
    out = tmp_path / "b2"
    run("utils_local.physical_aware.b2_pairs", "--list", str(lst), "--scores", str(sc), "--out_dir", str(out), "--coverage", str(cov))
    rows = list(csv.DictReader(open(out / "B2_pairs.csv")))
    assert sum(r["in_window"] == "1" for r in rows) == 1
