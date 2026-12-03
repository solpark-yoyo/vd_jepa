"""B13 (WMReward BoN): seed 표·선택·짝 이름·shell DRY_RUN (CPU, 가중치 없이)."""
import csv
import json
import os
import subprocess
import sys

import pytest

from utils_local.physical_aware import wmreward_bon as W

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def test_plan_seeds_distinct_and_c0_is_slot():
    rows = W.plan_rows([("p00", "a"), ("p01", "b")], n_seeds=2, seed0=1000, n_cand=4, stride=1000)
    assert len(rows) == 2 * 2 * 4
    for r in rows:
        assert r["cand_seed"] == r["slot_seed"] + 1000 * r["cand_k"]
        if r["cand_k"] == 0:
            assert r["cand_seed"] == r["slot_seed"]          # 후보 0 = baseline 과 같은 noise
    for pid in ("p00", "p01"):
        s = [r["cand_seed"] for r in rows if r["prompt_id"] == pid]
        assert len(s) == len(set(s))
    assert {r["cand_video"] for r in rows if r["prompt_id"] == "p00" and r["slot_seed"] == 1001} == \
        {"c0/videos/p00_s1001.mp4", "c1/videos/p00_s2001.mp4", "c2/videos/p00_s3001.mp4", "c3/videos/p00_s4001.mp4"}


def test_plan_stride_too_small():
    with pytest.raises(SystemExit):
        W.plan_rows([("p00", "a")], n_seeds=3, seed0=0, n_cand=2, stride=2)


def test_choose_argmin_first_on_tie():
    assert W.choose([(0, 0.4), (1, 0.3), (2, 0.5)]) == 1
    assert W.choose([(0, 0.3), (1, 0.3)]) == 0


def _fake(tmp, surprises):
    """후보 폴더 (gen.py 꼴) + 점수 jsonl 을 만들어 select 를 돌릴 수 있게."""
    from utils_local.jepa_reward.wan import file_fp
    prompts = tmp / "p.txt"; prompts.write_text("ball falls\nwater pours\n")
    cands = tmp / "rec" / "candidates.csv"
    W.main(["plan", "--prompts", str(prompts), "--limit_prompts", "2", "--n_seeds", "2", "--seed0", "1000", "--n_cand", "3",
            "--seed_stride", "1000", "--out", str(cands)])
    rows = list(csv.DictReader(open(cands)))
    root = tmp / "rec" / "cand"
    for k in range(3):
        os.makedirs(root / f"c{k}" / "videos", exist_ok=True)
        json.dump({"ckpt_fp": "x", "lora_sha": None, "rank": None, "H": 256}, open(root / f"c{k}" / "gen_conf.json", "w"))
    with open(tmp / "rec" / "scores.jsonl", "w") as f:
        for r in rows:
            p = root / r["cand_video"]; p.write_bytes(f"video {r['cand_video']}".encode())
            f.write(json.dumps({"cand_video": r["cand_video"], "surprise": surprises(r), "video_fp": file_fp(str(p))}) + "\n")
    return cands, root


def _select(tmp, cands, root):
    return W.main(["select", "--cands", str(cands), "--cand_root", str(root), "--scores", str(tmp / "rec" / "scores.jsonl"),
                   "--gen_out", str(tmp / "rec" / "gen"), "--results", str(tmp / "results" / "wmreward_bon"),
                   "--captions", str(tmp / "rec" / "captions.csv"), "--selection", str(tmp / "rec" / "selection.csv")])


def test_select_names_by_slot_seed_and_records_choice(tmp_path):
    # 후보 2 (seed s+2000) 가 가장 낮은 surprise
    cands, root = _fake(tmp_path, lambda r: {0: 0.5, 1: 0.45, 2: 0.4}[int(r["cand_k"])])
    assert _select(tmp_path, cands, root) == 0
    lst = list(csv.DictReader(open(tmp_path / "rec" / "gen" / "list.csv")))
    assert {(r["prompt_id"], r["seed"]) for r in lst} == {("p00", "1000"), ("p00", "1001"), ("p01", "1000"), ("p01", "1001")}
    assert all(r["video"] == f"videos/{r['prompt_id']}_s{r['seed']}.mp4" for r in lst)
    sel = list(csv.DictReader(open(tmp_path / "rec" / "selection.csv")))
    assert all(r["chosen_k"] == "2" and int(r["chosen_seed"]) == int(r["slot_seed"]) + 2000 for r in sel)
    out = tmp_path / "results" / "wmreward_bon" / "p00_s1000.mp4"
    assert out.read_bytes() == b"video c2/videos/p00_s3000.mp4"
    caps = list(csv.DictReader(open(tmp_path / "rec" / "captions.csv")))
    assert caps[0]["video"].endswith(".mp4") and caps[0]["caption"] in ("ball falls", "water pours")
    assert json.load(open(tmp_path / "rec" / "gen" / "gen_conf.json"))["lora_sha"] is None
    # 다시 돌려도 같은 결과 (이어 하기)
    assert _select(tmp_path, cands, root) == 0
    assert out.read_bytes() == b"video c2/videos/p00_s3000.mp4"


def test_select_refuses_missing_or_stale_score(tmp_path):
    cands, root = _fake(tmp_path, lambda r: 0.4)
    (root / "c1" / "videos" / "p00_s2000.mp4").write_bytes(b"regenerated")       # 점수 뒤 video 가 바뀜
    with pytest.raises(SystemExit):
        _select(tmp_path, cands, root)


def test_select_refuses_lora_candidates(tmp_path):
    cands, root = _fake(tmp_path, lambda r: 0.4)
    for k in range(3):
        json.dump({"ckpt_fp": "x", "lora_sha": "abc", "rank": 16, "H": 256}, open(root / f"c{k}" / "gen_conf.json", "w"))
    with pytest.raises(SystemExit):
        _select(tmp_path, cands, root)


def test_plan_refuses_changed_table(tmp_path):
    p = tmp_path / "p.txt"; p.write_text("a\nb\n")
    out = tmp_path / "c.csv"
    W.main(["plan", "--prompts", str(p), "--n_seeds", "2", "--seed0", "1000", "--n_cand", "4", "--seed_stride", "1000", "--out", str(out)])
    with pytest.raises(SystemExit):
        W.main(["plan", "--prompts", str(p), "--n_seeds", "2", "--seed0", "1000", "--n_cand", "3", "--seed_stride", "1000", "--out", str(out)])


def test_trim_partial(tmp_path):
    f = tmp_path / "s.jsonl"; f.write_bytes(b'{"cand_video": "a", "surprise": 0.1}\n{"cand_vi')
    W.trim_partial(str(f))
    assert f.read_bytes() == b'{"cand_video": "a", "surprise": 0.1}\n'
    assert set(W.read_jsonl(str(f))) == {"a"}


@pytest.mark.parametrize("mode", ["online", "offline"])
def test_b13_dry_run(mode):
    env = dict(os.environ, DRY_RUN="1")
    r = subprocess.run(["bash", f"shells/{mode}/exp_main/phy_aware/vjs/baselines/wmreward_bon_improves_phys.sh"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "wmreward_bon plan" in r.stdout and "wmreward_bon score" in r.stdout and "wmreward_bon select" in r.stdout
    assert r.stdout.count("utils_local.jepa_reward.gen") == 4
    assert "--bench videophy2" in r.stdout and "b5_metrics" in r.stdout
    # 2026-11-18 workdir 규칙: method 폴더 wmreward/ncand=4, 표 = _tables/physical_aware/videophy/<setting>/B13/<tag> (b9_table --arm_dir)
    assert f"/workdir/{mode}/exp_main/Wan2.2-TI2V-5B-Diffusers/wmreward/ncand=4/results/" in r.stdout and "/eval/physical_aware/videophy2/" in r.stdout
    assert "/_tables/physical_aware/videophy/" in r.stdout and "/B13/" in r.stdout and "--arm_dir baseline=" in r.stdout
    assert "eval_vs_videorepa" not in r.stdout


def test_select_refuses_incomplete_slot(tmp_path):
    cands, root = _fake(tmp_path, lambda r: 0.4)
    rows = list(csv.DictReader(open(cands)))
    rows = [r for r in rows if not (r["prompt_id"] == "p00" and r["slot_seed"] == "1000" and r["cand_k"] == "2")]
    W.write_csv(str(cands), rows, W.PLAN_COLS)
    with pytest.raises(SystemExit):
        _select(tmp_path, cands, root)


def test_select_refuses_changed_selection_without_replace(tmp_path):
    cands, root = _fake(tmp_path, lambda r: {0: 0.5, 1: 0.45, 2: 0.4}[int(r["cand_k"])])
    assert _select(tmp_path, cands, root) == 0
    _fake(tmp_path, lambda r: {0: 0.3, 1: 0.45, 2: 0.4}[int(r["cand_k"])])      # 점수가 바뀌어 후보 0 이 선택됨
    with pytest.raises(SystemExit):
        _select(tmp_path, cands, root)


def test_check_counts_missing(tmp_path):
    g = tmp_path / "gen"; os.makedirs(g)
    W.write_csv(str(g / "list.csv"), [{"video": "videos/p00_s1000.mp4", "prompt_id": "p00", "seed": 1000, "prompt": "a"},
                                      {"video": "videos/p01_s1000.mp4", "prompt_id": "p01", "seed": 1000, "prompt": "b"}],
                ["video", "prompt_id", "seed", "prompt"])
    vp = tmp_path / "vp.csv"; vp.write_text("video,sa,pc\np00_s1000.mp4,0.5,0.6\np01_s1000.mp4,0.4,nan\n")
    assert W.main(["check", "--gen", str(g), "--videophy", str(vp)]) == 1
    vp.write_text("video,sa,pc\np00_s1000.mp4,0.5,0.6\np01_s1000.mp4,0.4,0.2\n")
    assert W.main(["check", "--gen", str(g), "--videophy", str(vp)]) == 0
    vj = tmp_path / "s.jsonl"; vj.write_text(json.dumps({"id": "videos/p00_s1000.mp4", "score": -1.0}) + "\n")
    assert W.main(["check", "--gen", str(g), "--videophy", str(vp), "--vjs", str(vj)]) == 1


def test_b13_refuses_b9_arm_name_and_path_cond():
    for extra in ({"B13_ARM": "baseline"}, {"B13_COND": "../x"}, {"B13_ARM": ".."}):
        r = subprocess.run(["bash", "shells/online/exp_main/phy_aware/vjs/baselines/wmreward_bon_improves_phys.sh"], cwd=ROOT, env=dict(os.environ, DRY_RUN="1", **extra),
                           capture_output=True, text=True)
        assert r.returncode == 2, (extra, r.stdout[-500:], r.stderr[-500:])


def test_check_uses_last_record(tmp_path):
    g = tmp_path / "gen"; os.makedirs(g)
    W.write_csv(str(g / "list.csv"), [{"video": "videos/p00_s1000.mp4", "prompt_id": "p00", "seed": 1000, "prompt": "a"}],
                ["video", "prompt_id", "seed", "prompt"])
    vj = tmp_path / "s.jsonl"
    vj.write_text(json.dumps({"id": "videos/p00_s1000.mp4", "score": -1.0}) + "\n" + json.dumps({"id": "videos/p00_s1000.mp4", "score": None}) + "\n")
    assert W.main(["check", "--gen", str(g), "--vjs", str(vj)]) == 1


def test_score_refuses_scores_without_condition(tmp_path):
    cands, root = _fake(tmp_path, lambda r: 0.4)                   # scores.jsonl 은 있고 condition.json 없음
    with pytest.raises(SystemExit):
        W.main(["score", "--cands", str(cands), "--cand_root", str(root), "--out", str(tmp_path / "rec" / "scores.jsonl"),
                "--vjepa_ckpt", str(tmp_path / "none.pth")])


def test_select_requires_csv_suffix(tmp_path):
    cands, root = _fake(tmp_path, lambda r: 0.4)
    with pytest.raises(SystemExit):
        W.main(["select", "--cands", str(cands), "--cand_root", str(root), "--scores", str(tmp_path / "rec" / "scores.jsonl"),
                "--gen_out", str(tmp_path / "g"), "--results", str(tmp_path / "r"), "--captions", str(tmp_path / "c.csv"),
                "--selection", str(tmp_path / "sel")])


def _base_gen(tmp_path, conf=None, prompts=("a", "b"), seeds=(1000, 1001)):
    gen = tmp_path / "gen"; (gen / "videos").mkdir(parents=True)
    json.dump(conf or {"H": 256, "W": 448, "T": 17, "nfe": 20, "lora_sha": None}, open(gen / "gen_conf.json", "w"))
    with open(gen / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"])
        for i, p in enumerate(prompts):
            for s in seeds:
                v = f"videos/p{i:02d}_s{s}.mp4"; (gen / v).write_bytes(b"x"); w.writerow([v, f"p{i:02d}", s, p])
    pf = tmp_path / "prompts.txt"; pf.write_text("a\nb\n")
    return ["check_base", "--gen", str(gen), "--prompts", str(pf), "--n_seeds", "2", "--seed0", "1000", "--H", "256", "--W", "448", "--T", "17", "--nfe", "20"]


def test_check_base_passes_matching_baseline(tmp_path):
    assert W.main(_base_gen(tmp_path)) == 0


@pytest.mark.parametrize("change", [
    lambda a, g: os.remove(g / "gen_conf.json"),                                      # 확인할 수 없음
    lambda a, g: os.remove(g / "list.csv"),
    lambda a, g: os.remove(g / "videos" / "p01_s1001.mp4"),                           # slot 빠짐
    lambda a, g: json.dump({"H": 256, "W": 448, "T": 17, "nfe": 50, "lora_sha": None}, open(g / "gen_conf.json", "w")),    # NFE 다름
    lambda a, g: json.dump({"H": 256, "W": 448, "T": 17, "nfe": 20, "lora_sha": "x"}, open(g / "gen_conf.json", "w")),     # LoRA 로 만듦
    lambda a, g: (g / "list.csv").write_text((g / "list.csv").read_text().replace(",a\n", ",other\n")),                    # prompt 다름
])
def test_check_base_refuses(tmp_path, change):
    a = _base_gen(tmp_path); change(a, tmp_path / "gen")
    with pytest.raises(SystemExit):
        W.main(a)


def test_b13_checks_baseline_after_wait_regardless_of_table():
    s = open(os.path.join(ROOT, "shells", "others", "physical_aware", "wmreward_bon_body.sh")).read()
    wait, chk, cond = s.index('while pgrep -f -- "${WAIT_RE}"'), s.index("wmreward_bon check_base"), s.index('printf \'%s\\n\' "${B13_TXT}" > "${R}/b13_cond.txt.tmp"')
    assert wait < chk < cond                                                           # 기다린 뒤 확인, 확인된 뒤에야 결과 폴더에 씀
    line = s[s.rindex("\n", 0, chk):chk]
    assert "B13_TABLE" not in line and "|| die" in s[chk:s.index("GC=", chk)]
