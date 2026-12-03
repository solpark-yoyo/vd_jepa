"""migrate_workdir_261118: 가짜 ROOT 에서 plan → 실제 → 다시 (멱등), 지문 경로 다시 쓰기, 충돌 (덮어쓰지 않음), wd_layout ↔ _paths.sh 같은 출력."""
import csv
import json
import os
import subprocess

import pytest

from utils_local.check import migrate_workdir_261118 as M
from utils_local.common import wd_layout as L

HERE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
WAN = "Wan2.2-TI2V-5B-Diffusers"


def w(p, s=""):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(s)


def fake(root):
    c = os.path.join(root, "workdir", "online", "physical_aware", "B2c_vp10")
    vid = os.path.join(c, "results", "base", "p00_s42.mp4")
    w(vid, "mp4bytes")
    w(os.path.join(c, "record", "prompts_vp10.txt"), "a\n")
    w(os.path.join(c, "eval", "vrepa_table.csv"), "x\n")
    w(os.path.join(c, "eval", "base", "videophy.json"), "{}")
    w(os.path.join(c, "eval", "base", "videophy2.json"), "{}")
    w(os.path.join(c, "record", "base", "captions.csv"), "video,caption\np00_s42.mp4,a\n")
    w(os.path.join(c, "record", "base", "videophy", "videophy_sa.csv"), f"{vid},cap,0.7\n")
    w(os.path.join(c, "record", "base", "videophy", "videophy_fingerprint.json"),
      json.dumps({"bench": "videophy", "ckpt": {"path": "/x"}, "videos": {vid: {"size": 8}}}))
    w(os.path.join(c, "record", "base", "gen", "list.csv"), "video\n")
    w(os.path.join(c, "record", "base", "vjs", "source.json"),
      json.dumps({"data_root": "workdir/online/physical_aware/B2c_vp10/record/base/gen"}))
    w(os.path.join(root, "workdir", "online", "physical_aware", "B1", "log", "B1.log"), "log\n")
    return c, vid


def run(root, *extra):
    return M.main(["--root", str(root), "--log_dir", os.path.join(str(root), "rl"), "--ignore_running", *extra])


def test_plan_run_idempotent(tmp_path):
    c, vid = fake(str(tmp_path))
    assert run(tmp_path) == 0
    rows = list(csv.DictReader(open(tmp_path / "rl" / "migrate_workdir_261118_plan.tsv"), delimiter="\t"))
    assert rows and not [r for r in rows if r["status"] in ("unmapped", "conflict")]
    assert os.path.exists(vid)                                     # dry: 옮기지 않음
    assert run(tmp_path, "--run") == 0
    md = L.method_dir(str(tmp_path), WAN, "base", {"res": "256x448x17", "clips": "8", "steps": "40", "lr": "1e-4", "rank": "16", "batch": "1", "seed": "0"})
    s = "vp10_seed42_256x448x17"
    nv = os.path.join(L.results_dir(md, s), "p00_s42.mp4")
    assert os.path.isfile(nv) and not os.path.exists(vid)
    assert os.path.isfile(os.path.join(L.eval_dir(md, "videophy", s), "videophy.json"))
    assert os.path.isfile(os.path.join(L.eval_dir(md, "videophy2", s), "videophy2.json"))
    fp = json.load(open(os.path.join(L.record_dir(md, s), "videophy", "videophy_fingerprint.json")))
    assert list(fp["videos"]) == [nv]                              # 지문 key = 새 경로
    assert open(os.path.join(L.record_dir(md, s), "videophy", "videophy_sa.csv")).read().startswith(nv + ",")
    src = json.load(open(os.path.join(L.record_dir(md, s), "vjs", "source.json")))
    assert src["data_root"] == os.path.relpath(os.path.join(L.record_dir(md, s), "gen"), str(tmp_path))   # 상대 경로도
    assert os.path.isfile(os.path.join(L.table_dir(str(tmp_path), WAN, "videophy", s, "B2c"), "record", "prompts_vp10.txt"))
    assert os.path.isfile(os.path.join(L.analysis_dir(str(tmp_path), "B1"), "log", "B1.log"))
    done = tmp_path / "rl" / "migrate_workdir_261118_done.tsv"
    n1 = len(open(done).readlines())
    assert run(tmp_path, "--run") == 0                             # 다시: 아무것도 안 함
    assert len(open(done).readlines()) == n1


def test_conflict_not_overwritten(tmp_path):
    c, vid = fake(str(tmp_path))
    md = L.method_dir(str(tmp_path), WAN, "base", {"res": "256x448x17", "clips": "8", "steps": "40", "lr": "1e-4", "rank": "16", "batch": "1", "seed": "0"})
    other = os.path.join(L.results_dir(md, "vp10_seed42_256x448x17"), "p00_s42.mp4")
    w(other, "different")
    assert run(tmp_path) == 0
    rows = list(csv.DictReader(open(tmp_path / "rl" / "migrate_workdir_261118_plan.tsv"), delimiter="\t"))
    assert any(r["status"] == "conflict" for r in rows)
    assert run(tmp_path, "--run") == 0
    assert open(other).read() == "different" and os.path.exists(vid)   # 덮지 않고 src 남김


def test_key_value_path_rewritten_and_conflict_dst_untouched(tmp_path):
    c, vid = fake(str(tmp_path))
    w(os.path.join(c, "record", "base", "gen", "note.txt"), f"videos={os.path.dirname(vid)}/p00_s42.mp4\n")
    md = L.method_dir(str(tmp_path), WAN, "base", {"res": "256x448x17", "clips": "8", "steps": "40", "lr": "1e-4", "rank": "16", "batch": "1", "seed": "0"})
    s = "vp10_seed42_256x448x17"
    kept = os.path.join(L.record_dir(md, s), "captions.csv")
    w(kept, f"old={vid}\n")                                        # 충돌: 이미 있던 dst 는 내용 그대로
    assert run(tmp_path, "--run") == 0
    assert open(kept).read() == f"old={vid}\n"
    nv = os.path.join(L.results_dir(md, s), "p00_s42.mp4")
    assert open(os.path.join(L.record_dir(md, s), "gen", "note.txt")).read() == f"videos={nv}\n"   # key=value 뒤 경로도 바뀜


def test_resume_after_interrupt_rewrites(tmp_path, monkeypatch):
    c, vid = fake(str(tmp_path))
    real = M.rewrite_text
    state = tmp_path / "rl" / "migrate_workdir_261118_state.json"

    def boom(*a):
        if state.exists():                                         # 미리보기는 통과, 옮긴 뒤 다시 쓸 때 끊김
            raise KeyboardInterrupt()
        return real(*a)
    monkeypatch.setattr(M, "rewrite_text", boom)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, "--run")
    assert state.exists() and not os.path.exists(vid)              # 옮겨졌고, 경로는 아직 옛것
    md = L.method_dir(str(tmp_path), WAN, "base", {"res": "256x448x17", "clips": "8", "steps": "40", "lr": "1e-4", "rank": "16", "batch": "1", "seed": "0"})
    s = "vp10_seed42_256x448x17"
    fpp = os.path.join(L.record_dir(md, s), "videophy", "videophy_fingerprint.json")
    assert list(json.load(open(fpp))["videos"]) == [vid]
    monkeypatch.setattr(M, "rewrite_text", real)
    assert run(tmp_path, "--run") == 0
    assert list(json.load(open(fpp))["videos"]) == [os.path.join(L.results_dir(md, s), "p00_s42.mp4")]
    assert not state.exists()                                      # 끝나면 state 는 .done 으로


def test_state_option_mismatch_stops(tmp_path):
    fake(str(tmp_path))
    os.makedirs(tmp_path / "rl")
    (tmp_path / "rl" / "migrate_workdir_261118_state.json").write_text(json.dumps({"root": "/other", "move_ckpt_ref": False, "ops": [], "pairs": [], "skip": []}))
    assert run(tmp_path, "--run") == 2


def test_negative_value_and_reuse_keeps_input_paths():
    assert L.method_dir("/R", WAN, "vjs_rw", {"sign": "-1", "seed": "0"}).endswith("sign=-1/seed=0")
    sh = 'ROOT=/R; source "$0"; printf "wan=/x/ckpt/a\\ndata=/R/workdir/old/l\\n" | wd_norm_settings; wd_method_dir W vjs_rw sign=-1 seed=0'
    r = subprocess.run(["bash", "-c", sh, os.path.join(HERE_ROOT, "shells", "others", "_paths.sh")], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["wan=/x/ckpt/a", "data=<workdir>", "/R/workdir/online/exp_main/W/vjs_rw/sign=-1/seed=0"]


def test_refuses_when_experiment_running(tmp_path, monkeypatch):
    fake(str(tmp_path))
    monkeypatch.setattr(M, "running_experiments", lambda: ["bash shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh"])
    assert M.main(["--root", str(tmp_path), "--log_dir", str(tmp_path / "rl"), "--run"]) == 3


@pytest.mark.parametrize("args", [
    ("vjs_infonce", ["res=256x448x17", "clips=8", "steps=40", "lr=1e-4", "rank=16", "lam_mode=gradnorm", "lam=0.5", "neg=0.25", "batch=4", "K=1", "tau=0.1", "seed=0"]),
    ("pgml_loss", ["seed=0", "lam=0.01", "lam_mode=sched", "batch=1", "rank=16", "lr=5e-5", "steps=40", "clips=8", "res=256x448x17"]),
    ("aprx_vjs_loss", ["res=1x2x3", "clips=8", "steps=4", "lr=1e-4", "rank=16", "lam_mode=fixed", "lam=0.1", "topk=3", "jT=8", "js=2", "seed=1"]),
    ("CogVideoX-5B", []),
])
def test_bash_python_same(args):
    method, kv = args
    py = L.method_dir("/R", WAN, method, dict(x.split("=", 1) for x in kv))
    sh = subprocess.run(["bash", "-c", 'ROOT=/R; source "$0"; wd_method_dir "$@"', os.path.join(HERE_ROOT, "shells", "others", "_paths.sh"), WAN, method, *kv],
                        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert sh.returncode == 0, sh.stderr
    assert sh.stdout.strip() == py


def test_owner_example():
    p = L.method_dir("/R", WAN, "vjs_infonce", {"res": "256x448x17", "clips": "8", "steps": "40", "lr": "1e-4", "rank": "16", "lam": "0.5",
                                                 "neg": "0.25", "batch": "4", "K": "1", "tau": "0.1", "seed": "0"})
    assert p.endswith("vjs_infonce/res=256x448x17/clips=8/steps=40/lr=1e-4/rank=16/lam=0.5/neg=0.25/batch=4/K=1/tau=0.1/seed=0")


def test_bad_keys():
    with pytest.raises(ValueError):
        L.method_dir("/R", WAN, "base", {"rank": "16"})                 # seed 없음
    with pytest.raises(ValueError):
        L.method_dir("/R", WAN, "base", {"foo": "1", "seed": "0"})      # 모르는 key
    with pytest.raises(ValueError):
        L.method_dir("/R", WAN, "base", {"lr": "a/b", "seed": "0"})     # 경로 탈출
