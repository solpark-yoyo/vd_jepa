"""B9·B13 의 새 workdir 규칙 (2026-11-18): b9_table --arm_dir/--setting 이 옛 --cond_dir 와 같은 표를 만드는지,
_lora_loss_arms_dirs.sh 의 method 폴더 key 가 ckpt/lora_ckpt 의 옛 hp 폴더 이름 (wd_layout.parse_lora_hp) 과 1:1 인지."""
import json
import os
import shutil
import subprocess

from test_b9_all_arms import _b9_vr_cond
from utils_local.common import wd_layout as W

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
S = "vpfirst8_seed1000x2_256x448x17"


def _to_new_layout(cond, arms, wd):
    """옛 <cond>/{record,eval}/<arm> → <wd>/<arm>/{record/S, eval/physical_aware/<bench>/S} (migration 과 같은 갈래)."""
    dirs = {}
    for arm in arms:
        m = os.path.join(wd, arm); dirs[arm] = m
        shutil.copytree(os.path.join(cond, "record", arm), W.record_dir(m, S))
        ev = os.path.join(cond, "eval", arm)
        for f in os.listdir(ev):
            bench = "videophy2" if f.startswith("videophy2") else "videophy" if f.startswith("videophy") else "pgml_metrics"
            d = W.eval_dir(m, bench, S); os.makedirs(d, exist_ok=True)
            (shutil.copytree if os.path.isdir(os.path.join(ev, f)) else shutil.copy2)(os.path.join(ev, f), os.path.join(d, f))
    return dirs


def test_b9_table_arm_dir_same_as_cond_dir(tmp_path):
    from utils_local.physical_aware import b9_table as T
    cond, arms = _b9_vr_cond(tmp_path)
    assert T.main(["--cond_dir", cond, "--arms", arms]) == 0
    old = json.load(open(os.path.join(cond, "eval", "B9_table.json")))
    dirs = _to_new_layout(cond, arms.split(","), str(tmp_path / "wd"))
    out = str(tmp_path / "table")
    argv = ["--arms", arms, "--setting", S, "--out_dir", out] + sum((["--arm_dir", f"{a}={m}"] for a, m in dirs.items()), [])
    assert T.main(argv) == 0
    new = json.load(open(os.path.join(out, "B9_table.json")))
    assert new["setting"] == S and set(new["arm_dirs"]) == set(dirs)
    for k in ("setting", "arm_dirs"):
        old.pop(k, None); new.pop(k, None)
    assert new == old
    for f in ("B9_table.csv", "B9_pairs.csv"):
        assert open(os.path.join(out, f)).read() == open(os.path.join(cond, "eval", f)).read()


def test_b9_table_arm_dir_argument_errors(tmp_path):
    import pytest
    from utils_local.physical_aware import b9_table as T
    cond, arms = _b9_vr_cond(tmp_path)
    with pytest.raises(SystemExit):     # --setting 없음
        T.main(["--arms", "base,videorepa", "--arm_dir", "base=/x", "--arm_dir", "videorepa=/y", "--out_dir", str(tmp_path / "o")])
    with pytest.raises(SystemExit):     # arm 하나의 폴더가 없음
        T.main(["--arms", "base,videorepa", "--arm_dir", "base=/x", "--setting", S, "--out_dir", str(tmp_path / "o")])
    with pytest.raises(SystemExit):     # --cond_dir 와 같이
        T.main(["--cond_dir", cond, "--arms", "base", "--arm_dir", "base=/x", "--setting", S, "--out_dir", str(tmp_path / "o")])
    with pytest.raises(SystemExit):     # 둘 다 없음
        T.main(["--arms", "base"])


OLD_HP = {   # 2026-11-18 ckpt/lora_ckpt 의 B9 clips8 steps40 hp 폴더 (B2c LoRA)
    "base": "r16_lr1e-4_bs1_steps40_clips8_256x448x17_tb4265a5c",
    "videorepa": "r16_lr1e-4_bs1_steps40_clips8_256x448x17_VideoMAEv2_L13_ds1_c0.5_m0.1_tb241f4e9",
    "aprx_vjs_loss": "r16_lr1e-4_bs1_steps40_clips8_256x448x17_lamgradnorm0.1_k3_jT8s2_t55719562",
    "vjs_rw": "r16_lr1e-4_bs1_steps40_clips8_256x448x17_b1.0_s1_gall_jT8s2_t2700dce1",
    "vjs_rw_contrastive": "r16_lr1e-4_bs1_steps40_clips8_256x448x17_b1.0_s1_gall_jT8s2_taf6874bb",
    "vjs_draft": "r16_lr1e-4_bs1_steps40_clips8_256x448x17_k3_jT8s2_t1418f81c",
}


def test_b9_dirs_sh_matches_lora_hp_and_python():
    from utils_local.common.baselines import baseline_dir   # 공식 repo 자리 (2026-11-27 baselines/ 로 옮김)
    """_lora_loss_arms_dirs.sh 의 b9_mdir (online B2c 값) = wd_layout.method_dir(parse_lora_hp(옛 hp) + seed) 이고, setting 이름이 맞는지."""
    env = dict(os.environ, ROOT=ROOT, B9_CLIPS="8", B9_STEPS="40", B9_EVAL_SEEDS="2", PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""))
    arms = list(OLD_HP)
    script = (f'set -e; source "{ROOT}/shells/online/physical_aware/_cfg.sh" >/dev/null 2>&1; source "{ROOT}/shells/others/_paths.sh"; '
              f'WAN=/x/Wan2.2-TI2V-5B-Diffusers; EP="{baseline_dir("VideoREPA", "evaluation/videophy/videophy.txt")}"; '
              f'source "$(wd_shell common/physical_aware/_lora_loss_arms_dirs.sh)"; echo "$SETTING"; echo "$B9_TAG"; '
              + "".join(f'b9_mdir {a}; ' for a in arms) + "b9_mdir baseline")
    out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0] == S and out[1] == "clips8_steps40_seed0"
    for a, line in zip(arms, out[2:]):
        kv, h = W.parse_lora_hp(OLD_HP[a]); kv["seed"] = "0"
        assert h and line == W.method_dir(ROOT, "Wan2.2-TI2V-5B-Diffusers", a, kv), (a, line)
    assert out[2 + len(arms)] == os.path.join(ROOT, "workdir", "online", "exp_main", "Wan2.2-TI2V-5B-Diffusers", "baseline")


def test_b9_table_rejects_different_evaluator(tmp_path):
    import pytest
    from utils_local.physical_aware import b9_table as T
    cond, arms = _b9_vr_cond(tmp_path)
    al = arms.split(",")
    fp = lambda a, files: {"bench": "videophy", "ckpt": {"path": "/e", "files": files, "fp_version": 2}, "videos": {}}
    def put(a, files):
        d = os.path.join(cond, "record", a, "videophy"); os.makedirs(d, exist_ok=True)
        json.dump(fp(a, files), open(os.path.join(d, "videophy_fingerprint.json"), "w"))
    for a in al:
        put(a, "same")
    assert T.main(["--cond_dir", cond, "--arms", arms]) == 0              # 옛 --cond_dir 도 같은 평가기면 통과
    put(al[-1], "other")
    with pytest.raises(SystemExit, match="평가기가 arm 사이에 다름"):
        T.main(["--cond_dir", cond, "--arms", arms])
    os.remove(os.path.join(cond, "record", al[-1], "videophy", "videophy_fingerprint.json"))
    with pytest.raises(SystemExit, match="일부 arm 에만"):
        T.main(["--cond_dir", cond, "--arms", arms])


def test_b9_table_stops_on_generation_mismatch(tmp_path):
    """--arm_dir·--setting: 같은 <N> 폴더라도 generation.txt 가 --setting 과 다르면 표를 만들지 않음."""
    import pytest
    from utils_local.physical_aware import b9_table as T
    md = tmp_path / "baseline"; (md / "record" / "videophy").mkdir(parents=True)
    (md / "record" / "videophy" / "generation.txt").write_text("42_480x832x81\n")
    with pytest.raises(SystemExit, match="generation.txt"):
        T.main(["--arm_dir", f"baseline={md}", "--setting", "vp10_seed42_256x448x17", "--out_dir", str(tmp_path / "o"), "--arms", "baseline"])
    assert not (tmp_path / "o").exists()
