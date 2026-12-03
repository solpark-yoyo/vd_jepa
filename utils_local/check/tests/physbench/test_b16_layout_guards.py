"""Codex layout r1 (bundle d): B16 학습 설정 guard·학습 hash 범위·REPA 값 전달, CogVideoX front-end 의 prompt 묶음, B15 입력 확인."""
import os
import re
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
OFF = os.path.join(ROOT, "shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh")
ON = os.path.join(ROOT, "shells/online/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh")
FR = os.path.join(ROOT, "shells/online/exp_main/_rows/baselines/baseline_cogvideox.sh")
KEYS = ("LR", "STEPS", "CLIPS", "BATCH", "SEED", "RANK", "ALPHA", "WARMUP", "LAYER", "DS", "COEF", "MARGIN", "LAM", "LAM_MODE", "TOPK", "JT", "JS", "BETA", "SIGN",
        "GROUP", "H", "W", "T", "EVAL_SET", "EVAL_SEED", "PROMPTS", "ROOT", "GPU_LOCK", "MODEL_KEY")


def env(**kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("B15_", "B16_", "B_PYTHON")) and k not in KEYS}
    e.update(DRY_RUN="1", ROOT=ROOT, **kw)
    return e


def sh(path, **kw):
    return subprocess.run(["bash", path], env=env(**kw), capture_output=True, text=True, timeout=180)


def lora(o, loss):
    return re.search(rf"--loss {loss} .*?--out (\S+)", o).group(1)


@pytest.mark.parametrize("path", [ON, OFF])
def test_guard_stops_on_different_settings(tmp_path, path):
    fn = re.search(r"^check_train_settings\(\) \{.*?^\}\n", open(path).read(), re.S | re.M).group(0)
    (tmp_path / "train_settings.txt").write_text("loss=base\ndata=/old/workdir/place\nsteps=40\nlora_dir=/x\n")
    src = f'source "{ROOT}/shells/others/_paths.sh"; TODO_ID=B16; ROOT=/none; die() {{ echo "DIE $1"; exit "$2"; }}\n{fn}\ncheck_train_settings "$1" "$2"; echo PASSED'
    run = lambda txt, dry: subprocess.run(["bash", "-c", src, "t", str(tmp_path), txt], env={"PATH": "/usr/bin:/bin", "DRY_RUN": dry}, capture_output=True, text=True)
    same = run("loss=base\ndata=/new/workdir/place\nsteps=40", "0")                 # workdir 안 경로만 다름 → 통과
    assert same.returncode == 0 and "PASSED" in same.stdout
    diff = run("loss=base\ndata=/new/workdir/place\nsteps=80", "0")                 # 값이 다름 → 멈춤
    assert diff.returncode == 2 and "DIE" in diff.stdout
    dry = run("loss=base\ndata=/new/workdir/place\nsteps=80", "1")                  # DRY_RUN 은 경고만
    assert dry.returncode == 0 and "경고" in dry.stdout


def test_offline_hash_ignores_eval_and_other_arms():
    base = dict(B16_BACKBONES="CogVideoX-5b", B16_ARMS="base,videorepa", B16_SETTING="vp344_seed42_guard_test")
    a = sh(OFF, **base).stdout
    for kw, same in ((dict(B16_EVAL_SEED="7"), True), (dict(B16_EVAL_LIMIT="5"), True), (dict(B16_VP2="0"), True), (dict(B16_GEN_BATCH="3"), True)):
        b = sh(OFF, **base, **kw).stdout
        assert lora(a, "base") == lora(b, "base") and lora(a, "repa") == lora(b, "repa"), kw
    other = sh(OFF, **base, B16_REPA_COEF="0.7", B16_VJS_K="4", B16_RW_BETA="0.5").stdout
    assert lora(a, "base") == lora(other, "base")                           # 다른 arm 의 값은 base 에 영향 없음
    assert lora(a, "repa") != lora(other, "repa")                           # 자기 값은 영향 있음
    assert lora(a, "base") != lora(sh(OFF, **base, B16_LR="5e-5").stdout, "base")


def test_offline_repa_layer_ds_passed():
    o = sh(OFF, B16_BACKBONES="CogVideoX-5b", B16_ARMS="videorepa", B16_SETTING="vp344_seed42_guard_test", B16_REPA_LAYER="7", B16_REPA_DS="2").stdout
    assert "--repa_layer 7 --repa_ds 2" in o and "/layer=7/ds=2/" in o


def test_online_lora_hash_unchanged():
    o = sh(ON).stdout
    assert re.search(r"--loss base .*?--out \S+_t[0-9a-f]{8}/seed=0", o)


@pytest.mark.parametrize("es,limit", [("vp344", "0"), ("vpfirst5", "5")])
def test_front_b15_full_prompt_file(es, limit):
    r = sh(FR, EVAL_SET=es)
    assert r.returncode == 0, r.stderr[-800:]
    assert "inference/videophy.txt" in r.stdout and "prompts_vp10" not in r.stdout
    assert f"--limit {limit}" in r.stdout and "/results/videophy" in r.stdout


@pytest.mark.parametrize("es", ["vpfirst0", "vpfirst5x", "vpfirst999"])
def test_front_refuses_bad_prompt_set(es):
    assert sh(FR, EVAL_SET=es).returncode == 2


def test_b15_needs_only_selected_inputs(tmp_path):
    body = open(os.path.join(ROOT, "shells/others/physical_aware/videorepa_official_body.sh")).read()
    i = body.index("NEED_IN=()"); j = body.index('for f in "${BASE}/model_index.json"')
    src = ('GEN_ARMS=("$@"); LORA_DIR=/L; REF_DIR=/R\ngen_lora() { [[ "$1" == "VideoREPA-5B_released" ]] && echo "${LORA_DIR}" || echo ""; }\n'
           'ref_sub() { case "$1" in CogVideoX-5B) echo CogVideoX_5B;; VideoREPA-5B_released) echo VideoREPA_5B;; esac; }\n' + body[i:j] + 'printf "%s\\n" "${NEED_IN[@]}"')
    run = lambda auth, *arms: subprocess.run(["bash", "-c", src, "t", *arms], env={"PATH": "/usr/bin:/bin", "B15_AUTHORS": auth}, capture_output=True, text=True).stdout.split()
    assert run("0", "CogVideoX-5B") == []
    assert run("0", "VideoREPA-5B_released") == ["/L/pytorch_lora_weights.safetensors"]
    assert run("1", "CogVideoX-5B") == ["/R/CogVideoX_5B/videophy"]


# ---- Codex layout r2 (bundle d·e) ----
FRB = os.path.join(ROOT, "shells/{}/exp_main/_rows/baselines/base_cogvideox.sh")
B18 = os.path.join(ROOT, "shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh.new_layout")


def test_front_online_limit_reaches_gen_and_eval_check():
    r = sh(FRB.format("online"), EVAL_SET="vpfirst2")
    assert r.returncode == 0, r.stderr
    assert re.search(r"vrepa_gen gen .*--limit 2 ", r.stdout) and re.search(r"eval_check .*--prompts \S*eval_prompts_first2\.txt", r.stdout)
    assert "vpfirst2_seed42_384x576x25" in r.stdout


def test_front_prompt_count_must_match_set(tmp_path):
    ten = tmp_path / "ten.txt"; ten.write_text("".join(f"p{i}\n" for i in range(10)))
    from utils_local.common.baselines import baseline_dir
    full = baseline_dir("VideoREPA", "evaluation/videophy/videophy.txt")
    for mode in ("online", "offline"):
        assert sh(FRB.format(mode), EVAL_SET="vp344", PROMPTS=str(ten)).returncode == 2
        assert sh(FRB.format(mode), EVAL_SET="vp10", PROMPTS=full).returncode == 2
        assert sh(FRB.format(mode), EVAL_SET="vpfirst11", PROMPTS=str(ten)).returncode == 2


def test_front_offline_vp344_resets_limit():
    r = sh(FRB.format("offline"), EVAL_SET="vp344", B16_EVAL_LIMIT="2")
    assert r.returncode == 0, r.stderr
    assert "--limit 2 " not in r.stdout and re.search(r"--limit 0 ", r.stdout)


def test_offline_arm_cond_only_own_settings():
    fn = re.search(r"^  arm_cond\(\) \{.*?^  \}\n", open(OFF).read(), re.S | re.M).group(0)
    pre = 'fsha() { echo sha; }; declare -A REPA_LAYER=([B]=18) REPA_DS=([B]=3) JSTRIDE=([B]=3); BB=B; K=cogvideox; RW_COND="$1"; B16_VJS_K="$2"; B16_REPA_COEF="$3"\n'
    run = lambda arm, rw, k, c: subprocess.run(["bash", "-c", pre + fn + f"arm_cond {arm}", "t", rw, k, c], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}).stdout
    assert run("base", "off", "8", "0.5") == run("base", "T16 src1", "4", "0.7")      # 다른 arm 의 값은 base 조건에 없음
    assert run("vjs_rw", "off", "8", "0.5") != run("vjs_rw", "T16 src1", "8", "0.5")
    assert run("aprx_vjs_loss", "off", "8", "0.5") != run("aprx_vjs_loss", "off", "4", "0.5")
    assert run("videorepa", "off", "8", "0.5") != run("videorepa", "off", "8", "0.7")


@pytest.mark.parametrize("arms,teacher,vjepa", [("base", False, False), ("videorepa", True, False), ("vjs_rw", False, True), ("aprx_vjs_loss", False, True)])
def test_online_needs_only_selected_inputs(arms, teacher, vjepa):
    src = open(ON).read()
    blk = re.search(r"^NEED=\(.*?(?=^for f in \"\$\{NEED)", src, re.S | re.M).group(0)
    out = subprocess.run(["bash", "-c", f'ARMS=({arms}); TEACH=TEACHER; JM=VJEPA\n{blk}\nprintf "%s\\n" "${{NEED[@]}}"'], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}).stdout
    assert ("TEACHER" in out) == teacher and ("VJEPA/model.safetensors" in out) == vjepa


def _commit(tmp_path, old, new):
    src = open(B18).read()
    fn = re.search(r"^split_commit\(\) \{.*?^\}\n", src, re.S | re.M).group(0)
    d = tmp_path / "split"; (d / ".new").mkdir(parents=True)
    if old is not None:
        (d / "split_vjs.csv").write_text(old); (d / "split_vjs.json").write_text("oldjson")
    (d / ".new" / "split_vjs.csv").write_text(new); (d / ".new" / "split_vjs.json").write_text("newjson")
    pre = f'die() {{ echo "DIE $1"; exit "${{2:-1}}"; }}; fsha() {{ echo s; }}; split_new() {{ echo "{d}/.new/split_vjs.csv"; }}; split_of() {{ echo "{d}/split_vjs.csv"; }}\n'
    return d, subprocess.run(["bash", "-c", pre + fn + "split_commit a"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})


def test_b18_split_mismatch_keeps_old_record(tmp_path):
    d, r = _commit(tmp_path, "old\n", "new\n")
    assert r.returncode == 2 and (d / "split_vjs.csv").read_text() == "old\n" and (d / "split_vjs.json").read_text() == "oldjson"


def test_b18_split_same_or_new_is_committed(tmp_path):
    d, r = _commit(tmp_path / "a", "same\n", "same\n")
    assert r.returncode == 0 and (d / "split_vjs.json").read_text() == "newjson"
    d, r = _commit(tmp_path / "b", None, "first\n")
    assert r.returncode == 0 and (d / "split_vjs.csv").read_text() == "first\n"


def test_b18_ext_split_has_no_here_string():
    assert '<<< "${EXT_S}"' not in open(B18).read()
