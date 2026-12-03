"""Codex r1 (bundle b) 회귀: B9 학습 설정 guard, baseline 은 aux_data 없음, DETACH 다시 실행의 값 보존, InfoNCE 생성 크기·rw 창, B13 CLIP."""
import hashlib
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
ON = os.path.join(ROOT, "shells/online/exp_main/_rows")
OFF = os.path.join(ROOT, "shells/offline/exp_main/_rows")
WAN = "Wan2.2-TI2V-5B-Diffusers"
KEYS = "H W T CLIPS STEPS LR RANK BATCH SEED EVAL_SET EVAL_SEED GEN_H GEN_W GEN_T NFE LAM NEG TAU K".split()


def sh(script, root=None, **env):
    e = {k: v for k, v in os.environ.items() if k not in KEYS and not k.startswith(("B9_", "B13_", "B18_", "U_", "FRONT_"))}
    e.update(PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""), DRY_RUN="1")
    if root:
        e["ROOT"] = str(root)
    e.update(env)
    return subprocess.run(["bash", script], capture_output=True, text=True, env=e, stdin=subprocess.DEVNULL, timeout=280)


def fake_root(tmp):
    """code 는 진짜를 symlink, workdir·가중치는 가짜 (GPU·진짜 workdir 안 건드림)."""
    for d in ("shells", "utils_local", "examples"):
        os.symlink(os.path.join(ROOT, d), tmp / d)
    w = tmp / "w" / WAN; w.mkdir(parents=True); (w / "model_index.json").write_text("{}")
    j = tmp / "jm"; j.mkdir(); (j / "model.safetensors").write_text("x")
    v = tmp / "vp"; v.mkdir(); (v / "pytorch_model.bin").write_text("x")
    v2 = tmp / "vp2"; v2.mkdir()
    return dict(WAN_CKPT=str(w), MODEL_KEY=str(j), B9_VIDEOPHY_CKPT=str(v), B9_VIDEOPHY2_CKPT=str(v2))


def settings(tmp, env, **over):
    csv = os.path.join(ROOT, "examples/assets/physical_aware/b3c_train_clips.csv")
    v = dict(loss="base", H="256", W="448", T="17", clips="8", steps="40", batch="1", rank="16", lr="1e-4",
             clips_csv=hashlib.sha256(open(csv, "rb").read()).hexdigest()[:16], wan=env["WAN_CKPT"],
             data=f"{tmp}/workdir/online/exp_main/{WAN}/_data/physical_aware/latents/wan22_256x448_T=17_base")   # base 의 캐시 (wd_latent_dir, method 마다 따로)
    v.update(over)
    return "".join(f"{k}={x}\n" for k, x in v.items()) + "lora_dir=/old/lora/seed=0\n"


def put(tmp, text):
    d = tmp / "workdir" / "online" / "exp_main" / WAN / "base/res=256x448x17/clips=8/steps=40/lr=1e-4/rank=16/batch=1/seed=0/record/train"
    d.mkdir(parents=True); (d / "train_settings.txt").write_text(text)


def test_b9_guard(tmp_path):
    env = fake_root(tmp_path); s = f"{ON}/baselines/base_wan22.sh"
    put(tmp_path, settings(tmp_path, env, lr="5e-5"))
    r = sh(s, tmp_path, **env)                                   # DRY_RUN: 경고만
    assert r.returncode == 0 and "DRY_RUN 경고" in r.stderr
    r = sh(s, tmp_path, DRY_RUN="0", **env)                      # 실제: 학습 전에 멈춤
    assert r.returncode == 2 and "지금 학습 설정과 다름" in r.stdout + r.stderr


def test_b9_guard_same_settings_pass(tmp_path):
    env = fake_root(tmp_path)
    put(tmp_path, settings(tmp_path, env))
    r = sh(f"{ON}/baselines/base_wan22.sh", tmp_path, **env)
    assert r.returncode == 0 and "DRY_RUN 경고" not in r.stderr, r.stderr[-800:]


def test_aux_data_only_when_training():
    assert "jepa_reward.aux_data" not in sh(f"{ON}/baselines/baseline_wan22.sh").stdout
    assert "jepa_reward.aux_data" in sh(f"{ON}/baselines/base_wan22.sh").stdout


def test_detach_rerun_keeps_user_values():
    """다시 실행 때 환경의 T·STEPS·BATCH (_cfg.sh export) 는 사용자 값이 아님."""
    a = sh(f"{ON}/baselines/base_wan22.sh").stdout
    b = sh(f"{ON}/baselines/base_wan22.sh", FRONT_U_SAVED="1", T="8", STEPS="2", BATCH="2", LR="9").stdout
    want = "base/res=256x448x17/clips=8/steps=40/lr=1e-4/rank=16/batch=1/seed=0"
    assert want in a and want in b


def test_infonce_refuses_other_gen_size():
    s = f"{ON}/ours/vjs_infonce_wan22.sh"
    assert sh(s, GEN_H="128").returncode == 2
    assert sh(s, GEN_H="256", GEN_W="448", GEN_T="17").returncode == 0


def test_infonce_rw_window():
    assert "rw/res=256x448x17_clips=8_jT=8_js=2" in sh(f"{ON}/ours/vjs_infonce_wan22.sh").stdout
    r = sh(f"{OFF}/ours/vjs_infonce_wan22.sh")
    assert r.returncode == 0 and "rw/res=704x1280x121_clips=all_jT=16_js=6" in r.stdout and "--expect_T 16 --expect_stride 6" in r.stdout


def test_b13_clip_same_as_b9():
    s = os.path.join(ROOT, "shells/online/exp_main/phy_aware/vjs/baselines/wmreward_bon_improves_phys.sh")
    r = sh(s, B13_WAIT_FOR="")
    assert r.returncode == 0 and "pgml_clip-vit-base-patch32_hed3b67cc/metrics.jsonl" in r.stdout    # 옮겨 올 B9 지표 파일과 같은 이름
    assert sh(s, B13_WAIT_FOR="", B13_CLIP_MODEL="openai/clip-vit-large-patch14").returncode == 2
