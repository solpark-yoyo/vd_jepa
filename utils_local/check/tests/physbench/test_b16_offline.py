"""offline cogvideox_vjs_loss_beats_videorepa.sh DRY_RUN (CPU): vjs_rw arm 이 두 바탕 모델 모두에 rw 단계·학습·생성·평가로 들어가고, 아무것도 쓰지 않음."""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def test_offline_b16_dry_run_has_vjs_rw(tmp_path):
    sh = os.path.join(ROOT, "shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh")
    tag = "vp344_seed42_dryrun_test"
    outs = [os.path.join(ROOT, "workdir", b, "_tables/physical_aware/videophy", tag) for b in ("Wan2.2-TI2V-5B-Diffusers", "CogVideoX-5b")]   # workdir 규칙 2026-11-18
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B16_", "B_PYTHON")) and k not in ("ROOT", "GPU_LOCK", "MODEL_KEY")}
    env.update(DRY_RUN="1", B16_SETTING=tag, TMPDIR=str(tmp_path), ROOT=ROOT)        # 기본값을 시험 (밖의 B16_* 무시; Codex r1)
    r = subprocess.run(["bash", sh], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    o = r.stdout
    assert o.count("--loss vjs_rw ") == 2 and o.count("rw_weights list") == 2 and o.count("rw_weights weights") == 2
    assert o.count("jepa_score.measure") == 2 and "--T 16 --fps 4 --window center" in o
    assert "lora_ckpt/ours/CogVideoX-5b/vjs_rw/B16/" in o and "lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/vjs_rw/B16/" in o
    assert o.count("--rw_weights ") == 2 and "weights_score_b1.0_s1.csv" in o
    assert o.index("rw_weights weights") < o.index("--loss vjs_rw ")          # 가중치가 학습 앞
    for d in outs:
        assert not os.path.exists(d)


def test_offline_b16_rejects_bad_setting(tmp_path):
    sh = os.path.join(ROOT, "shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh")
    for bad in ("../../x", "a/b", "..", "x=1"):
        r = subprocess.run(["bash", sh], env=dict(os.environ, DRY_RUN="1", B16_SETTING=bad, ROOT=ROOT), capture_output=True, text=True, timeout=60)
        assert r.returncode == 2, bad


def test_offline_b16_rw_in_cond(tmp_path):
    sh = os.path.join(ROOT, "shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B16_", "B_PYTHON")) and k not in ("ROOT", "GPU_LOCK", "MODEL_KEY")}
    env.update(DRY_RUN="1", B16_SETTING="vp344_seed42_dryrun_test", ROOT=ROOT, B16_BACKBONES="CogVideoX-5b", B16_ARMS="base,vjs_rw", B16_RW_BETA="1.0")
    import re
    out = lambda o: re.search(r"--loss vjs_rw .*?--out (\S+)", o).group(1)
    a = subprocess.run(["bash", sh], env=env, capture_output=True, text=True, timeout=120).stdout
    b = subprocess.run(["bash", sh], env=dict(env, B16_RW_BETA="0.5"), capture_output=True, text=True, timeout=120).stdout
    c = subprocess.run(["bash", sh], env=dict(env, B16_SETTING="other_setting"), capture_output=True, text=True, timeout=120).stdout
    assert out(a) != out(b)                                                                          # β 가 다르면 LoRA 폴더 (hp) 가 다름
    assert out(a) == out(c)                     # 평가 setting 만 다르면 같은 LoRA (2026-11-18: 학습 latent 가 setting 폴더가 아니라 _data/ 에 있음)
    md = lambda o: re.search(r"vjs_rw → (\S+)", o).group(1)
    assert md(a) == md(c) and md(a) != md(b) and "/beta=0.5/" in md(b)                               # workdir method 폴더 = 학습 설정 key 경로


def test_offline_b16_rejects_bad_rw_window():
    sh = os.path.join(ROOT, "shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh")
    r = subprocess.run(["bash", sh], env=dict(os.environ, DRY_RUN="1", ROOT=ROOT, B16_RW_WINDOW="../../x"), capture_output=True, text=True, timeout=60)
    assert r.returncode == 2
