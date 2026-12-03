"""2026-11-19 자리 규칙 회귀 (DRY_RUN 만, GPU·가중치 없음).

① 학습 latent 캐시: 새 캐시는 workdir/<mode>/<exp>/<ckpt>/_data/physical_aware/latents/<이름> (datasets/ 에 쓰지 않음),
   옛 datasets/physical_aware/aux_latents/<이름>/manifest.json 이 있으면 그 옛 캐시 (shells/others/_paths.sh wd_latent_dir).
   이름 끝에 _<method> 를 붙여 method 마다 따로 (fixed 규모); auto 규모 (scale_prepare 의 TRAIN_DATA_SHARED) 는 공용 캐시를 읽기만 (aux_data 없음).
② baseline 방법 LoRA (pgml·pgml_trans): offline = ckpt/lora_ckpt/baselines/{pgml,pgmltrans}/<바탕>/B14/…,
   online Wan2.2 = 끝난 LoRA 가 있는 옛 자리 ckpt/lora_ckpt/ours/<바탕>/<loss>/B14/… 그대로.
③ 옛 자리에 같은 hp 의 LoRA (또는 resume.pt) 가 있으면 새 자리로 다시 학습하지 않고 옛 자리를 씀.
"""
import os
import re
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
WAN = "Wan2.2-TI2V-5B-Diffusers"
FR = "shells/{mode}/exp_main/_rows/{g}/{m}_wan22.sh"
CLEAN = ("LR", "STEPS", "CLIPS", "SEED", "EVAL_SET", "H", "W", "T", "K", "LAM", "NEG", "TAU", "BATCH", "RANK", "WD_MODE", "WD_EXP", "SMOKE",
         "ORI_DIR", "WAN_DATA_DIR", "WAN_DATA_PREFIX", "WAN_BACKBONE", "WAN_CKPT", "B17_DATA", "B18_DATA")


def sh(script, root=None, **env):
    e = {k: v for k, v in os.environ.items() if k not in CLEAN and not k.startswith(("B9_", "B14_", "FRONT_", "U_"))}
    e.update(PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""), DRY_RUN="1", CUDA_VISIBLE_DEVICES="")
    if root:
        e["ROOT"] = str(root)
    e.update(env)
    r = subprocess.run(["bash", os.path.join(ROOT, script)], cwd=str(root or ROOT), capture_output=True, text=True, env=e,
                       stdin=subprocess.DEVNULL, timeout=300)
    return r.returncode, r.stdout + r.stderr


def aux_out(out):
    """jepa_reward.aux_data 의 --out (없으면 None)."""
    m = re.search(r"jepa_reward\.aux_data .*?--out (\S+)", out)
    return m and m.group(1)


def train_out(out):
    """lora_train.train 의 --data·--out (LoRA 폴더)."""
    m = re.search(r"lora_train\.train .*", out)
    assert m, out[-2000:]
    d, o = re.search(r" --data (\S+)", m.group(0)), re.search(r" --out (\S+)", m.group(0))
    assert d and o, m.group(0)
    return d.group(1), o.group(1)


def fake_root(tmp):
    """code 는 진짜를 symlink, ckpt·datasets·workdir 는 가짜 (진짜 자리를 건드리지 않음)."""
    for d in ("shells", "utils_local", "examples"):
        os.symlink(os.path.join(ROOT, d), tmp / d)
    w = tmp / "ckpt/original_ckpt/ours" / WAN; w.mkdir(parents=True); (w / "model_index.json").write_text("{}")
    (tmp / "workdir").mkdir()
    return tmp


@pytest.mark.parametrize("m,meth", [("pgml", "pgml"), ("pgml_trans", "pgmltrans")])
def test_offline_pgml_baselines_and_workdir_latent(m, meth):
    rc, out = sh(FR.format(mode="offline", g="baselines", m=m))
    assert rc == 0, out[-3000:]
    data, lora = train_out(out)
    assert "datasets/physical_aware/aux_latents" not in out          # offline 새 캐시는 datasets/ 에 없음
    assert data.startswith(f"{ROOT}/workdir/offline/exp_main/{WAN}/_data/physical_aware/latents/wan22_"), data
    assert lora.startswith(f"{ROOT}/ckpt/lora_ckpt/baselines/{meth}/{WAN}/B14/") and lora.endswith("/seed=0"), lora


@pytest.mark.parametrize("m,loss", [("pgml", "pgml_loss"), ("pgml_trans", "pgml_trans_loss")])
def test_online_wan22_pgml_keeps_old_place(m, loss):
    rc, out = sh(FR.format(mode="online", g="baselines", m=m))
    assert rc == 0, out[-3000:]
    _, lora = train_out(out)
    assert lora.startswith(f"{ROOT}/ckpt/lora_ckpt/ours/{WAN}/{loss}/B14/"), lora


def test_offline_ours_trans_stays_ours():
    rc, out = sh(FR.format(mode="offline", g="ours", m="lpmc_trans"))
    assert rc == 0, out[-3000:]
    _, lora = train_out(out)
    assert lora.startswith(f"{ROOT}/ckpt/lora_ckpt/ours/{WAN}/ours_trans_loss/B14/"), lora


def test_old_datasets_cache_is_never_used(tmp_path):
    root = fake_root(tmp_path)
    s = FR.format(mode="offline", g="baselines", m="pgml")
    rc, out = sh(s, root)
    assert rc == 0, out[-3000:]
    data, _ = train_out(out)
    assert data.startswith(f"{root}/workdir/offline/exp_main/{WAN}/_data/physical_aware/latents/"), data
    old = root / "datasets/physical_aware/aux_latents" / os.path.basename(data)
    old.mkdir(parents=True); (old / "manifest.json").write_text("{}")
    rc, out = sh(s, root)
    assert rc == 0 and train_out(out)[0] == data, out[-3000:]                # 옛 datasets 캐시는 읽지도 쓰지도 않음
    rc, out = sh(s, root, WAN_DATA_DIR=str(root / "mine"))           # 명시한 폴더가 이김
    assert rc == 0 and train_out(out)[0] == str(root / "mine"), out[-3000:]


@pytest.mark.parametrize("marker", ["lora.safetensors", "resume.pt"])
def test_offline_pgml_uses_old_lora_instead_of_retraining(tmp_path, marker):
    root = fake_root(tmp_path)
    s = FR.format(mode="offline", g="baselines", m="pgml")
    rc, out = sh(s, root)
    assert rc == 0, out[-3000:]
    _, new = train_out(out)
    assert f"/ckpt/lora_ckpt/baselines/pgml/{WAN}/B14/" in new
    old = root / "ckpt/lora_ckpt/ours" / WAN / "pgml_loss/B14" / os.path.relpath(new, f"{root}/ckpt/lora_ckpt/baselines/pgml/{WAN}/B14")
    old.mkdir(parents=True); (old / marker).write_text("x")
    rc, out = sh(s, root)
    assert rc == 0 and train_out(out)[1] == str(old), out[-3000:]
    os.makedirs(new); open(os.path.join(new, marker), "w").write("x")  # 새 자리에 이미 있으면 새 자리
    rc, out = sh(s, root)
    assert rc == 0 and train_out(out)[1] == new, out[-3000:]


def test_b17_b18_data_override_and_default():
    for s, var in (("shells/online/exp_main/phy_aware/vjs/baselines/lora_keeps_fm_loss_on_probe.sh", "B17_DATA"),):
        rc, out = sh(s, **{var: "/x/mine"})
        assert rc == 0 and "--data /x/mine" in out, out[-2000:]
    rc, out = sh("shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh.new_layout", B18_DATA="/x/mine")
    assert rc == 0 and "--data /x/mine" in out, out[-2000:]


def test_fixed_scale_methods_get_own_cache():
    """base (B9) · pgml·pgml_trans·lpmc_trans (B14) 가 같은 latent 폴더의 manifest 를 서로 덮어쓰지 않음."""
    for mode in ("online", "offline"):
        seen = {}
        for g, m in (("baselines", "base"), ("baselines", "pgml"), ("baselines", "pgml_trans"), ("ours", "lpmc_trans")):
            rc, out = sh(FR.format(mode=mode, g=g, m=m))
            assert rc == 0, out[-3000:]
            data, _ = train_out(out)
            assert aux_out(out) == data and data.endswith(f"_{m}"), (m, data)
            assert data.startswith(f"{ROOT}/workdir/{mode}/exp_main/{WAN}/_data/physical_aware/latents/"), data
            seen[m] = data
        assert len(set(seen.values())) == len(seen), seen


def test_b18_own_cache_not_b9():
    rc, out = sh("shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh.new_layout")
    assert rc == 0, out[-3000:]
    d = aux_out(out)
    assert d and d.endswith("_vjs_infonce+vjs_infonce_temporal") and f"--data {d} " in out, d


def test_auto_scale_shared_cache_read_only(tmp_path):
    """scale_prepare 의 공용 캐시 (TRAIN_DATA_SHARED = WAN_DATA_DIR): B9·B14·B18 은 aux_data 없이 같은 폴더를 읽고 clip 목록은 --expect_clips 로 확인."""
    x = str(tmp_path / "wan_704x1280_T=121_openvid64000")
    env = dict(WAN_DATA_DIR=x, B18_DATA=x, TRAIN_DATA_SHARED=x, TRAIN_EXTRA="--lazy_data 1 --epochs 1")
    for g, m in (("baselines", "base"), ("baselines", "pgml"), ("ours", "lpmc_trans")):
        rc, out = sh(FR.format(mode="offline", g=g, m=m), **env)
        assert rc == 0, out[-3000:]
        assert "jepa_reward.aux_data" not in out, m
        data, _ = train_out(out)
        assert data == x and re.search(r"lora_train\.train .*--expect_clips \S+", out), m
    rc, out = sh("shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh.new_layout", **env)
    assert rc == 0 and "jepa_reward.aux_data" not in out and f"--data {x} " in out, out[-2000:]
    rc, out = sh(FR.format(mode="offline", g="baselines", m="base"), WAN_DATA_DIR=x)   # 표시 없이 준 WAN_DATA_DIR 은 예전처럼 aux_data 로 채움
    assert rc == 0 and aux_out(out) == x, out[-2000:]
