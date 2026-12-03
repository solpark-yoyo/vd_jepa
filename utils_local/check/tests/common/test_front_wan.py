"""method 별 Wan front-end (shells/{online,offline}/exp_main/_rows/{baselines,ours}/<method>_wan.sh) 의 DRY_RUN 시험.

각 front-end 를 DRY_RUN=1 로 돌려 rc 0, 출력에 기대 method 폴더 (shells/others/_paths.sh 규칙 = utils_local.common.wd_layout) 의 results·eval 자리가 나오는지,
workdir·ckpt 에 아무것도 새로 생기지 않는지 본다. GPU·가중치 없이 CPU 만.
"""
import os
import subprocess
import time

from unittest import mock

import pytest

from utils_local.common import wd_layout as L

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CK = "Wan2.2-TI2V-5B-Diffusers"
MODE = {"online": dict(res="256x448x17", clips="8", steps="40", setting="vp10_seed42_256x448x17"),
        "offline": dict(res="704x1280x121", clips="all", steps="200", setting="vp344_seed42_704x1280x121")}
KEYS = {  # method: (group, online 설정 key, offline 설정 key)
    "baseline": ("baselines", {}, {}),
    "base": ("baselines", {}, {}),
    "videorepa": ("baselines", dict(teacher="VideoMAEv2", layer="13", ds="1", coef="0.5", margin="0.1"),
                  dict(teacher="VideoMAEv2", layer="13", ds="1", coef="0.5", margin="0.1")),
    "pgml": ("baselines", dict(lam="0.1"), dict(lam="0.1")),
    "pgml_trans": ("baselines", dict(lam="0.1"), dict(lam="0.1")),
    "wmreward": ("baselines", dict(ncand="4"), dict(ncand="4")),
    "aprx_vjs": ("ours", dict(lam="0.1", topk="3", jT="8", js="2"), dict(lam="0.1", topk="8", jT="16", js="6")),
    "vjs_rw": ("ours", dict(beta="1.0", sign="1", group="all", jT="8", js="2"), dict(beta="1.0", sign="1", group="all", jT="16", js="6")),
    "vjs_rw_temporal": ("ours", dict(beta="1.0", sign="1", group="all", jT="8", js="2"), dict(beta="1.0", sign="1", group="all", jT="16", js="6")),
    "vjs_draft": ("ours", dict(topk="3", jT="8", js="2"), dict(topk="8", jT="16", js="6")),
    "lpmc_trans": ("ours", dict(lam="0.1"), dict(lam="0.1")),
    "vjs_infonce": ("ours", dict(lam="0.1", neg="0.1", batch="4", nneg="1", K="1", tau="0.1"), dict(lam="0.1", neg="0.1", batch="4", nneg="1", K="1", tau="0.1")),
    "vjs_infonce_temporal": ("ours", dict(lam="0.1", neg="0.1", batch="4", nneg="1", K="1", tau="0.1"),
                             dict(lam="0.1", neg="0.1", batch="4", nneg="1", K="1", tau="0.1")),
}
CASES = [(mode, m) for mode in MODE for m in KEYS]


def expect_mdir(mode, m):
    g, kon, koff = KEYS[m]
    c = MODE[mode]
    if m in L.NO_TRAIN:
        kv = dict(kon if mode == "online" else koff)
    else:
        kv = dict(res=c["res"], clips=c["clips"], steps=c["steps"], lr="1e-4", rank="16", seed="0")
        if not m.startswith("vjs_infonce"):
            kv["batch"] = "1"
        kv.update(kon if mode == "online" else koff)
    with mock.patch.dict(os.environ, WD_MODE=mode, WD_EXP="exp_main"):
        return os.path.relpath(L.method_dir(ROOT, CK, m, kv), ROOT)


def test_expected_base_matches_b2c():
    assert expect_mdir("online", "base") == f"workdir/online/exp_main/{CK}/base/res=256x448x17/clips=8/steps=40/lr=1e-4/rank=16/batch=1/seed=0"


@pytest.mark.parametrize("mode,m", CASES)
def test_front_dry_run(mode, m):
    g = KEYS[m][0]
    sh = os.path.join(ROOT, "shells", mode, "exp_main", "_rows", g, f"{m}_wan22.sh")
    assert os.path.isfile(sh), sh
    env = dict(os.environ, DRY_RUN="1", PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""))
    for k in ("LR", "STEPS", "CLIPS", "SEED", "EVAL_SET", "H", "W", "T", "K", "LAM", "NEG", "TAU", "BATCH", "RANK", "WD_MODE", "WD_EXP", "SMOKE"):
        env.pop(k, None)
    top = os.path.join(ROOT, "workdir")
    before = set(os.listdir(top))
    t0 = time.time()
    r = subprocess.run(["bash", sh], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    md = expect_mdir(mode, m)
    s = MODE[mode]["setting"]
    assert f"{md}/results/{L.prompt_name(s)}" in out or f"{md}/eval/{L.TOPIC}/videophy/{L.prompt_n(s)}" in out, (md, out[-3000:])
    assert set(os.listdir(top)) == before                       # workdir 바로 아래 새 폴더 없음
    ck = os.path.join(top, mode, "exp_main", CK)
    if os.path.isdir(ck):                                        # 바탕 폴더 아래 새로 생긴 것 없음 (DRY_RUN 은 쓰지 않음)
        assert not [p for p in os.listdir(ck) if os.lstat(os.path.join(ck, p)).st_mtime > t0]


def test_front_bad_eval_set():
    sh = os.path.join(ROOT, "shells", "online", "exp_main", "_rows", "baselines", "pgml_wan22.sh")
    env = dict(os.environ, DRY_RUN="1", EVAL_SET="vpfirst8", PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""))
    r = subprocess.run(["bash", sh], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "vp10·vp10first1·vp344 만" in r.stderr


def test_front_override_changes_dir():
    sh = os.path.join(ROOT, "shells", "online", "exp_main", "_rows", "ours", "aprx_vjs_wan22.sh")
    env = dict(os.environ, DRY_RUN="1", LR="5e-5", LAM="0.5", SEED="1", PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""))
    r = subprocess.run(["bash", sh], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert f"workdir/online/exp_main/{CK}/aprx_vjs/res=256x448x17/clips=8/steps=40/lr=5e-5/rank=16/lam=0.5/batch=1/topk=3/jT=8/js=2/seed=1/" in r.stdout + r.stderr
