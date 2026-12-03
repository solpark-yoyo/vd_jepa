"""B15·B15vp2 DRY_RUN (CPU): workdir 규칙 2026-11-18 의 method 폴더·setting·표 폴더로 인자를 넘기고, 아무 폴더도 만들지 않음."""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def _run(rel, **kw):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B15", "B_PYTHON")) and k not in ("ROOT", "GPU_LOCK")}
    env.update(DRY_RUN="1", **kw)
    return subprocess.run(["bash", os.path.join(ROOT, rel)], env=env, capture_output=True, text=True, timeout=120)


def test_b15_online_dry_run_layout():
    s = "vp10_seed42_160x224x9"
    td = os.path.join(ROOT, "workdir/online/exp_main/CogVideoX-5b/_tables/physical_aware/videophy", s)
    assert not os.path.exists(td)
    r = _run("shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh", B15_H="160", B15_W="224", B15_T="9")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    o = r.stdout
    for m in ("baseline", "videorepa_released", "baseline_authors_videos", "videorepa_released_authors_videos"):
        for b in ("videophy", "videophy2"):
            assert f"workdir/online/exp_main/CogVideoX-5b/{m}/eval/physical_aware/{b}/10 " in o, (m, b)
        assert f"workdir/online/exp_main/CogVideoX-5b/{m}/record/videophy/10/videophy " in o, m
    assert f"--out_videos {ROOT}/workdir/online/exp_main/CogVideoX-5b/baseline/results/videophy " in o
    assert f"--out {td}/B15/B15_table" in o
    tab = o.split("vrepa_table", 1)[1].split("--out", 1)[0]
    assert f"{td}/B15/record/inputs/baseline" in tab and "res=" not in tab   # 표 인자는 inputs/ 사본 ('=' 가 든 method 경로를 넘기지 않음)
    assert not os.path.exists(td)                                  # DRY_RUN 은 폴더를 만들지 않음


def test_b15_rejects_bad_setting():
    r = _run("shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh", B15_SETTING="../x")
    assert r.returncode == 2


def test_b15vp2_dry_run_layout():
    s = "vp2_3_seed42_160x224x9"
    td = os.path.join(ROOT, "workdir/online/exp_main/CogVideoX-5b/_tables/physical_aware/videophy2", s, "B15vp2")
    r = _run("shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces_videophy2.sh", B15V_N="3", B15V_H="160", B15V_W="224", B15V_T="9")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    o = r.stdout
    for m in ("baseline", "videorepa_released"):
        assert f"workdir/online/exp_main/CogVideoX-5b/{m}/eval/physical_aware/videophy2/3" in o
        assert f"workdir/online/exp_main/CogVideoX-5b/{m}/results/videophy2" in o
    assert f"{td}/record/vp2_pick.txt" in o
    assert not os.path.exists(td)
