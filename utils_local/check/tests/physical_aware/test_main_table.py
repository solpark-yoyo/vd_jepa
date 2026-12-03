"""본 비교 표 (b14_report main_table, make_table_<model>.sh) 와 CogVideoX method front-end (run_<method>_cogvideox.sh) 시험 (CPU, 가짜 workdir)."""
import csv
import glob
import json
import os
import subprocess

import pytest

from utils_local.common import wd_layout as W
from utils_local.physical_aware import b14_report as R

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
S = "vp10_seed42_256x448x17"
S2 = "vp2_10_seed42_256x448x17"
CK = "Wan2.2-TI2V-5B-Diffusers"
CAPS = ["A blender spins, mixing squeezed juice within it.", "Honey diffusing into warm milk.", "Bottle topples off the table."]
GEN = {"ckpt_fp": "a", "H": 256, "W": 448, "T": 17, "nfe": 20, "guidance": 5.0, "fps": 24, "negative_sha": "n", "max_sequence_length": 512}


def _ref(tmp):
    p = os.path.join(tmp, "reference.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["caption", "states_of_matter"])
        w.writerows([[CAPS[0], "solid_fluid"], [CAPS[1], "fluid_fluid"], [CAPS[2], "solid_solid"]])
    return p


def _arm(root, method, kv, s1, s2, gen=None, caps=CAPS, cog=False):
    md = W.method_dir(root, CK, method, kv)
    for b, sc in (("videophy", s1), ("videophy2", s2)):
        e = W.eval_dir(md, b, S); os.makedirs(e, exist_ok=True)
        with open(os.path.join(e, f"{b}_per_video.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
            # caption 끝 마침표를 뺀 꼴 (CogVideoX vrepa_gen 처럼) 도 범주가 맞아야 함
            w.writerows([[f"p{i}_s42.mp4", (c.rstrip(".") if cog else c), sa, pc] for i, (c, (sa, pc)) in enumerate(zip(caps, sc))])
        r = os.path.join(W.record_dir(md, S), "videophy"); os.makedirs(r, exist_ok=True)
        json.dump({"ckpt": {"path": f"/ck/{b}", "files": "f"}}, open(os.path.join(r, f"{b}_fingerprint.json"), "w"))
    r2 = os.path.join(W.record_dir(md, S2), "videophy2"); os.makedirs(r2, exist_ok=True)                 # VideoPhy-2 자기 prompt (make_table 의 vp2_setting) 의 지문
    json.dump({"ckpt": {"path": "/ck/videophy2", "files": "f"}}, open(os.path.join(r2, "videophy2_fingerprint.json"), "w"))
    g = os.path.join(W.record_dir(md, S), "gen"); os.makedirs(g, exist_ok=True)
    json.dump(gen or GEN, open(os.path.join(g, "gen_conf.json"), "w"))
    return md


COG_GEN = {"model_fp": "m", "height": 256, "width": 448, "num_frames": 17, "steps": 50, "guidance": 6.0, "seed": 42, "fps": 8, "scheduler": "s"}
BASE_KV = dict(res="256x448x17", clips="8", steps="40", lr="1e-4", rank="16", batch="1", seed="0")
INF_KV = dict(res="256x448x17", clips="8", steps="40", lr="1e-4", rank="16", lam="0.1", batch="4", nneg="1", K="1", tau="0.1", seed="0")


def _fake(tmp):
    root = str(tmp)
    _arm(root, "baseline", {}, [(0.6, 0.2), (0.1, 0.7), (0.9, 0.9)], [(4, 3), (5, 5), (2, 4)])
    _arm(root, "videorepa", dict(BASE_KV, teacher="VideoMAEv2", layer="13", ds="1", coef="0.5", margin="0.1"),
         [(0.6, 0.6), (0.6, 0.6), (0.1, 0.1)], [(4, 4), (4, 4), (1, 1)])
    _arm(root, "vjs_infonce", dict(INF_KV, neg="0.1"), [(0.6, 0.6)] * 3, [(4, 4)] * 3)
    _arm(root, "vjs_infonce", dict(INF_KV, neg="0.25"), [(0.1, 0.1)] * 3, [(1, 1)] * 3)
    for x in ("_tables", "_runs", "_data"):                                             # '_' 폴더는 행이 아님 (eval 이 있어도)
        os.makedirs(W.eval_dir(os.path.join(W.wd(root), CK, x), "videophy", S), exist_ok=True)
        open(os.path.join(W.eval_dir(os.path.join(W.wd(root), CK, x), "videophy", S), "videophy_per_video.csv"), "w").close()
    return root


def test_discover_labels_and_values(tmp_path):
    root = _fake(tmp_path); ref = _ref(str(tmp_path))
    out = str(tmp_path / "t" / "main_table")
    res = R.main_table(root, CK, S, ref, out)
    names = [r["arm"] for r in res]
    assert names == ["baseline", "VideoREPA", "ours (vjs_infonce) neg=0.1", "ours (vjs_infonce) neg=0.25"]
    b = res[0]
    assert b["VideoPhy SA"] == pytest.approx(2 / 3) and b["VideoPhy PC"] == pytest.approx(2 / 3)
    assert b["VideoPhy-2 SA"] == pytest.approx(2 / 3) and b["VideoPhy-2 PC"] == pytest.approx(2 / 3)
    assert b["Solid-Fluid n"] == 1 and b["Solid-Fluid SA"] == 1.0 and b["Solid-Fluid PC"] == 0.0 and b["no_category"] == 0
    rows = list(csv.reader(open(out + ".csv")))
    assert rows[0][:6] == ["arm", "n", "VideoPhy SA ↑", "VideoPhy PC ↑", "VideoPhy-2 SA ↑", "VideoPhy-2 PC ↑"]
    assert rows[1][2] == "0.67"                                                         # 0–1 소수 둘째 자리
    assert open(out + "_rows.tsv").read().splitlines()[2].startswith("ours (vjs_infonce) neg=0.1\tworkdir/")
    assert not glob.glob(out + "*.tmp")


def test_rows_filter_and_dry_run_writes_nothing(tmp_path):
    root = _fake(tmp_path); ref = _ref(str(tmp_path))
    out = str(tmp_path / "t" / "main_table")
    assert R.main_table(root, CK, S, ref, out, rows_sel="baseline,vjs_infonce", dry_run=True) is None
    assert not os.path.exists(os.path.dirname(out))
    res = R.main_table(root, CK, S, ref, out, rows_sel="baseline,vjs_infonce/res=256x448x17/clips=8/steps=40/lr=1e-4/rank=16/lam=0.1/neg=0.25/batch=4/nneg=1/K=1/tau=0.1/seed=0")
    assert [r["arm"] for r in res] == ["baseline", "ours (vjs_infonce)"]               # 한 설정만 고르면 key 를 붙이지 않음


def test_refuses_different_eval_conditions(tmp_path):
    root = _fake(tmp_path); ref = _ref(str(tmp_path))
    _arm(root, "base", BASE_KV, [(0.6, 0.6)] * 3, [(4, 4)] * 3, gen=dict(GEN, nfe=50))
    with pytest.raises(SystemExit, match="평가 조건이 다름"):
        R.main_table(root, CK, S, ref, str(tmp_path / "t" / "x"))
    R.main_table(root, CK, S, ref, str(tmp_path / "t" / "y"), rows_sel="baseline,videorepa")      # 고르면 됨


def test_cogvideox_gen_conf_and_caption_without_period(tmp_path):
    root = str(tmp_path); ref = _ref(root)
    md = _arm(root, "baseline", {}, [(0.6, 0.6)] * 3, [(4, 4)] * 3, cog=True)
    md2 = _arm(root, "videorepa_released", {}, [(0.1, 0.1)] * 3, [(1, 1)] * 3, cog=True)
    for m, lora in ((md, None), (md2, "abc")):                                           # CogVideoX: record/<S>/gen_conf.json, LoRA 항목은 비교에서 뺌
        g = os.path.join(W.record_dir(m, S), "gen")
        os.remove(os.path.join(g, "gen_conf.json")); os.rmdir(g)
        json.dump(dict(COG_GEN, lora_sha256=lora, lora_scale=None if lora is None else 0.5), open(os.path.join(W.record_dir(m, S), "gen_conf.json"), "w"))
    res = R.main_table(root, CK, S, ref, str(tmp_path / "t" / "z"))
    assert [r["arm"] for r in res] == ["baseline", "VideoREPA (released)"]
    assert res[0]["no_category"] == 0 and res[0]["Fluid-Fluid n"] == 1


def _gen_txt(md, prompt_name, text):
    d = os.path.join(md, "record", prompt_name); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "generation.txt"), "w").write(text + "\n")


def test_discover_finds_new_root_only(tmp_path):
    root = _fake(tmp_path)
    assert {m for m, _, _ in R.discover(root, CK, S)} == {"baseline", "videorepa", "vjs_infonce"}
    assert all(os.sep + os.path.join("workdir", "online", "exp_main", CK) + os.sep in d for _, _, d in R.discover(root, CK, S))


def test_generation_mismatch_left_out_and_main_table_stops(tmp_path):
    """같은 eval/<bench>/<N> 폴더라도 generation.txt 가 요청 setting 과 다르면: discover·rows 는 빼고, main_table 은 method 이름과 함께 멈춤."""
    from utils_local.physical_aware import bench_plan as BP
    root = str(tmp_path); ref = _ref(root)
    a = _arm(root, "baseline", {}, [(0.6, 0.6)] * 3, [(4, 4)] * 3)
    b = _arm(root, "wmreward", {}, [(0.1, 0.1)] * 3, [(1, 1)] * 3)
    _gen_txt(a, "videophy", "42_256x448x17"); _gen_txt(b, "videophy", "42_480x832x81")
    assert [m for m, _, _ in R.discover(root, CK, S)] == ["baseline"]
    assert [r[0] for r in BP.plan_rows(root, CK, S)] == ["baseline"]
    with pytest.raises(SystemExit, match="wmreward.*42_480x832x81"):
        R.main_table(root, CK, S, ref, str(tmp_path / "t" / "x"))
    assert not os.path.exists(str(tmp_path / "t" / "x.csv"))
    assert [r["arm"] for r in R.main_table(root, CK, S, ref, str(tmp_path / "t" / "y"), rows_sel="baseline")] == ["baseline"]     # ROWS 로 빼면 통과
    _gen_txt(b, "videophy", "42_256x448x17")
    assert len(R.main_table(root, CK, S, ref, str(tmp_path / "t" / "z"))) == 2


def test_generation_mismatch_of_other_benchmark_stops(tmp_path):
    root = str(tmp_path); ref = _ref(root)
    a = _arm(root, "baseline", {}, [(0.6, 0.6)] * 3, [(4, 4)] * 3)
    _gen_txt(a, "videophy", "42_256x448x17"); _gen_txt(a, "videophy2", "7_256x448x17")
    with pytest.raises(SystemExit, match="baseline: videophy2 의 generation.txt"):
        R.main_table(root, CK, S, ref, str(tmp_path / "t" / "x"), vp2_setting=S2)


def test_same_and_table_stop_on_generation_mismatch(tmp_path):
    a = _arm(str(tmp_path), "baseline", {}, [(0.6, 0.6)] * 3, [(4, 4)] * 3)
    _gen_txt(a, "videophy", "42_480x832x81")
    with pytest.raises(SystemExit, match="generation.txt"):
        R.resolve(a, S)


def test_offline_pool_log_with_relative_shell_path(tmp_path):
    """bash shells/offline/… (상대 경로) 로 실행해도 POOL_LOG·WD_MODE 가 offline 이고 python 까지 전해짐."""
    d = tmp_path / "shells" / "offline"; d.mkdir(parents=True)
    (d / "x.sh").write_text(f'''ROOT="{tmp_path}"; source "{ROOT}/shells/others/_paths.sh"; source "{ROOT}/shells/others/physical_aware/_gpu_pool.sh"
pool_init Wan2.1-T2V-1.3B-Diffusers; echo "$POOL_LOG"; python3 -c "import os; print(os.environ['WD_MODE'], os.environ['WD_EXP'])"''')
    env = {k: v for k, v in os.environ.items() if k not in ("WD_MODE", "WD_EXP", "FRONT_MODE", "SMOKE")}
    r = subprocess.run(["bash", "shells/offline/x.sh"], cwd=tmp_path, env=dict(env, DRY_RUN="1", PATH="/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", "")), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.split() == [f"{tmp_path}/workdir/offline/exp_main/Wan2.1-T2V-1.3B-Diffusers/_runs/physical_aware/pool", "offline", "exp_main"]


def _drop_vp2(md):
    os.remove(os.path.join(W.eval_dir(md, "videophy2", S), "videophy2_per_video.csv"))


def test_partial_videophy2_still_compares_rows_that_have_it(tmp_path):
    root = str(tmp_path); ref = _ref(root)
    a = _arm(root, "baseline", {}, [(0.6, 0.6)] * 3, [(4, 4)] * 3)
    b = _arm(root, "base", BASE_KV, [(0.6, 0.6)] * 3, [(4, 4)] * 3)
    c = _arm(root, "videorepa", dict(BASE_KV, teacher="VideoMAEv2", layer="13", ds="1", coef="0.5", margin="0.1"), [(0.6, 0.6)] * 3, [(4, 4)] * 3)
    _drop_vp2(c)
    res = R.main_table(root, CK, S, ref, str(tmp_path / "t" / "ok"))                    # 없는 행은 n/a, 있는 행끼리 같으면 통과
    assert [r["VideoPhy-2 SA"] is None for r in res] == [False, False, True]
    p = os.path.join(W.eval_dir(b, "videophy2", S), "videophy2_per_video.csv")
    rows = list(csv.reader(open(p))); rows[1][1] = "다른 caption"
    csv.writer(open(p, "w", newline="")).writerows(rows)
    with pytest.raises(SystemExit, match="평가 조건이 다름"):
        R.main_table(root, CK, S, ref, str(tmp_path / "t" / "bad"))
    json.dump({"ckpt": {"path": "/other", "files": "f"}}, open(os.path.join(W.record_dir(a, S), "videophy", "videophy2_fingerprint.json"), "w"))
    with pytest.raises(SystemExit, match="평가 조건이 다름"):
        R.main_table(root, CK, S, ref, str(tmp_path / "t" / "bad2"), rows_sel="baseline,base")


@pytest.mark.parametrize("bad", ["nan", "inf", "1.5"])
def test_main_table_rejects_bad_score(tmp_path, bad):
    root = _fake(tmp_path); ref = _ref(str(tmp_path))
    p = os.path.join(W.eval_dir(W.method_dir(root, CK, "baseline", {}), "videophy", S), "videophy_per_video.csv")
    rows = list(csv.reader(open(p))); rows[1][2] = bad
    csv.writer(open(p, "w", newline="")).writerows(rows)
    with pytest.raises(SystemExit):
        R.main_table(root, CK, S, ref, str(tmp_path / "t" / "x"))


@pytest.mark.parametrize("gen", [{"ckpt_fp": "a"}, dict(GEN, nfe=None), dict(GEN, negative_sha="")])
def test_main_table_rejects_missing_wan_gen_keys(tmp_path, gen):
    root = str(tmp_path); ref = _ref(root)
    for m, kv in (("baseline", {}), ("base", BASE_KV)):                                  # 모든 행이 똑같이 비어 있어도 통과하면 안 됨
        md = _arm(root, m, kv, [(0.6, 0.6)] * 3, [(4, 4)] * 3)
        json.dump(gen, open(os.path.join(W.record_dir(md, S), "gen", "gen_conf.json"), "w"))
    with pytest.raises(SystemExit, match="필수 key"):
        R.main_table(root, CK, S, ref, str(tmp_path / "t" / "x"))


@pytest.mark.parametrize("gen", [{}, {"lora_sha256": None}, dict(COG_GEN, steps=None)])
def test_main_table_rejects_empty_cog_gen_conf(tmp_path, gen):
    root = str(tmp_path); ref = _ref(root)
    for m in ("baseline", "videorepa_released"):
        md = _arm(root, m, {}, [(0.6, 0.6)] * 3, [(4, 4)] * 3)
        g = os.path.join(W.record_dir(md, S), "gen"); os.remove(os.path.join(g, "gen_conf.json")); os.rmdir(g)
        json.dump(gen, open(os.path.join(W.record_dir(md, S), "gen_conf.json"), "w"))
    with pytest.raises(SystemExit, match="필수 key"):
        R.main_table(root, CK, S, ref, str(tmp_path / "t" / "x"))


def _sh(args, env=None, cwd=ROOT):
    e = dict(os.environ, PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""), DRY_RUN="1")
    e.update(env or {})
    return subprocess.run(["bash", *args], cwd=cwd, env=e, capture_output=True, text=True, timeout=300)


def test_make_table_shell_on_fake_root(tmp_path):
    root = _fake(tmp_path)
    for d in ("utils_local", "shells", "examples"):                                       # 가짜 ROOT 에서 code 는 진짜 것 (시험용 symlink)
        os.symlink(os.path.join(ROOT, d), os.path.join(root, d))
    os.makedirs(os.path.join(root, "utils_local_ref"), exist_ok=True)
    ref = _ref(root)
    r = _sh([os.path.join(root, "shells/online/exp_main/_all/make_full_table_wan22.sh")], env={"ROOT": root, "REFERENCE": ref, "DRY_RUN": "0"}, cwd=root)
    assert r.returncode == 0, r.stdout + r.stderr
    td = W.table_dir(root, CK, "videophy", S, "main")
    assert os.path.isfile(os.path.join(td, "main_table.md")) and "ours (vjs_infonce) neg=0.25" in open(os.path.join(td, "main_table.md")).read()


FRONTS = sorted(glob.glob(os.path.join(ROOT, "shells/*/exp_main/_rows/*/*_cogvideox.sh")))


@pytest.mark.parametrize("f", FRONTS, ids=[os.path.relpath(f, ROOT) for f in FRONTS])
def test_cogvideox_fronts_dry_run(f):
    r = _sh([f])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    m = os.path.basename(f)[:-len("_cogvideox.sh")]
    m = {"videorepa_official": "videorepa_released"}.get(m, m)          # 공식 설정 shell 은 공개 LoRA method 폴더에 씀
    mode = "offline" if "/shells/offline/" in f else "online"
    assert f"workdir/{mode}/exp_main/CogVideoX-5b/{m}" in r.stdout
    assert "DRY_RUN" in r.stdout or "[Done]" in r.stdout


def test_fronts_set_and_refuse_keys():
    on = os.path.join(ROOT, "shells/online/exp_main/_rows")
    r = _sh([f"{on}/ours/aprx_vjs_cogvideox.sh"], env={"LR": "5e-5", "STEPS": "80", "LAM": "0.5"})
    assert r.returncode == 0 and "aprx_vjs/res=384x576x25/clips=8/steps=80/lr=5e-5/rank=128/alpha=64/warmup=8/lam=0.5/" in r.stdout
    assert _sh([f"{on}/baselines/baseline_cogvideox.sh"], env={"LR": "1e-3"}).returncode == 2
    assert _sh([f"{on}/baselines/videorepa_released_cogvideox.sh"], env={"EVAL_SEED": "7"}).returncode == 2
    off = os.path.join(ROOT, "shells/offline/exp_main/_rows")
    assert _sh([f"{off}/ours/vjs_rw_cogvideox.sh"], env={"RANK": "64"}).returncode == 2
    r = _sh([f"{off}/baselines/base_cogvideox.sh"])
    assert "res=480x720x49/clips=all/steps=200" in r.stdout and "videorepa_released" not in r.stdout.split("arms=")[1].split("|")[0]


def test_main_table_refuses_partial_evaluation(tmp_path):
    """생성 목록보다 평가가 적은 행 (부분 평가) 은 표에 넣지 않음. 범주 표의 개수는 video 수로 적음."""
    root = str(tmp_path); ref = _ref(root)
    md = _arm(root, "baseline", {}, [(0.6, 0.2)] * 3, [(4, 3)] * 3)
    lp = os.path.join(W.record_dir(md, S), "gen", "list.csv")
    def write(n):
        with open(lp, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"])
            w.writerows([[f"videos/p{i}_s42.mp4", f"p{i}", 42, (CAPS + ["Extra prompt."])[i]] for i in range(n)])
    write(3)
    out = str(tmp_path / "t" / "main_table")
    R.main_table(root, CK, S, ref, out)
    assert "video 수" in open(out + ".md").read() and "prompt 수" not in open(out + ".md").read()
    write(4)
    with pytest.raises(SystemExit, match="생성 목록과 다름"):
        R.main_table(root, CK, S, ref, str(tmp_path / "t2" / "main_table"))
