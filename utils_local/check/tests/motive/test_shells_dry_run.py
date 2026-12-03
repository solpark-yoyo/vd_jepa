"""[motive] 입구 shell DRY_RUN 시험 (명령만 출력, GPU·python 실행 없음): rc 0 · 출력 경로 · 공용 data 재사용 · FT seed · SCALE · SMOKE · online GPU 규칙."""
import hashlib
import os
import subprocess
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
DC = "exp_main/data_curation"
ARMS = {"base": "baselines", "full_ft": "baselines", "random": "baselines", "motion_magnitude": "baselines",
        "motive": "ours", "motive_wo_motion_mask": "ours", "voe_surprise": "ours",
        "vjepa_feat": "baselines", "wmreward": "baselines"}
MW = "Wan2.2-TI2V-5B-Diffusers/motive"
_TMP = tempfile.mkdtemp(prefix="motive_dry_")                     # 작은 가짜 OpenVid csv (진짜 856 MB 는 shell 마다 sha 3 초)
CSV = os.path.join(_TMP, "openvid.csv")
open(CSV, "w").write("video,caption,aesthetic score,motion score,temporal consistency score,camera motion,frame,fps,seconds\n")
TAG = hashlib.sha256(open(CSV, "rb").read()).hexdigest()[:8]
qh = lambda types, short="0": hashlib.sha256(f"{types}|{short}|".encode()).hexdigest()[:8]   # body 의 QHASH (입력 순서 포함)
DKEY = {"online": f"data=openvid-{TAG}/pool=40/q=2x1-{qh('roll,spin')}/res=256x448x33/fps=16/min=4",
        "offline": f"data=openvid-{TAG}/pool=1000/q=10x5-{qh('compress,bounce,roll,explode,float,free_fall,slide,spin,stretch,swing')}/res=480x832x81/fps=16"}
SETTING = {"online": "vpfirst2_seed0_256x448x33_fps16_nfe20", "offline": "vpfirst100_seed0_480x832x81_fps16_nfe50"}


def run(rel, *args, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("GPU", "GPUS", "ARM", "ARMS", "STAGES", "SMOKE", "MOTIVE_MODE", "NUM_GPUS", "DETACH", "SEEDS", "SEED", "SCALE",
                                                       "CONFIG", "FLOW_MODE", "VERDICT", "QUERY_FIXED", "ALLOW_SHORT", "POOL_N", "EVAL_SET", "REPEAT",
                                                       "T_FIX", "GRAD_PROJ_CACHE_GB", "SHARE_GPU_LOCK", "EVAL_FOLLOW", "VP2_RETRY", "ALLOW_QUERY_LOSS", "SEL_SEED", "PAIRS", "N_BOOT", "SEL_FROM", "CPU_OFFLOAD", "GEN_BATCH", "MIN_SECONDS", "SETTING")}
    e.update(DRY_RUN="1", CUDA_VISIBLE_DEVICES="", OPENVID_CSV=CSV); e.update(env)
    p = subprocess.run(["bash", os.path.join(ROOT, rel), *args], cwd=ROOT, env=e, capture_output=True, text=True, timeout=180)
    return p.returncode, p.stdout + p.stderr


def entry(mode, arm):
    return f"shells/{mode}/{DC}/{ARMS[arm]}/{arm}.sh"


@pytest.mark.parametrize("mode", ["online", "offline"])
@pytest.mark.parametrize("arm", list(ARMS))
def test_arm_entry(mode, arm):
    rc, out = run(entry(mode, arm), GPU="2")
    assert rc == 0, out
    w, dkey, setting = f"workdir/{mode}/exp_main/{MW}", DKEY[mode], SETTING[mode]
    assert f"/results/{setting}" in out and f"/eval/videophy2/{setting}" in out and f"/eval/dynamic_degree/{setting}" in out
    assert "utils_local.motive.table" not in out and "[Done] motive" in out
    if arm == "base":
        assert f"{w}/base/results/{setting}" in out and "utils_local.motive.lists" not in out and "utils_local.motive.finetune" not in out
        assert out.count("utils_local.jepa_reward.gen --ckpt") == 1
        return
    seeds = ["0"] if mode == "online" else ["0", "1", "2"]
    D = f"{w}/_data/{dkey}/record"
    assert f"{D}/lists" in out and f"{D}/latents" in out and "utils_local.motive.run_check lists" in out
    o = out.replace(ROOT + "/", "")
    assert "latents valid --ckpt" in o and f"--list {D}/lists/pool.csv --video_root" in o and f"--out {D}/lists/pool_valid.csv --T" in o
    assert f"--pool_list {D}/lists/pool_valid.csv" in out.replace(ROOT + "/", "")        # 모든 선택이 같은 valid pool
    for s in seeds:
        assert f"/seed={s}/results/ckpt" in out and f"/seed={s}/record/selection" in out and f"--seed {s}" in out
    assert out.count("utils_local.motive.finetune ") == len(seeds)
    assert "utils_local.motive.db_compare --sel" in out and f"{D}/db_compare/" in out
    if mode == "online":
        assert "--mode lora" in out and "--max_steps 20" in out and "/results/ckpt/lora.safetensors" in out
    else:
        assert "--mode full" in out and "--repeat 50" in out and "--global_batch 4" in out and "--num_gpus 4" in out
        assert "utils_local.motive.gen_ft --transformer" in out and "/results/ckpt/transformer" in out
    assert (f"{D}/flow/pair" in out) == (arm in ("motive", "motive_wo_motion_mask", "motion_magnitude"))
    assert ("vjepa_proxy.extract" in out) == (arm in ("voe_surprise", "vjepa_feat"))
    assert ("utils_local.motive.wmreward_pool" in out) == (arm == "wmreward")
    if arm == "wmreward":
        o = out.replace(ROOT + "/", "")
        assert f"--pool_list {D}/lists/pool_valid.csv --video_root" in o and f"--out {D}/wmreward/scores.jsonl" in o
        assert f"select wmreward --pool_list {D}/lists/pool_valid.csv --scores {D}/wmreward/scores.csv --video_root datasets/openvid/{'train_64k' if mode == 'online' else 'videos'} --frac 0.1" in o
        assert f"{w}/wmreward/{dkey}/wmr=center4/frac=0.1/ft=" in out
    if arm == "vjepa_feat":
        o = out.replace(ROOT + "/", "")
        assert f"extract --list {D}/lists/queries_valid.csv" in o and f"--out {D}/voe_query/vjepa_raw_v2" in o
        assert f"--pool_raw {D}/voe/vjepa_raw_v2 --query_raw {D}/voe_query/vjepa_raw_v2" in o and "--feat_key feat_s4f --mode query --tau_pct 90" in o
        assert f"{w}/vjepa_feat/{dkey}/feat=s4f/mode=query/tau=90/frac=0.1/ft=" in out
    if arm == "motive":
        assert f"{D}/grads/mask=pair/red=mean/t=751/proj=512/pool" in out and "--mask motion" in out and "--query_list" in out
        assert "/mask=pair/red=mean/t=751/proj=512/tau=90/frac=0.1/ft=" in out and "--flow_mode pair" in out
    if arm == "motive_wo_motion_mask":
        assert "grads/mask=none/" in out and "--mask none" in out and "--name motive_wo_motion_mask" in out
    if arm == "voe_surprise":
        assert f"--out {D}/voe/vjepa_raw_v2" in out.replace(ROOT + "/", "") and "--raw_ver v2 --center_sec 4.0" in out
        assert "utils_local.motive.select voe" in out and f"--raw {D}/voe/vjepa_raw_v2" in out.replace(ROOT + "/", "")
        assert f"{w}/voe_surprise/{dkey}/voe=v2/frac=0.1/ft=" in out
    if arm in ("full_ft", "random"):
        assert "utils_local.motive.grads" not in out


@pytest.mark.parametrize("mode", ["online", "offline"])
def test_table_and_run_all(mode):
    rc, out = run(f"shells/{mode}/{DC}/make_table.sh", GPU="2")
    assert rc == 0, out
    n_seed = 1 if mode == "online" else 3
    assert out.count("--arm ") == 1 + 8 * n_seed and f"workdir/{mode}/exp_main/{MW}/_tables/{SETTING[mode]}/" in out
    assert "--compare voe_surprise:motive" in out and "man:" in out and "utils_local.motive.gen" not in out
    assert f"--verdict {0 if mode == 'online' else 1}" in out                       # online 기능 확인 = 판정 없음
    rc, out = run(f"shells/{mode}/{DC}/run_all.sh", GPU="2")
    assert rc == 0, out
    assert out.count("utils_local.motive.lists ") == 1                      # 공용 단계는 한 번
    assert out.count("utils_local.motive.latents --ckpt") == 2 and out.count("utils_local.motive.latents valid") == 2
    assert out.count("utils_local.motive.grads --ckpt") == 4                # (motive, wo_mask) × (pool, query)
    assert out.count("vjepa_proxy.extract") == 2 and out.count("utils_local.motive.db_compare") == 1 and out.count("motive.wmreward_pool") == 1
    assert out.count("utils_local.motive.finetune ") == 8 * n_seed and "utils_local.motive.table" in out
    assert "--compare voe_surprise:motive\\,voe_surprise:wmreward\\,voe_surprise:vjepa_feat" in out       # run_cmd 의 printf %q


def test_scale_paper_and_seeds():
    rc, out = run(entry("offline", "motive"), SCALE="paper", SEEDS="0 5")
    assert rc == 0, out
    assert "/pool=10000/q=10x5-" in out and "vpfirst50_seed0_480x832x81_fps16_nfe50" in out and "/seed=5/" in out and "/seed=1/" not in out
    assert run(entry("offline", "motive"), SCALE="huge")[0] == 2
    assert run(entry("offline", "motive"), SEEDS="0 0")[0] == 2


def test_a6000_12h_config():
    rc, out = run(f"shells/online/{DC}/run_all.sh", GPU="2", CONFIG="a6000_12h")
    assert rc == 0, out
    dk = f"cfg=a6000_12h/data=openvid-{TAG}/pool=1000/q=10x5-{qh('compress,bounce,roll,explode,float,free_fall,slide,spin,stretch,swing')}/res=352x640x81/fps=16"
    st = "vpfirst50_seed0_352x640x81_fps16_nfe50"
    assert f"workdir/online/exp_main/{MW}/_data/{dk}/record/lists" in out and f"/results/{st}" in out and f"{MW}/base/results/{st}" in out
    assert "--mode lora" in out and "--repeat 5" in out and "--global_batch 1" in out and "--max_steps" not in out and "--rank 16" in out
    assert "/ft=lora/lr=1e-5/rep=5/gb=1/rank=16/seed=0/" in out and "/seed=1/" not in out and "--num_gpus 1" in out
    assert "--H 352 --W 640 --T 81 --nfe 50 --fps 16" in out and "--min_seconds 5.0625" in out and "--verdict 1" in out
    assert "--proj_cache_gb 20" in out
    rc, out = run(f"shells/online/{DC}/ours/motive.sh", GPU="2", CONFIG="a6000_12h", POOL_N="200", EVAL_SET="vpfirst10", REPEAT="2")
    assert rc == 0 and "/pool=200/" in out and "vpfirst10_seed0_352x640x81" in out and "--repeat 2" in out
    assert run(f"shells/offline/{DC}/ours/motive.sh", CONFIG="a6000_12h")[0] == 2
    assert run(f"shells/online/{DC}/ours/motive.sh", GPU="2", CONFIG="nope")[0] == 2


def test_parallel_stage_files_disjoint():
    """a6000_12h: lists 뒤 'latents valid' · flow · voe 를 따로 돌림 → 쓰는 자리·입력 목록·log 가 겹치지 않음."""
    outs = {}
    for st in ("latents valid", "flow", "voe"):
        rc, outs[st] = run(f"shells/online/{DC}/run_all.sh", GPU="2", CONFIG="a6000_12h", STAGES=st, SHARE_GPU_LOCK="1")
        assert rc == 0, outs[st]
    o = {k: "\n".join(l for l in v.replace(ROOT + "/", "").splitlines() if l.startswith("+ ")) for k, v in outs.items()}   # 명령 줄만
    assert "vjepa_proxy.extract" not in o["flow"] and "utils_local.motive.flow" not in o["voe"] and "utils_local.motive.flow" not in o["latents valid"]
    assert "/lists/pool.csv --video_root" in o["flow"] and "_valid.csv" not in o["flow"]                 # valid 를 기다리지 않음
    assert "extract --list " in o["voe"] and "/lists/pool.csv --data_root" in o["voe"] and "_valid.csv" not in o["voe"]
    rc, out = run(f"shells/online/{DC}/run_all.sh", GPU="2", CONFIG="a6000_12h", STAGES="select")
    assert rc == 0 and "--pool_list " in out and out.count("pool_valid.csv") >= 7                      # 선택은 valid 목록


def test_t_mid_and_cache_off():
    rc, out = run(entry("online", "motive"), GPU="2", T_FIX="mid", STAGES="grads")
    assert rc == 0 and "--t mid" in out and "grads/mask=pair/red=mean/t=mid/" in out and "--proj_cache_gb" not in out
    assert run(entry("online", "motive"), GPU="2", T_FIX="x")[0] == 2
    rc, out = run(entry("online", "motive"), GPU="2", CONFIG="a6000_12h", GRAD_PROJ_CACHE_GB="", STAGES="grads")
    assert rc == 0 and "--proj_cache_gb" not in out


def test_smoke_and_sizes():
    rc, out = run(entry("online", "voe_surprise"), GPU="2", SMOKE="1", POOL_N="4", Q_TYPES="roll", Q_PER_TYPE="1", H="128", W="224", T="17",
                  MAX_STEPS="2", EVAL_SET="vpfirst1", FRAC="0.5", FLOW_MODE="pair")
    assert rc == 0, out
    assert f"workdir/online/exp_smoke/{MW}/_data/data=openvid-{TAG}/pool=4/q=1x1-{qh('roll')}/res=128x224x17/fps=16/min=4/" in out   # online 기본 min ≥ 4 초
    assert "workdir/online/exp_main" not in out and "--max_steps 2" in out and "vpfirst1_seed0_128x224x17_fps16_nfe20" in out
    assert "--min_seconds 4 " in out


def test_online_gpu_rules():
    rc, out = run(entry("online", "motive"))
    assert rc == 2 and "GPU=2 또는 3" in out
    assert run(entry("online", "motive"), GPU="0")[0] == 2
    assert run(entry("online", "motive"), GPU="2", NUM_GPUS="2")[0] == 2      # GPU 하나에 2 장
    assert run(entry("online", "motive"), GPU="2,2", NUM_GPUS="2")[0] == 2
    rc, out = run(entry("online", "motive"), GPU="2,3", NUM_GPUS="2")
    assert rc == 0 and "--num_gpus 2" in out
    assert run(f"shells/online/{DC}/make_table.sh")[0] == 0                   # table 만 = GPU 필요 없음


def test_pgb_stage_optional():
    rc, out = run(entry("online", "motive"), GPU="2", STAGES="pgb")
    assert rc == 0, out
    assert "bench_plan prompts" in out and "phygenbench_eval" in out and "/eval/phygenbench/pgb2_seed0_256x448x33_fps16_nfe20" in out
    rc, out = run(f"shells/online/{DC}/make_table.sh", TABLE_PGB="1")
    assert rc == 0 and ",pgb:" in out


def test_missing_csv_tag():
    rc, out = run(entry("online", "motive"), GPU="2", OPENVID_CSV=os.path.join(_TMP, "none.csv"))
    assert rc == 0 and "data=openvid-nocsv/" in out                               # DRY_RUN 만 허용 (실제 실행은 csv 없으면 멈춤)


def test_bad_env():
    assert run(entry("online", "motive"), GPU="2", ARMS="motive nope")[0] == 2
    assert run(entry("online", "motive"), GPU="2", STAGES="table")[0] == 2   # table 은 base 가 있어야
    assert run(entry("online", "motive"), GPU="2", T="32")[0] == 2
    assert run(entry("online", "motive"), GPU="2", EVAL_SET="vp10")[0] == 2
    assert run(entry("online", "motive"), GPU="2", FLOW_MODE="xx")[0] == 2


def test_num_gpus_arg_and_unknown():
    rc, out = run(entry("offline", "motive"), "--num_gpus", "2", STAGES="gen")
    assert rc == 0 and "num_gpus=2" in out and "--num_gpus 2" in out and "--num_gpus 4" not in out
    rc, out = run(entry("offline", "motive"), "--num_gpus=3", STAGES="gen")
    assert rc == 0 and "--num_gpus 3" in out
    rc, out = run(entry("offline", "motive"), "--foo")
    assert rc == 2 and "모르는 인자" in out
    assert run(entry("offline", "motive"), "--num_gpus")[0] == 2
    assert run(entry("offline", "motive"), "--num_gpus", "9")[0] == 2                 # GPUS 4 장보다 많음


def test_eval_uses_vp2_retry_and_follow():
    rc, out = run(entry("online", "motive"), GPU="2", STAGES="eval")
    assert rc == 0 and "utils_local.motive.vp2_retry --max_retry 2 -- --bench videophy2" in out and "--bench videophy --ckpt" in out
    rc, out = run(f"shells/online/{DC}/run_all.sh", GPU="2", STAGES="eval dd", EVAL_FOLLOW="1", SHARE_GPU_LOCK="1")
    assert rc == 0, out
    assert out.count("follow:") == 9 and out.count("utils_local.motive.dynamic_degree") == 9 and out.count("vp2_retry") == 9
    assert run(entry("online", "motive"), GPU="2", EVAL_FOLLOW="2")[0] == 2


def test_valid_check_before_select():
    rc, out = run(f"shells/online/{DC}/run_all.sh", GPU="2", CONFIG="a6000_12h", STAGES="grads select db")
    assert rc == 0, out
    assert out.count("utils_local.motive.run_check valid") == 1 and out.index("run_check valid") < out.index("utils_local.motive.grads --ckpt")
    g = [l for l in out.splitlines() if "utils_local.motive.grads --ckpt" in l]
    assert len(g) == 4 and all("_valid.csv --video_root " in l for l in g)              # latent·mask 출처 대조 (part B r4)
    assert "--allow_query_loss" not in out.split("run_check valid", 1)[1].split("\n", 1)[1]           # select 에는 기본으로 안 넘김
    rc, out = run(f"shells/online/{DC}/run_all.sh", GPU="2", CONFIG="a6000_12h", STAGES="select", ALLOW_QUERY_LOSS="1")
    assert rc == 0 and "--allow_query_loss 1" in out.split("select motive", 1)[1].split("\n", 1)[0]
    rc, out = run(f"shells/online/{DC}/run_all.sh", GPU="2", CONFIG="a6000_12h", STAGES="latents valid")
    assert rc == 0 and out.count("run_check valid") == 1 and out.rindex("latents valid --ckpt") < out.index("run_check valid")


def test_new_arms_reuse_old_paths():
    """2026-11-30 arm 2 개를 더해도 기존 7 arm 의 폴더·eval setting 은 그대로 (결과 재사용)."""
    rc, out = run(f"shells/online/{DC}/run_all.sh", GPU="2", CONFIG="a6000_12h", STAGES="gen")
    assert rc == 0
    dk = f"cfg=a6000_12h/data=openvid-{TAG}/pool=1000/q=10x5-{qh('compress,bounce,roll,explode,float,free_fall,slide,spin,stretch,swing')}/res=352x640x81/fps=16"
    st = "vpfirst50_seed0_352x640x81_fps16_nfe50"; ft = "ft=lora/lr=1e-5/rep=5/gb=1/rank=16/seed=0"
    for a, k in (("motive", "mask=pair/red=mean/t=751/proj=512/tau=90/frac=0.1"), ("voe_surprise", "voe=v2/frac=0.1"), ("random", "frac=0.1"),
                 ("wmreward", "wmr=center4/frac=0.1"), ("vjepa_feat", "feat=s4f/mode=query/tau=90/frac=0.1")):
        assert f"{MW}/{a}/{dk}/{k}/{ft}/results/{st}" in out
    rc, out = run(f"shells/online/{DC}/run_all.sh", GPU="2,3", NUM_GPUS="2", CONFIG="a6000_12h", STAGES="wmr vjq ft gen eval dd")
    assert rc == 0 and "--num_gpus 2" in out


def test_db_eval_shell():
    S = f"shells/online/{DC}/db_eval_videophy.sh"
    rc, out = run(S, GPU="2")
    assert rc == 0, out
    o = out.replace(ROOT + "/", "")
    assert f"motive/_db_eval/cfg=a6000_12h/data=openvid-{TAG}/pool=1000/" in o and "db_eval clips" in o and "db_eval table" in o
    assert "--bench videophy --ckpt" in o and "vp2_retry --max_retry 2 -- --bench videophy2" in o and "/record/clips/ft_352x640x81_fps16" in o
    assert "--arms motive\\,random" in o
    rc, out = run(S, GPU="2,3", NUM_GPUS="2", ARMS="pool motive random voe_surprise", CLIP_MODE="orig")
    assert rc == 0 and "--num_gpus 2" in out and "--clip_mode orig" in out and "eval/orig/videophy2" in out
    assert run(S, GPU="2", ARMS="nope")[0] == 2
    assert run(S)[0] == 2                                                        # vp 단계에 GPU 필요
    assert run(S, DB_STAGES="clips table")[0] == 0                               # CPU 단계만이면 GPU 없이
    assert run(S, "--x", GPU="2")[0] == 2
    rc, out = run(S, "--num_gpus", "2", GPU="2,3")
    assert rc == 0 and out.count("--num_gpus 2") == 2 and "--flow_mode pair" in out and "--vp2_ckpt" in out
    assert "--H " not in out.split("db_eval clips", 1)[1].split("\n", 1)[0]       # 해상도는 data key 에서 (db_eval 이 읽음)


def cmds(out, word):
    return [l for l in out.replace(ROOT + "/", "").splitlines() if l.startswith("+ ") and word in l]


def test_sel_seed_and_pairs():
    R = f"shells/online/{DC}/run_all.sh"
    kw = dict(GPU="2", CONFIG="a6000_12h", ARMS="base random motive")
    rc, out = run(R, STAGES="select ft", SEEDS="1 2", SEL_SEED="0", **kw)
    assert rc == 0, out
    sel, ft = cmds(out, "select random"), cmds(out, "motive.finetune")
    assert len(sel) == 2 and all("--seed 0 " in l for l in sel) and [f"/seed={s}/record/selection" in l for s, l in zip("12", sel)] == [True, True]
    assert [l.split("--seed ")[1].split()[0] for l in ft] == ["1", "2", "1", "2"] and all("/record/selection/selected.csv" in l for l in ft)
    assert len(cmds(out, "run_check sel_seed")) == 2 and all(l.endswith("--seed 0") for l in cmds(out, "run_check sel_seed"))
    rc, d = run(R, STAGES="select", SEEDS="1 2", **kw)
    assert [l.split("--seed ")[1].split()[0] for l in cmds(d, "select random")] == ["1", "2"]     # 기본 = FT seed
    td = lambda **e: cmds(run(R, STAGES="table", SEEDS="0 1", **kw, **e)[1], "motive.table")[0]
    t0, t1, t2 = td(), td(SEL_SEED="0"), td(SEL_SEED="0", PAIRS="random:motive")
    assert len({t.split("--out_dir ")[1] for t in (t0, t1, t2)}) == 3 and "--note" not in t0 and "--pairs" not in t1   # hash 가 다름, 기본은 옛 인자 그대로
    assert "SEL_SEED=0" in t1 and "--pairs random:motive" in t2 and "--seed_ids random=0\\,1 --seed_ids motive=0\\,1" in t2
    assert run(R, STAGES="table", SEL_SEED="x", **kw)[0] == 2 and run(R, STAGES="table", PAIRS="random", **kw)[0] == 2


def test_ftwin_arms():
    R, kw = f"shells/online/{DC}/run_all.sh", dict(GPU="3", CONFIG="a6000_12h", OPENVID_ROOT="datasets/openvid/motive_root")
    A3 = "voe_ftwin wmreward_ftwin vjepa_feat_ftwin"; ST = "ftwin voe_ft wmr_ft select db ft gen eval dd"
    rc, out = run(R, ARMS=A3, STAGES=ST, **kw)
    assert rc == 0, out
    c = lambda w: cmds(out, w)
    assert len(c("motive.ft_window")) == 1 and "--T 81 --fps 16" in c("motive.ft_window")[0] and "pool_valid.csv" in c("motive.ft_window")[0] and "queries_valid.csv" in c("motive.ft_window")[0]
    ex = c("vjepa_proxy.extract"); assert len(ex) == 2 and all("--center_sec 0 " in l and "/ftwin_clips " in l for l in ex)
    assert "/voe_ftwin/vjepa_raw_v2 " in ex[0] and "/voe_query_ftwin/vjepa_raw_v2 " in ex[1]
    assert "--src_root datasets/openvid/motive_root" in c("motive.wmreward_ftwin")[0] and "/wmreward_ftwin/scores.jsonl" in c("motive.wmreward_ftwin")[0]
    sel = c("motive.select"); assert len(sel) == 3 and all("--window ft " in l and "--src_root datasets/openvid/motive_root" in l and "/ftwin_clips " in l and "/win=ft/" in l for l in sel)
    assert len(c("motive.finetune")) == len(c("jepa_reward.gen")) == len(c("motive.dynamic_degree")) == 3 and "--flow_dir" in c("db_compare")[0]
    assert not c("motive.flow ") and not c("motive.grads") and not c("wmreward_pool")             # 옛 단계는 안 돎
    rc, o1 = run(R, ARMS="voe_ftwin", STAGES=ST, **kw)
    assert rc == 0 and len(cmds(o1, "vjepa_proxy.extract")) == 1 and not cmds(o1, "wmreward_ftwin")
    nine = "base full_ft random motion_magnitude vjepa_feat wmreward motive_wo_motion_mask motive voe_surprise"
    t9, t12 = (cmds(run(R, ARMS=x, STAGES="table", **kw)[1], "motive.table")[0] for x in (nine, nine + " " + A3))
    assert "--expect_n" not in t9 and "--expect_n 50 " in t12
    assert "ftwin" not in t9 and t9.split("--arm base=")[1].split(" --base")[0] == t12.split("--arm base=")[1].split(" --arm voe_ftwin=")[0]
    assert "vjepa_feat:vjepa_feat_ftwin\\,voe_ftwin:motive\\,voe_ftwin:random\\,wmreward_ftwin:random" in t12
    d = cmds(run(R, ARMS="voe_surprise wmreward vjepa_feat " + A3, STAGES="db", **kw)[1], "db_compare")[0]
    assert d.count("--sel ") == 6 and "--flow_dir" in d
    for f in ("ours/voe_ftwin", "baselines/wmreward_ftwin", "baselines/vjepa_feat_ftwin"):
        rc, o = run(f"shells/online/{DC}/{f}.sh", **kw); assert rc == 0 and cmds(o, "motive.ft_window") and cmds(o, "motive.finetune"), o
        for bad in ("base", f.split("/")[1] + " random"):
            rc, o = run(f"shells/online/{DC}/{f}.sh", ARMS=bad, **kw); assert rc == 2 and "만" in o
        assert run(f"shells/online/{DC}/{f}.sh", GPU="3")[0] == 2                                  # online 기본 (T=33) 은 거부


def test_official_config_and_sel_from():
    R, kw = f"shells/online/{DC}/run_all.sh", dict(GPU="3", CONFIG="official", OPENVID_ROOT="datasets/openvid/motive_root")
    K = f"cfg=official_704x1280x121_24fps/data=openvid-{TAG}/pool=1000/q=10x5-{qh('compress,bounce,roll,explode,float,free_fall,slide,spin,stretch,swing')}/res=704x1280x121/fps=24/"
    A = "base random motive wmreward_ftwin voe_ftwin"
    rc, out = run(R, ARMS=A, SEL_FROM="352x640", STAGES="select latents ft gen eval dd table", **kw)
    assert rc == 0, out
    c = lambda w, o=out: cmds(o, w)
    cp = c("sel_import copy"); assert len(cp) == 4 and all("--src workdir/online/exp_main" in l and "/cfg=a6000_12h/" in l.split("--src ")[1].split()[0] and "/res=352x640x81/fps=16/" in l for l in cp)
    assert all(K + "sel=352x640/" in l.split("--out_dir ")[1] for l in cp)
    lat = c("motive.latents"); assert len(lat) == 1 and "--T 121 --fps 24 --H 704 --W 1280" in lat[0] and "/sel_from=352x640/union_" in lat[0] and len(c("sel_import union")) == 1
    assert not any(c(w) for w in ("motive.lists", "latents valid", "motive.flow", "motive.grads", "motive.select", "ft_window", "run_check lists", "run_check valid"))
    g = c("jepa_reward.gen"); assert len(g) == 5 and all("--H 704 --W 1280 --T 121 --nfe 50 --fps 24" in l and "--cpu_offload 0 --batch_size 1" in l and "--guidance" not in l for l in g)
    assert "base/record/vpfirst50_seed0_704x1280x121_fps24_nfe50" in g[0] and len(c("motive.finetune")) == 4 and all("--repeat 5 --global_batch 1" in l and K + "sel=352x640/" in l for l in c("motive.finetune"))
    t = c("motive.table")[0]; assert "--note" in t and "motive" in t.split("--note")[1] and "352x640" in t
    o2 = run(R, ARMS="base", STAGES="gen", CPU_OFFLOAD="1", GEN_BATCH="2", **kw)[1]; assert "--cpu_offload 1 --batch_size 2" in o2 and "_fps24_nfe50_gb2/" in o2
    assert "_gb" not in "".join(g)
    o3 = run(R, ARMS="motive", STAGES="lists grads", **kw)[1]; assert "--min_seconds 5.0625" in o3 and "--proj_cache_gb 8" in o3 and "sel=" not in o3 and "/min=" not in o3
    assert "/min=6/" in run(R, ARMS="motive", STAGES="lists", MIN_SECONDS="6", **kw)[1]
    assert "--proj_cache_gb 4" in run(R, ARMS="motive", STAGES="grads", GRAD_PROJ_CACHE_GB="4", **kw)[1]
    S = dict(SEL_FROM="352x640", **kw)
    assert all("--ref_meta" in l and "/ftwin_clips/_meta" in l and "--video_root datasets/openvid/motive_root" in l for l in cp)
    q = cmds(run(R, ARMS="random motive", STAGES="select", SEEDS="1 2", SEL_SEED="3", **S)[1], "sel_import copy")
    assert ["/seed=%d/record/selection" % k in l.split("--src ")[1].split()[0] for k, l in zip((3, 3, 0, 0), q)] == [True] * 4      # SEL_SEED 는 random 만
    assert run(R, ARMS="random", STAGES="select", MIN_SECONDS="6", **S)[0] == 2 and run(R, ARMS="random", STAGES="select", MIN_SECONDS="5.0625", **S)[0] == 0
    for bad in (dict(ARMS="full_ft", STAGES="select", **S), dict(ARMS="motive", STAGES="grads", **S), dict(ARMS="motive", STAGES="db", **S), dict(ARMS="voe_ftwin", STAGES="gen", **kw),
                dict(ARMS="base", STAGES="gen", H="480", **kw), dict(ARMS="base", STAGES="gen", CPU_OFFLOAD="2", **kw), dict(ARMS="base", STAGES="lists", MIN_SECONDS="5", **kw),
                dict(ARMS="random", STAGES="select", GPU="3", CONFIG="a6000_12h", SEL_FROM="352x640"), dict(ARMS="random", STAGES="select", SEL_FROM="480x832", **kw)):
        assert run(R, **bad)[0] == 2, bad
    rc, d = run(R, ARMS="random", SEL_FROM="352x640", **kw)                             # 기본 STAGES (run_all 의 것이 아니라 arm 하나)
    e = run(entry("online", "random"), SEL_FROM="352x640", **kw)[1]
    assert cmds(e, "sel_import copy") and cmds(e, "sel_import union") and not cmds(e, "motive.lists")


def test_vbench_setting_and_ftwin_arms():
    R = f"shells/online/{DC}/vbench_all_arms.sh"
    rc, out = run(R, ARMS="base voe_ftwin", SETTING="vpfirst50_seed0_704x1280x121_fps24_nfe50", CONFIG="official", STAGES="table", GPU="2", NUM_GPUS="1")
    assert "cfg=official_704x1280x121_24fps" in out and "setting=vpfirst50_seed0_704x1280x121_fps24_nfe50" in out and "모르는 arm" not in out
    assert run(R, ARMS="base nope", STAGES="table", GPU="2", NUM_GPUS="1")[0] == 2
    assert "voe_ftwin" not in run(R, STAGES="table", GPU="2", NUM_GPUS="1")[1].split("stages=")[0]          # 기본 arm 은 9 개 그대로


def test_vbench_full_data_key_and_nothing_to_eval():
    R = f"shells/online/{DC}/vbench_all_arms.sh"
    K = "cfg=x/data=d/pool=1/q=1x1-a/res=8x8x5/fps=16"
    src = open(os.path.join(ROOT, R)).read(); rx = src.split("dk=\"$(sed -nE '")[1].split("'")[0]
    dk = lambda rel: subprocess.run(["sed", "-nE", rx], input=rel + "\n", capture_output=True, text=True).stdout.strip()
    assert dk(K + "/frac=0.1/ft=lora/seed=0") == K and dk(K + "/min=6/frac=0.1/ft=lora/seed=0") == K + "/min=6"
    assert dk(K + "/sel=352x640/frac=0.1/ft=lora/seed=0") == K + "/sel=352x640"
    e = dict(os.environ, SETTING="no_such_setting", ARMS="base", STAGES="eval", GPU="2", NUM_GPUS="1", SHARE_GPU_LOCK="1", VBENCH_PY="/bin/true", CUDA_VISIBLE_DEVICES="")
    e.pop("DRY_RUN", None); p = subprocess.run(["bash", os.path.join(ROOT, R)], cwd=ROOT, env=e, capture_output=True, text=True, timeout=120)
    assert p.returncode == 2 and "평가할 arm 이 없음" in p.stderr
    p = subprocess.run(["bash", os.path.join(ROOT, R)], cwd=ROOT, env=dict(e, VBENCH_PY="/bin/false"), capture_output=True, text=True, timeout=120)
    assert p.returncode == 2 and "가중치가 모자람" in p.stderr
