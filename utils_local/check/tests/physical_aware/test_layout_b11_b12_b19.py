"""B11·B12·B19 의 2026-11-19 workdir 규칙 회귀 (CPU, GPU·가중치 없음).

① DRY_RUN: 최종 영상은 results/ 에만 (gen --videos_dir), record/…/videos 없음, 옛 뿌리 workdir/online/physical_aware 없음,
   분석 실험은 workdir/_analysis/physical_aware/<ID>, B12 짝 cache 는 datasets/ 가 아니라 wd_data (옛 manifest 가 없을 때),
   B12·B19 의 arm 마다 gen 폴더가 서로 다른 record/<prompt_name> 아래 (gen 이 같은 이름 영상을 공유 영상으로 보지 않게).
② b12_table --arm_dir·--setting (arm 마다 method 폴더 꼴) 이 옛 cond 꼴과 같은 판정.
③ b19_table table --arm_root (arm 마다 method 폴더 꼴) 를 읽음.
"""
import csv
import json
import os
import re
import subprocess

import pytest

from utils_local.common import wd_layout as W

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
AN = f"{ROOT}/workdir/_analysis/physical_aware"


def sh(script, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("B11_", "B12_", "B19_", "WD_", "FRONT_")) and k not in ("SMOKE", "ROOT", "ORI_DIR")}
    e.update(PATH="/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", ""), DRY_RUN="1", CUDA_VISIBLE_DEVICES="", **env)
    r = subprocess.run(["bash", os.path.join(ROOT, script)], cwd=ROOT, capture_output=True, text=True, env=e, stdin=subprocess.DEVNULL, timeout=300)
    return r.returncode, r.stdout + r.stderr


def common_checks(out):
    assert not re.search(r"record/\S*/videos\b", out), re.search(r"record/\S*/videos\b", out).group(0)
    assert "workdir/online/physical_aware" not in out and "sync_mp4" not in out
    gens = re.findall(r"jepa_reward\.gen .*", out)
    assert gens and all(" --videos_dir " in g for g in gens), gens[:2]
    for g in gens:
        o, v = re.search(r" --out (\S+)", g).group(1), re.search(r" --videos_dir (\S+)", g).group(1)
        assert "/record/" in o and "/results/" in v and "/record/" not in v, (o, v)
    return gens


@pytest.mark.parametrize("mode", ["online", "offline"])
def test_b11_dry(mode):
    rc, out = sh(f"shells/{mode}/exp_main/phy_aware/vjs/ours/vjs_pair_verdict_is_valid.sh")
    assert rc == 0, out[-3000:]
    (g,) = common_checks(out)
    assert f"--out {AN}/B11/record/orig/gen --videos_dir {AN}/B11/results/orig " in g
    # 영상을 읽는 단계: VideoPhy 는 caption 목록 + results, VJS·u_mag·위반은 list.csv (폴더를 훑지 않음)
    assert re.search(rf"videophy_eval .*--videos {AN}/B11/results/orig --captions {AN}/B11/record/orig/captions\.csv", out)
    assert re.search(rf"jepa_score\.measure .*--data_root {AN}/B11/record/orig/gen --list {AN}/B11/record/orig/gen/list\.csv", out)
    assert re.search(rf"b11_violate --list {AN}/B11/record/orig/gen/list\.csv --src_root {AN}/B11/record/orig/gen ", out)


@pytest.mark.parametrize("mode", ["online", "offline"])
def test_b12_dry(mode):
    rc, out = sh(f"shells/{mode}/exp_main/phy_aware/vjs/ours/vjs_dpo_lora_improves_phys.sh")
    assert rc == 0, out[-3000:]
    gens = common_checks(out)
    assert f"{AN}/B11/record/orig/gen," in out                                   # B11 pool = 새 자리 (_analysis)
    cache = re.search(r"b12_pairs cache .*--out (\S+)", out).group(1)
    if not os.path.isdir(f"{ROOT}/datasets/physical_aware/aux_latents/b12_pairs"):
        assert cache.startswith(f"{ROOT}/workdir/{mode}/exp_main/Wan2.2-TI2V-5B-Diffusers/_data/physical_aware/pairs/B12_c"), cache
    assert re.search(rf"b12_train .*--data {re.escape(cache)} ", out)
    data = re.search(r"lora_train\.train .*?--data (\S+)", out).group(1)
    assert data.startswith(f"{ROOT}/workdir/{mode}/exp_main/"), data          # 옛 datasets 캐시는 쓰지 않음
    arm_gens = [g for g in gens if "/arms/" in g]
    assert len(arm_gens) == 4
    peers = {os.path.dirname(os.path.dirname(re.search(r" --out (\S+)", g).group(1))) for g in arm_gens}
    assert len(peers) == 4, peers                                              # arm 마다 다른 record/<prompt_name>
    t = re.search(r"b12_table (.*)", out).group(1)
    assert t.count("--arm_dir ") == 4 and " --setting vp" in t
    assert re.search(r"videophy_eval .*--videos \S+/arms/vjs_dpo/results/videophy --captions \S+/arms/vjs_dpo/record/videophy/\S+/captions\.csv", out)


def test_b19_dry():
    rc, out = sh("shells/online/exp_main/phy_aware/vjs/baselines/lora_ranks_hold_on_ref_benches.sh")
    assert rc == 0, out[-3000:]
    gens = common_checks(out)
    assert all(f"{AN}/B19/arms/" in g for g in gens)
    peers = [os.path.dirname(os.path.dirname(re.search(r" --out (\S+)", g).group(1))) for g in gens]
    assert len(set(peers)) == len(peers), peers                                # arm·bench 마다 다른 record/<prompt_name>
    ev = re.findall(r"physical_aware_eval --videos (\S+) --captions (\S+) .*--target_dir (\S+) --setting (\S+)", out)
    assert ev and all(v == W.results_dir(t, s) and c.startswith(f"{AN}/B19/record/captions_") for v, c, t, s in ev), ev[:2]
    assert re.search(rf"b19_table table .*--arm_root {AN}/B19/arms --vp2_setting vp2_10_seed42_\S+ --pgb_setting pgb10_seed42_", out)


def _marm(mdir, setting, vals, met="pg/metrics.jsonl"):
    """arm 하나를 method 폴더 꼴로 (wd_layout): record/<pn>/<N>/{gen/list.csv, vjs/}, eval/physical_aware/{videophy,videophy2,pgml_metrics}/<N>/."""
    rec = W.record_dir(mdir, setting)
    os.makedirs(os.path.join(rec, "gen"), exist_ok=True); os.makedirs(os.path.join(rec, "vjs"), exist_ok=True)
    open(os.path.join(mdir, "record", W.prompt_name(setting), "generation.txt"), "w").write(setting.split("_seed", 1)[1] + "\n")
    n = len(vals)
    open(os.path.join(rec, "gen", "list.csv"), "w").write("video,prompt_id,seed,prompt\n" + "".join(f"../../../../results/videophy/v{i:012d}_s0.mp4,p{i},0,x\n" for i in range(n)))
    open(os.path.join(rec, "vjs", "scores.jsonl"), "w").write("".join(json.dumps({"id": f"../../../../results/videophy/v{i:012d}_s0.mp4", "score": v["vjs"]}) + "\n" for i, v in enumerate(vals)))
    m = os.path.join(W.eval_dir(mdir, "pgml_metrics", setting), met); os.makedirs(os.path.dirname(m), exist_ok=True)
    open(m, "w").write("".join(json.dumps({"id": f"v{i:012d}_s0.mp4", "u_mag": v["u"], "valid_frac": 1.0}) + "\n" for i, v in enumerate(vals)))
    for b, k in (("videophy", "pc"), ("videophy2", "pc2")):
        d = W.eval_dir(mdir, b, setting); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, f"{b}_per_video.csv"), "w").write("video,caption,sa,pc\n" + "".join(f"v{i:012d}_s0.mp4,x,{v['sa']},{v[k]}\n" for i, v in enumerate(vals)))


def test_b12_table_arm_dir_layout(tmp_path):
    from utils_local.physical_aware import b12_table as T
    d = tmp_path / "B12"; s = "vpfirst8_seed1000_256x448x17"; n = 8
    same = [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.4, "pc2": 3} for _ in range(n)]
    for a in ("baseline", "base", "videorepa"):
        _marm(str(d / "arms" / a), s, same)
    _marm(str(d / "arms" / "vjs_dpo"), s, [{"vjs": 1.0 + i, "u": 1.0 + 0.1 * i, "sa": 0.6, "pc": 0.6 + 0.01 * i, "pc2": 4} for i in range(n)])
    arms = ["baseline", "base", "videorepa", "vjs_dpo"]
    av = [x for a in arms for x in ("--arm_dir", f"{a}={d / 'arms' / a}")]
    assert T.main(["--cond_dir", str(d), *av, "--setting", s, "--arms", ",".join(arms), "--metrics_name", "pg/metrics.jsonl"]) == 0
    r = json.load(open(d / "eval" / "B12_table.json"))
    assert r["verdict"]["verdict"] == "예" and r["verdict"]["arm"] == "vjs_dpo" and r["setting"] == s
    with pytest.raises(SystemExit):                                            # --arm_dir 만 있고 --setting 없음
        T.main(["--cond_dir", str(d), *av, "--arms", ",".join(arms)])
    open(d / "arms" / "base" / "record" / "videophy" / "generation.txt", "w").write("1000_480x832x97\n")
    with pytest.raises(SystemExit):                                            # 다른 생성 조건의 결과는 섞지 않음
        T.main(["--cond_dir", str(d), *av, "--setting", s, "--arms", ",".join(arms), "--metrics_name", "pg/metrics.jsonl"])


def test_b19_table_arm_root_layout(tmp_path):
    from utils_local.physbench import b19_table as B
    root = tmp_path / "arms"; sv, sp = "vp2_10_seed42_256x448x17", "pgb10_seed42_256x448x17"
    for code, both, avg in (("baseline", 0.3, 0.5), ("o1", 0.5, 0.6)):
        d = W.eval_dir(str(root / code), "videophy2", sv); os.makedirs(d)
        json.dump({"n": 10, "SA": {"ge4": 0.6}, "PC": {"ge4": 0.7}, "SA_PC_both_ge4": both}, open(os.path.join(d, "videophy2.json"), "w"))
        json.dump({"Overall": {"score": both}}, open(os.path.join(d, "videophy2_tracks.json"), "w"))
        g = W.eval_dir(str(root / code), "phygenbench", sp); os.makedirs(g)
        json.dump({"n": 10, "Avg": avg, **{k: {"score": avg} for k in B.DOMAINS}}, open(os.path.join(g, "phygenbench.json"), "w"))
    assert sorted(os.listdir(root / "o1" / "eval" / "physical_aware" / "videophy2")) == ["10"]
    ev = tmp_path / "eval"; ev.mkdir()
    arms = [{"code": "baseline", "display": "baseline", "group": "baseline"}, {"code": "o1", "display": "ours (a)", "group": "ours"}]
    lay = {"arm_root": str(root), "videophy2": sv, "phygenbench": sp}
    rows, missing = B.make_table(arms, str(ev), layout=lay)
    assert not missing and {x["code"]: x["both"] for x in rows} == {"baseline": 0.3, "o1": 0.5}
    assert (ev / "o1" / "phygenbench.json").is_file() and (ev / "o1" / "videophy2_tracks.json").is_file()
    rows, missing = B.make_table(arms, str(ev))                                 # 옛 꼴로 읽으면 없음 (섞어 읽지 않음)
    assert missing == {"baseline": ["videophy2", "phygenbench"], "o1": ["videophy2", "phygenbench"]}
