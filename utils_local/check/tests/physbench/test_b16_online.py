"""B16 online 보조 (physbench/b16_online.py) + cogvideox_vjs_loss_beats_videorepa.sh DRY_RUN (CPU)."""
import csv
import json
import os
import subprocess

from utils_local.physbench import b16_online as B
from utils_local.physbench import vrepa_gen as G

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def _log(path, rows):
    cols = ["step", "clips", "sigma", "terms", "total", "base", "aux", "lambda", "gnorm_base", "gnorm_aux", "aux_extra", "sec", "peak_vram_mib"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            w.writerow(r)


def test_summarize_first_last_10pct(tmp_path):
    p = tmp_path / "train_log.csv"
    rows = [[i, "c", "0.5", "base vjs", "0", f"{i}", f"{-i}", "0.1", "1", "1", "", "2.0", f"{1000 + i}"] for i in range(1, 21)]
    _log(p, rows)
    s = B.summarize(str(p))
    assert s["steps"] == 20 and s["aux"] == "vjs"
    assert s["base_first10"] == 1.5 and s["base_last10"] == 19.5          # 10 % = 2 step
    assert s["aux_first10"] == -1.5 and s["aux_last10"] == -19.5
    assert s["sec_total"] == 40.0 and s["peak_vram_mib"] == 1020


def test_summarize_missing_and_base_only(tmp_path):
    assert B.summarize(str(tmp_path / "nope.csv"))["steps"] == 0
    p = tmp_path / "l.csv"
    _log(p, [[1, "c", "0.5", "base", "0", "0.2", "", "0", "1", "0", "", "1.0", "10"]])
    s = B.summarize(str(p))
    assert s["aux"] == "" and s["aux_first10"] is None and s["base_first10"] == s["base_last10"] == 0.2


def test_train_summary_writes(tmp_path):
    p = tmp_path / "l.csv"
    _log(p, [[1, "c", "0.5", "base", "0", "0.2", "", "0", "1", "0", "", "1.0", "10"]])
    out = tmp_path / "o" / "s"
    assert B.main(["train_summary", "--arm", f"base={p}", "--out", str(out)]) == 0
    r = list(csv.DictReader(open(str(out) + ".csv")))
    assert r[0]["arm"] == "base" and r[0]["steps"] == "1"
    assert not os.path.exists(str(out) + ".csv.tmp")


def test_compare_ignores_lora_only():
    a = {"height": 384, "lora_sha256": "x", "lora_scale": 0.5, "seed": 42}
    b = {"height": 384, "lora_sha256": None, "lora_scale": None, "seed": 42}
    assert B.compare(a, b) == {}
    assert B.compare(a, dict(b, seed=1)) == {"seed": (42, 1)}


def test_reuse_check_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ckpt_fp", lambda p: "fp")
    monkeypatch.setattr(G, "ffmpeg_version", lambda f: "ffv")
    monkeypatch.setattr(G, "lib_versions", lambda: {"torch": "t"})
    gen = ["--prompts", "p.txt", "--model_path", str(tmp_path), "--height", "384", "--width", "576", "--num_frames", "25", "--ffmpeg", "/bin/true"]
    import argparse
    conf = G.gen_conf(argparse.Namespace(**vars(B._gen_parser().parse_args(gen))))
    ref = tmp_path / "gen_conf.json"; ref.write_text(json.dumps(conf))
    assert B.main(["reuse_check", "--ref", str(ref), "--"] + gen) == 0
    assert B.main(["reuse_check", "--ref", str(ref), "--"] + gen[:-6] + ["--num_frames", "49", "--ffmpeg", "/bin/true"]) == 2
    lo = tmp_path / "lora"; lo.mkdir(); (lo / G.LORA_NAME).write_bytes(b"w")
    assert B.main(["reuse_check", "--ref", str(ref), "--lora_path", str(lo), "--"] + gen) == 2      # ref 는 LoRA 없음


def test_run_b16_dry_run_writes_nothing(tmp_path):
    env = dict(os.environ, DRY_RUN="1", B16_GPU_WAIT="0", HOME=os.environ.get("HOME", str(tmp_path)))
    sh = os.path.join(ROOT, "shells/online/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh")
    out = os.path.join(ROOT, "workdir/CogVideoX-5b/_tables/physical_aware/videophy/vp10_seed42_160x224x9")   # workdir 규칙 2026-11-18
    assert not os.path.exists(out)
    r = subprocess.run(["bash", sh], env=dict(env, B16_H="160", B16_W="224", B16_T="9"), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    for k in ("--loss base ", "--loss repa ", "--loss aprx_vjs_loss ", "--loss vjs_rw ", "--warmup_steps 4", "--steps 40", "--limit 8",
              "ckpt/lora_ckpt/baselines/videorepa/CogVideoX-5b/B16/", "ckpt/lora_ckpt/ours/CogVideoX-5b/vjs_rw/B16/", "reuse_check"):
        assert k in r.stdout, k
    assert not os.path.exists(out)                                     # DRY_RUN 은 폴더도 만들지 않음


def _eval_fixture(tmp_path, monkeypatch):
    from utils_local.physbench import videophy_eval as V
    vids = tmp_path / "v"; vids.mkdir(); ev = tmp_path / "e"; ev.mkdir(); rec = tmp_path / "r"; rec.mkdir(); ck = tmp_path / "ck"; ck.mkdir()
    (ck / "w.bin").write_bytes(b"x")
    caps = {"a_s42.mp4": "a", "b_s42.mp4": "b"}
    for v in caps:
        (vids / v).write_bytes(v.encode())
    with open(tmp_path / "caps.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption"]); [w.writerow([v, c]) for v, c in caps.items()]
    for b in ("videophy", "videophy2"):
        with open(ev / f"{b}_per_video.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"]); [w.writerow([v, c, 0.5, 0.6]) for v, c in caps.items()]
        json.dump({"bench": b, "ckpt": {"path": str(ck), "files": V.ckpt_id(str(ck)), "fp_version": V.FP_VERSION},
                   "videos": {str(vids / v): V.video_fp(str(vids / v), c) for v, c in caps.items()}}, open(rec / f"{b}_fingerprint.json", "w"))
    return vids, ev, rec, ck


def test_eval_check(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "expected_videos", lambda p, s: {"a_s42.mp4": "a", "b_s42.mp4": "b"})
    vids, ev, rec, ck = _eval_fixture(tmp_path, monkeypatch)
    args = lambda: ["eval_check", "--prompts", "x", "--seed", "42", "--eval_dir", str(ev), "--record_dir", str(rec), "--videos", str(vids), "--captions", str(tmp_path / "caps.csv"),
                    "--vp1", str(ck), "--vp2", str(ck)]
    assert B.main(args()) == 0
    (vids / "a_s42.mp4").write_bytes(b"changed")                       # video 가 바뀜 → 지문 다름
    assert B.main(args()) == 2
    vids, ev, rec, ck = _eval_fixture(tmp_path / "x", monkeypatch) if (tmp_path / "x").mkdir() is None else None
    rows = open(ev / "videophy2_per_video.csv").read().splitlines()
    (ev / "videophy2_per_video.csv").write_text("\n".join(rows[:-1]) + "\n")   # 덜 끝난 평가 (1 video 빠짐)
    a2 = ["eval_check", "--prompts", "x", "--seed", "42", "--eval_dir", str(ev), "--record_dir", str(rec), "--videos", str(vids), "--captions", str(tmp_path / "x" / "caps.csv"), "--vp1", str(ck)]
    assert B.main(a2) == 0                                              # VideoPhy-2 를 안 보면 통과
    assert B.main(a2 + ["--vp2", str(ck)]) == 2


def test_reuse_check_lora_scale(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ckpt_fp", lambda p: "fp")
    monkeypatch.setattr(G, "ffmpeg_version", lambda f: "ffv")
    monkeypatch.setattr(G, "lib_versions", lambda: {"torch": "t"})
    lo = tmp_path / "lora"; lo.mkdir(); (lo / G.LORA_NAME).write_bytes(b"w")
    gen = ["--prompts", "p.txt", "--model_path", str(tmp_path), "--lora_path", str(lo), "--ffmpeg", "/bin/true"]
    import argparse
    conf = G.gen_conf(argparse.Namespace(**vars(B._gen_parser().parse_args(gen))))
    ref = tmp_path / "gen_conf.json"; ref.write_text(json.dumps(conf))
    assert B.main(["reuse_check", "--ref", str(ref), "--lora_path", str(lo), "--"] + gen) == 0
    assert B.main(["reuse_check", "--ref", str(ref), "--lora_path", str(lo), "--"] + gen + ["--lora_alpha", "128"]) == 2


def test_run_b16_dry_run_no_tmpdir(tmp_path):
    tdir = tmp_path / "nonexist_tmp"
    env = dict(os.environ, DRY_RUN="1", B16_GPU_WAIT="0", TMPDIR=str(tdir), HOME=str(tmp_path / "home"))
    sh = os.path.join(ROOT, "shells/online/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh")
    r = subprocess.run(["bash", sh], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert not tdir.exists() and not (tmp_path / "home").exists()
    assert "seed=0" not in r.stdout.split("vrepa_table", 1)[1]        # 표 인자 (--arm 이름=폴더) 에 '=' 가 더 없음


def test_eval_check_expected_and_range(tmp_path, monkeypatch):
    vids, ev, rec, ck = _eval_fixture(tmp_path, monkeypatch)
    a = ["eval_check", "--prompts", "x", "--seed", "42", "--eval_dir", str(ev), "--record_dir", str(rec), "--videos", str(vids),
         "--captions", str(tmp_path / "caps.csv"), "--vp1", str(ck)]
    monkeypatch.setattr(B, "expected_videos", lambda p, s: {"a_s42.mp4": "a", "b_s42.mp4": "b", "c_s42.mp4": "c"})
    assert B.main(a) == 2                                               # caption 목록이 prompt 목록보다 적음
    monkeypatch.setattr(B, "expected_videos", lambda p, s: {"a_s42.mp4": "a", "b_s42.mp4": "b"})
    rows = open(ev / "videophy_per_video.csv").read().replace(",0.5,0.6", ",1.5,0.6", 1)
    (ev / "videophy_per_video.csv").write_text(rows)
    assert B.main(a) == 2                                               # VideoPhy 점수 범위 [0,1] 밖


def test_expected_videos_real_prompts():
    p = os.path.join(ROOT, "examples/assets/physical_aware/prompts_vp10.txt")   # 옛 workdir/online/physical_aware/B2c_vp10/record/prompts_vp10.txt 사본
    if not os.path.exists(p):
        import pytest; pytest.skip("prompts_vp10 없음")
    e = B.expected_videos(p, 42)
    assert len(e) == 10 and all(k.endswith("_s42.mp4") for k in e)
