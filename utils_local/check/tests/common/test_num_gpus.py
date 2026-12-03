"""--num_gpus N (utils_local/common/multi_gpu.py) — CPU 만. 실제 worker process (가짜 모듈) 와, 도구 (gen·b5·videophy_eval·measure 합침) 는
run_on_gpus 를 같은 process 안에서 worker 를 차례로 부르는 가짜로 바꿔 N = 1 과 N > 1 의 출력이 같은지·다른 N 으로 이어 하는지 본다."""
import csv
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH

ROOT = SH.__file__.rsplit("/utils_local/", 1)[0]
import importlib.util as _iu
_spec = _iu.spec_from_file_location("_test_shard_helpers", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_shard.py"))
TS = _iu.module_from_spec(_spec); _spec.loader.exec_module(TS)
b5 = TS.b5                                       # fixture (가짜 physics) 를 같이 씀


def test_child_argv_and_strip():
    a = ["--out", "x", "--num_gpus", "4", "--batch_size", "2", "--shard_id=3", "--num_shards", "9"]
    assert MG.child_argv(a, 1, 4) == ["--out", "x", "--batch_size", "2", "--num_gpus", "1", "--shard_id", "1", "--num_shards", "4"]
    assert MG.strip_args(a) == ["--out", "x", "--batch_size", "2"]


def test_check_num_gpus(monkeypatch):
    monkeypatch.setenv("MG_SKIP_CUDA_CHECK", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6")
    assert MG.check_num_gpus(2) == ["4", "5"]
    for bad in (4, 0):
        with pytest.raises(SystemExit) as e:
            MG.check_num_gpus(bad)
        assert e.value.code == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(SystemExit):
        MG.check_num_gpus(1)
    for bad in ("0,0", "0,,1"):                                    # 중복·빈 값
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", bad)
        with pytest.raises(SystemExit):
            MG.check_num_gpus(1)
    import argparse
    with pytest.raises(SystemExit) as e:
        MG.add_args(argparse.ArgumentParser()).parse_args(["--num_gpus", "0"])
    assert e.value.code == 2


# ------------------------------------------------------------------ 실제 worker process (가짜 모듈)
FAKE = r'''
import json, os, sys, time, argparse
from utils_local.common import shard as SH, multi_gpu as MG
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--n", type=int); ap.add_argument("--delay", type=float, default=0)
SH.add_shard_args(ap); MG.add_args(ap); a = ap.parse_args()
ids = [f"v{k:02d}" for k in range(a.n)]
if a.num_gpus > 1:
    done = lambda: len({r["id"] for p in [a.out] + SH.part_paths(a.out) for r in SH.read_jsonl(p)})
    rc = MG.run_on_gpus("fake_mg_worker", sys.argv[1:], a.num_gpus, os.path.dirname(a.out) + "/log", done_fn=done, total=a.n)
    sys.exit(rc or (3 if SH.merge_jsonl(a.out, a.num_gpus, ids, need=("v",), remove_parts=True) else 0))
part = SH.part_path(a.out, a.shard_id, a.num_shards)
have = {r["id"] for p in [a.out] + SH.part_paths(a.out) for r in SH.read_jsonl(p)}
with open(part, "a") as f:
    for x in SH.shard_items(ids, a.shard_id, a.num_shards):
        if x in have:
            continue
        time.sleep(a.delay)
        f.write(json.dumps({"id": x, "v": int(x[1:]) ** 2 + 0.25, "gpu": 0}) + "\n"); f.flush()
'''


def _fake_env(tmp_path):
    (tmp_path / "fake_mg_worker.py").write_text(FAKE)
    return {**os.environ, "PYTHONPATH": f"{tmp_path}:{ROOT}", "CUDA_VISIBLE_DEVICES": "0,1,2,3", "MG_SKIP_CUDA_CHECK": "1"}


def test_run_on_gpus_real_workers_equal_n1_and_resume_other_n(tmp_path):
    env = _fake_env(tmp_path)
    run = lambda out, n, delay=0: subprocess.run([sys.executable, "-m", "fake_mg_worker", "--out", str(out), "--n", "13", "--num_gpus", str(n), "--delay", str(delay)],
                                                 env=env, capture_output=True, text=True, timeout=120)
    (tmp_path / "a").mkdir(); r1 = run(tmp_path / "a" / "o.jsonl", 1)
    assert r1.returncode == 0, r1.stderr
    (tmp_path / "b").mkdir()
    r3 = run(tmp_path / "b" / "o.jsonl", 3)
    assert r3.returncode == 0, r3.stdout + r3.stderr
    ref = open(tmp_path / "a" / "o.jsonl").read()
    assert open(tmp_path / "b" / "o.jsonl").read() == ref and sorted(os.listdir(tmp_path / "b")) == ["log", "o.jsonl"]   # 조각 없음
    # 끊고 다른 N 으로 이어 함
    (tmp_path / "c").mkdir(); out = tmp_path / "c" / "o.jsonl"
    p = subprocess.Popen([sys.executable, "-m", "fake_mg_worker", "--out", str(out), "--n", "13", "--num_gpus", "4", "--delay", "1.0"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(2.5); p.send_signal(signal.SIGTERM); so, se = p.communicate(timeout=60)
    assert p.returncode == 130, so + se
    assert subprocess.run(["pgrep", "-f", f"fake_mg_worker --out {out}"], capture_output=True, text=True).stdout.split() == []   # worker 남지 않음
    n_part = sum(len(SH.read_jsonl(q)) for q in SH.part_paths(str(out)))
    assert 0 < n_part < 13
    r2 = run(out, 2)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert open(out).read() == ref


def test_run_on_gpus_too_many_gpus_exit2(tmp_path):
    env = {**_fake_env(tmp_path), "CUDA_VISIBLE_DEVICES": "0,1"}   # MG_SKIP_CUDA_CHECK=1: 장치 수 = CUDA_VISIBLE_DEVICES 그대로
    r = subprocess.run([sys.executable, "-m", "fake_mg_worker", "--out", str(tmp_path / "o.jsonl"), "--n", "3", "--num_gpus", "4"], env=env, capture_output=True, text=True)
    assert r.returncode == 2 and not (tmp_path / "o.jsonl").exists()


# ------------------------------------------------------------------ 도구: run_on_gpus → 같은 process 에서 worker 를 차례로
@pytest.fixture
def inproc(monkeypatch):
    import importlib
    # CUDA_VISIBLE_DEVICES 는 건드리지 않음 (이 process 의 torch 가 GPU 를 보게 되면 안 됨) → 장치 목록만 가짜로
    monkeypatch.setenv("MG_SKIP_CUDA_CHECK", "1")
    monkeypatch.setattr(MG, "visible_devices", lambda: ["0", "1", "2", "3"])
    calls = []

    def fake(module, argv, n, log_dir, done_fn=None, total=None, **k):
        MG.check_num_gpus(n)
        m = importlib.import_module(module)
        for i in range(n):
            calls.append((module, i, n))
            monkeypatch.setenv("SHARD_ID", str(i)); monkeypatch.setenv("NUM_SHARDS", str(n))
            rc = m.main(MG.child_argv(list(argv), i, n))
            if rc:
                return rc
        monkeypatch.delenv("SHARD_ID"); monkeypatch.delenv("NUM_SHARDS")
        return 0
    monkeypatch.setattr(MG, "run_on_gpus", fake)
    return calls


def test_gen_num_gpus_equals_n1(monkeypatch, tmp_path, inproc):
    import torch
    _SeedPipe, _gen, _gen_files = TS._SeedPipe, TS._gen, TS._gen_files
    one = tmp_path / "one"; assert _gen(monkeypatch, tmp_path, one, _SeedPipe(), "--batch_size", "1") == 0
    many = tmp_path / "many"; assert _gen(monkeypatch, tmp_path, many, _SeedPipe(), "--batch_size", "2", "--num_gpus", "3") == 0
    assert [c[1] for c in inproc] == [0, 1, 2]
    la, va, ca = _gen_files(one); lb, vb, cb = _gen_files(many)
    assert ca == cb and va == vb and list(la) == list(lb) and all(torch.equal(la[k], lb[k]) for k in la)
    assert sorted(f for f in os.listdir(many) if f.startswith("gen_log")) == ["gen_log.csv"]
    assert len(list(csv.reader(open(many / "gen_log.csv")))) == len(list(csv.reader(open(one / "gen_log.csv"))))


def test_b5_num_gpus_equals_n1_and_resume_other_n(b5, tmp_path, monkeypatch, inproc):
    _b5_run, _vals = TS._b5_run, TS._vals
    B, gen, calls = b5
    one = str(tmp_path / "one" / "metrics.jsonl"); assert _b5_run(B, gen, one) == 0
    many = str(tmp_path / "many" / "metrics.jsonl")
    assert _b5_run(B, gen, many, "--num_shards", "4", "--shard_id", "2") == 0         # 예전에 N=4 로 일부만
    n0 = len(calls)
    assert _b5_run(B, gen, many, "--num_gpus", "3") == 0                               # 다른 N 으로 이어서
    assert len(calls) - n0 == 9 - 2                                                    # 끝난 2 개는 다시 안 잼
    assert _vals(many) == _vals(one) or sorted(_vals(many)) == sorted(_vals(one))
    assert sorted(os.listdir(os.path.dirname(many))) == ["condition.json", "metrics.jsonl"]


def test_videophy_num_gpus_equals_n1(monkeypatch, tmp_path, inproc):
    from utils_local.physbench import videophy_eval as VE
    vids = tmp_path / "v"; vids.mkdir(); ck = tmp_path / "ck"; ck.mkdir(); (ck / "w.bin").write_bytes(b"w")
    rows = [(f"x{i}.mp4", f"cap {i}") for i in range(7)]
    for v, _ in rows:
        (vids / v).write_bytes(v.encode())
    cap = tmp_path / "cap.csv"
    with open(cap, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption"]); w.writerows(rows)

    def fake(a, todos, rec):
        for t, todo in todos.items():
            with open(os.path.join(rec, f"videophy_{t}.csv"), "a", newline="") as f:
                for vp, c in todo:
                    csv.writer(f).writerow([vp, c, 0.25 if t == "sa" else int(vp[-5]) / 10])
    monkeypatch.setattr(VE, "videophy1", fake)
    base = ["--bench", "videophy", "--videos", str(vids), "--captions", str(cap), "--ckpt", str(ck)]
    assert VE.main(base + ["--eval_dir", str(tmp_path / "e1"), "--record_dir", str(tmp_path / "r1")]) == 0
    assert VE.main(base + ["--eval_dir", str(tmp_path / "e2"), "--record_dir", str(tmp_path / "r2"), "--num_gpus", "3"]) == 0
    for f in ("videophy.json", "videophy_per_video.csv"):
        assert open(tmp_path / "e1" / f).read() == open(tmp_path / "e2" / f).read()
    assert not [d for d in os.listdir(tmp_path / "r2") if d.startswith("shard_")]


def test_measure_merge_shard_files_n1_names(tmp_path):
    from utils_local.jepa_score import measure as M
    out = tmp_path / "vjs"; out.mkdir()
    names = [f"a{k}.mp4" for k in range(5)]
    (out / "scores.jsonl").write_text(json.dumps({"id": "a1.mp4", "score": 1.0}) + "\n")
    for i in range(2):
        with open(out / f"scores_s{i}of2.jsonl", "w") as f:
            for n in SH.shard_items(names, i, 2):
                f.write(json.dumps({"id": n, "score": float(n[1])}) + "\n")
        with open(out / f"timing_s{i}of2.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=M.TIMING_COLS); w.writeheader()
            for n in SH.shard_items(names, i, 2):
                w.writerow({"id": n, "total_s": 1})
        (out / f"progress_s{i}of2.json").write_text("{}")
    os.utime(out / "scores.jsonl", (time.time() + 60, time.time() + 60))              # scores.jsonl 의 a1 줄이 가장 나중 → 그대로 (shard 의 a1 은 안 붙임)
    assert M.merge_shard_files(str(out), names) == 2
    ids = [r["id"] for r in M.read_jsonl(str(out / "scores.jsonl"))]
    assert ids == ["a1.mp4", "a0.mp4", "a2.mp4", "a3.mp4", "a4.mp4"]                # 있던 줄 + 목록 순서, a1 은 다시 안 붙임
    assert [r["id"] for r in csv.DictReader(open(out / "timing.csv"))] == names                  # timing 은 timing.csv 에 없던 id 모두 (다시 합쳐도 맞게)
    assert M.merge_shard_files(str(out), names) == 0                                       # 두 번째는 할 것 없음
    assert sorted(os.listdir(out)) == ["scores.jsonl", "timing.csv"]
    assert M.read_done(str(out)) == set(names)


def test_measure_newer_shard_line_wins(tmp_path):
    """점수는 있었지만 sv 가 없어 다시 잰 id: shard 의 새 줄이 (부모가 합치기 전에 죽었어도) 이김."""
    from utils_local.jepa_score import measure as M
    out = tmp_path / "vjs"; (out / "sv").mkdir(parents=True)
    (out / "scores.jsonl").write_text(json.dumps({"id": "a0.mp4", "score": 1.0}) + "\n")
    os.utime(out / "scores.jsonl", (time.time() - 60, time.time() - 60))
    assert M.read_done(str(out), need_sv=True) == set()                                  # sv 없음 → 다시
    (out / "scores_s0of2.jsonl").write_text(json.dumps({"id": "a0.mp4", "score": None}) + "\n")
    (out / "sv" / M.sv_name("a0.mp4")).write_bytes(b"x")
    assert M.read_done(str(out), need_sv=True) == set()                                  # 새 줄이 null → 옛 점수 + 새 sv 로 완료 아님
    (out / "scores_s0of2.jsonl").write_text(json.dumps({"id": "a0.mp4", "score": 2.0}) + "\n")
    assert M.read_done(str(out), need_sv=True) == {"a0.mp4"}
    M.merge_shard_files(str(out), ["a0.mp4"], need_sv=True)
    assert [r["score"] for r in M.read_jsonl(str(out / "scores.jsonl"))] == [1.0, 2.0]   # 마지막 줄 = 새 점수
    assert M.read_done(str(out), need_sv=True) == {"a0.mp4"}


def test_measure_parse_num_gpus(monkeypatch):
    from utils_local.jepa_score import measure as M
    monkeypatch.setattr(MG, "visible_devices", lambda: ["0", "1"])
    assert M.parse(["--data_root", ".", "--model_key", "x", "--out", "o", "--num_gpus", "2"]).num_gpus == 2
    with pytest.raises(SystemExit) as e:
        M.parse(["--data_root", ".", "--model_key", "x", "--out", "o", "--num_gpus", "4"])
    assert e.value.code == 2
    with pytest.raises(SystemExit):
        M.parse(["--data_root", ".", "--model_key", "x", "--out", "o", "--limit", "-1"])
