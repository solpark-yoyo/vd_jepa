"""shells/offline/common/multi_gpu.sh run_sharded — CPU 가짜 일꾼 (GPU 번호는 env 로만 넘김, GPU 를 쓰지 않음)."""
import json
import os
import signal
import subprocess
import sys
import time

from utils_local.common import shard as SH

ROOT = SH.__file__.rsplit("/utils_local/", 1)[0]
MG = os.path.join(ROOT, "shells", "offline", "common", "multi_gpu.sh")

# 일꾼: 항목 0..N-1 중 자기 shard 를 차례로, 항목마다 한 줄 (이어 하기: 끝난 id 는 건너뜀), tqdm, 값 = 항목 번호의 함수
WORKER = r'''
import json, os, sys, time
sys.path.insert(0, os.environ["VDJ_ROOT"])
from utils_local.common import shard as SH
out, n_items, delay = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
i, n = SH.env_int("SHARD_ID", 0), SH.env_int("NUM_SHARDS", 1)
part = SH.part_path(out, i, n)
done = {r["id"] for r in SH.read_jsonl(part)}
mine = SH.shard_items([f"v{k:02d}" for k in range(n_items)], i, n)
todo = [x for x in mine if x not in done]
print("gpu", os.environ.get("CUDA_VISIBLE_DEVICES"), "shard", i, n, flush=True)
with open(part, "a") as f, SH.progress(len(mine), len(mine) - len(todo), f"w{i}") as bar:
    for x in todo:
        time.sleep(delay)
        f.write(json.dumps({"id": x, "v": int(x[1:]) ** 2 + 0.5}) + "\n"); f.flush()
        bar.update(1)
if os.environ.get("FAIL_SHARD") == str(i):
    sys.exit(5)
if os.environ.get("GRANDCHILD"):
    import subprocess
    subprocess.Popen(["sleep", os.environ["GRANDCHILD"]]).wait()
'''


def _sh(tmp, script, **env):
    e = {**os.environ, "VDJ_ROOT": ROOT, **env}
    return subprocess.run(["bash", "-c", f'source "{MG}"; {script}'], cwd=tmp, env=e, capture_output=True, text=True, timeout=120)


def _worker(tmp):
    p = os.path.join(tmp, "worker.py"); open(p, "w").write(WORKER); return p


def test_success_env_logs_summary(tmp_path):
    w = _worker(str(tmp_path)); out = str(tmp_path / "o.jsonl")
    r = _sh(str(tmp_path), f'GPUS=3,5 RECORD_DIR=rec run_sharded {sys.executable} {w} {out} 9 0; echo rc=$?')
    assert "rc=0" in r.stdout, r.stdout + r.stderr
    logs = [open(tmp_path / "rec" / "log" / f"shard_{i}.log").read() for i in range(2)]
    assert "gpu 3 shard 0 2" in logs[0] and "gpu 5 shard 1 2" in logs[1]
    assert "shard 0/2 gpu 3 rc=0 done/total=5/5" in r.stdout and "shard 1/2 gpu 5 rc=0 done/total=4/4" in r.stdout
    assert SH.merge_jsonl(out, 2, [f"v{k:02d}" for k in range(9)], need=("v",)) == []


def test_failure_named_and_others_finish(tmp_path):
    w = _worker(str(tmp_path)); out = str(tmp_path / "o.jsonl")
    r = _sh(str(tmp_path), f'GPUS=0,1,2 RECORD_DIR=rec run_sharded {sys.executable} {w} {out} 6 0; echo rc=$?', FAIL_SHARD="1")
    assert "rc=5" in r.stdout and "shard 1 (gpu 1, rc 5)" in r.stderr
    assert SH.merge_jsonl(out, 3, [f"v{k:02d}" for k in range(6)], need=("v",)) == []      # 다른 shard 는 끝까지


def test_needs_log_dir_and_set_e_caller(tmp_path):
    assert "rc=2" in _sh(str(tmp_path), 'GPUS=0 run_sharded true; echo rc=$?').stdout                       # log 자리 없음
    w = _worker(str(tmp_path)); out = str(tmp_path / "o.jsonl")
    r = _sh(str(tmp_path), f'set -e; GPUS=0,1 RECORD_DIR=rec run_sharded {sys.executable} {w} {out} 4 0 || echo rc=$?', FAIL_SHARD="0")
    assert "rc=5" in r.stdout and "shard 0 (gpu 0, rc 5)" in r.stderr and "shard 1/2 gpu 1 rc=0" in r.stdout


def test_bad_gpus_and_dry_run(tmp_path):
    assert "rc=2" in _sh(str(tmp_path), 'GPUS=0,0 run_sharded true; echo rc=$?').stdout
    assert "rc=2" in _sh(str(tmp_path), 'GPUS=a run_sharded true; echo rc=$?').stdout
    r = _sh(str(tmp_path), 'DRY_RUN=1 GPUS=0,1 RECORD_DIR=rec run_sharded echo {i}/{n}@{gpu}; echo rc=$?')
    assert "rc=0" in r.stdout and "0/2@0" in r.stdout and "1/2@1" in r.stdout and not (tmp_path / "rec").exists()


def test_kill_parent_stops_all_and_resume_matches_uninterrupted(tmp_path):
    w = _worker(str(tmp_path)); ids = [f"v{k:02d}" for k in range(16)]
    ref = str(tmp_path / "ref.jsonl")
    assert "rc=0" in _sh(str(tmp_path), f'GPUS=0,1,2,3 RECORD_DIR=r0 run_sharded {sys.executable} {w} {ref} 16 0; echo rc=$?').stdout
    assert SH.merge_jsonl(ref, 4, ids, need=("v",)) == []
    out = str(tmp_path / "o.jsonl")
    e = {**os.environ, "VDJ_ROOT": ROOT, "GPUS": "0,1,2,3", "RECORD_DIR": "r1"}
    p = subprocess.Popen(["bash", "-c", f'source "{MG}"; run_sharded {sys.executable} {w} {out} 16 0.4'], cwd=tmp_path, env=e,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(1.5)
    p.send_signal(signal.SIGTERM)
    so, se = p.communicate(timeout=60)
    assert p.returncode == 130, so + se
    time.sleep(0.5)
    left = subprocess.run(["pgrep", "-f", f"{w} {out}"], capture_output=True, text=True).stdout.split()
    assert left == []                                                                     # shard 가 남지 않음
    part = sum(len(SH.read_jsonl(SH.part_path(out, i, 4))) for i in range(4))
    assert 0 < part < 16                                                                  # 중간에 끊김
    assert SH.merge_jsonl(out, 4, ids, need=("v",))                                       # 아직 빠짐
    r = _sh(str(tmp_path), f'GPUS=0,1,2,3 RECORD_DIR=r1 run_sharded {sys.executable} {w} {out} 16 0; echo rc=$?')
    assert "rc=0" in r.stdout
    assert SH.merge_jsonl(out, 4, ids, need=("v",)) == []
    assert open(out).read() == open(ref).read()                                           # 끊고 이어 한 결과 = 한 번에 끝까지


def test_parent_sigkill_kills_shards_and_grandchildren(tmp_path):
    """부모 bash 가 KILL 로 죽어도 shard 와 그 자식 (손자 process) 까지 남지 않음 (감시 process 가 process group 째 TERM)."""
    w = _worker(str(tmp_path)); out = str(tmp_path / "k.jsonl"); gc = "4567.25"
    e = {**os.environ, "VDJ_ROOT": ROOT, "GPUS": "0,1", "RECORD_DIR": "rk", "GRANDCHILD": gc}
    p = subprocess.Popen(["bash", "-c", f'source "{MG}"; run_sharded {sys.executable} {w} {out} 2 0'], cwd=tmp_path, env=e,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        if len(subprocess.run(["pgrep", "-f", f"^sleep {gc}$"], capture_output=True, text=True).stdout.split()) == 2:
            break
        time.sleep(0.1)
    p.kill(); p.wait()
    time.sleep(2.5)
    assert subprocess.run(["pgrep", "-f", f"{w} {out}"], capture_output=True, text=True).stdout.split() == []
    assert subprocess.run(["pgrep", "-f", f"^sleep {gc}$"], capture_output=True, text=True).stdout.split() == []
