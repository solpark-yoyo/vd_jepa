"""leading sgv · truncated VJS 의 multi-GPU 계약 (2026-11-27): GPU 단계 (measure · videophy_eval) 가 쓰는 common.multi_gpu.run_on_gpus 를
CPU 가짜 worker (utils_local/check/fake_gpu_worker.py) 로 — N 장 결과 = N = 1, 다른 N 으로 이어 하기, N > 보이는 GPU → exit 2,
그리고 leading sgv 몸통이 --num_gpus 를 GPU 단계에 넘기는지 (DRY_RUN)."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]


def _run(tmp, out, n, extra=(), cvd="0,1,2"):
    env = dict(os.environ, PYTHONPATH=str(ROOT), MG_SKIP_CUDA_CHECK="1", CUDA_VISIBLE_DEVICES=cvd)
    env.pop("NUM_GPUS", None)
    return subprocess.run([sys.executable, "-m", "utils_local.check.fake_gpu_worker", "--list", str(tmp / "list.csv"), "--out", str(out),
                           "--num_gpus", str(n), "--batch_size", "2", *extra], env=env, cwd=str(ROOT), capture_output=True, text=True)


def _list(tmp, n=11):
    with open(tmp / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video"]); w.writerows([[f"clips/v{i}.mp4"] for i in range(n)])


def _rows(p):
    return [json.loads(x) for x in open(p)]


def test_n_gpus_equals_one_gpu(tmp_path):
    _list(tmp_path)
    assert _run(tmp_path, tmp_path / "a" / "scores.jsonl", 1).returncode == 0
    r = _run(tmp_path, tmp_path / "b" / "scores.jsonl", 3)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _rows(tmp_path / "a" / "scores.jsonl") == _rows(tmp_path / "b" / "scores.jsonl")   # 같은 줄·같은 순서
    assert sorted(os.listdir(tmp_path / "b")) == ["log", "scores.jsonl"]                      # 조각은 합친 뒤 지움
    assert (tmp_path / "b" / "log" / "shard_0.log").exists()


def test_resume_with_different_n(tmp_path):
    _list(tmp_path, 13)
    out = tmp_path / "r" / "scores.jsonl"
    r = _run(tmp_path, out, 2, ["--stop_after", "2"])                                          # 끊김: worker 마다 2 개 쓰고 rc 1
    assert r.returncode != 0
    parts = [p for p in os.listdir(out.parent) if p.startswith("scores.s")]
    assert len(parts) == 2 and not out.exists()
    assert _run(tmp_path, out, 3).returncode == 0                                               # 다른 N 으로 이어서
    _run(tmp_path, tmp_path / "ref" / "scores.jsonl", 1)
    assert sorted(_rows(out), key=lambda x: x["id"]) == sorted(_rows(tmp_path / "ref" / "scores.jsonl"), key=lambda x: x["id"])
    assert _run(tmp_path, out, 1).returncode == 0                                               # 다 끝난 뒤 N = 1 → 그대로
    assert len(_rows(out)) == 13


def test_n_larger_than_visible_exits_2(tmp_path):
    _list(tmp_path, 3)
    assert _run(tmp_path, tmp_path / "x" / "scores.jsonl", 4, cvd="0,1").returncode == 2


@pytest.mark.parametrize("n", [1, 3])
def test_leading_sgv_body_passes_num_gpus(n):
    """leading sgv 몸통이 measure · videophy 에 --num_gpus 를 넘김 (DRY_RUN, GPU 안 씀). GPU=2,3,4 → LS_NUM_GPUS 3 (진입 shell 이 장 수로)."""
    body = ROOT / "shells/others/physical_aware/leading_sgv_body.sh"
    if "LS_GPU_LOCK_TEMPLATE" not in body.read_text(encoding="utf-8"):
        pytest.skip("제자리 몸통이 아직 multi-GPU 판이 아님 (staging apply 전)")   # 이 경우만 건너뜀
    env = dict(os.environ, DRY_RUN="1", GPU="2,3,4" if n == 3 else "2", MG_SKIP_CUDA_CHECK="1")
    env.pop("LS_NUM_GPUS", None); env.pop("NUM_GPUS", None)
    r = subprocess.run(["bash", "shells/online/exp_add/vjs_phy/leading_sgv_intphys2_pairs.sh"], env=env, cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lines = [x for x in r.stdout.splitlines() if "jepa_score.measure" in x or "videophy_eval" in x]
    assert len(lines) >= 2 and all(f"--num_gpus {n}" in x for x in lines)


def test_one_gpu_needs_a_visible_gpu(tmp_path):
    _list(tmp_path, 2)
    assert _run(tmp_path, tmp_path / "z" / "scores.jsonl", 1, cvd="").returncode == 2
