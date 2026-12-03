"""motive.wmreward_pool (CPU, 가짜 scorer): 가운데 4 초만 읽음, 이어 하기, N=1 vs 2 shard 같음, scores.csv, select wmreward (낮은 surprise 순)."""
import csv
import json
import os

import numpy as np
import pytest

from utils_local.jepa_reward import wan
from utils_local.motive import select as S
from utils_local.motive import wmreward_pool as WP


def _mp4(path, n, fps, val):
    fr = np.zeros((n, 32, 32, 3), np.float32)
    for k in range(n):
        fr[k] = val + 0.3 * (k / n)                                   # 시간에 따라 밝아짐 → 가운데 자르기가 값에 드러남
    wan.write_mp4(str(path), fr, fps)


@pytest.fixture
def pool(tmp_path, monkeypatch):
    monkeypatch.setenv("MOTIVE_WM_FACTORY", "utils_local.check.tests.motive.wm_fakes:make")
    monkeypatch.setenv("MG_SKIP_CUDA_CHECK", "1")
    vr = tmp_path / "v"; vr.mkdir()
    rows = []
    for k, (n, fps, val) in enumerate([(150, 25, 0.1), (240, 30, 0.5), (130, 24, 0.3), (200, 25, 0.2)]):
        _mp4(vr / f"c{k}.mp4", n, fps, val); rows.append([f"c{k}", f"c{k}.mp4", "x"])
    pl = tmp_path / "pool.csv"
    with open(pl, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "video", "caption"]); w.writerows(rows)
    return tmp_path, pl, vr


def _scores(p):
    return {r["id"]: float(r["surprise"]) for r in csv.DictReader(open(p))}


def test_center_idx():
    assert WP.center_idx(150, 25, 4.0) == list(range(25, 125))
    assert len(WP.center_idx(241, 30, 4.0)) == 120
    with pytest.raises(RuntimeError):
        WP.center_idx(90, 30, 4.0)
    c = WP.clip_idx(240, 30.0, 4.0, 24.0)                                  # 30 fps 의 가운데 120 frame → 24 fps 96 frame
    assert len(c) == 96 and c[0] == 60 and c[1] == 61 and c[4] == 65 and c[-1] <= 179
    assert len(WP.clip_idx(100, 25.0, 4.0, 24.0)) == 96 and len(WP.clip_idx(96, 24.0, 4.0, 24.0)) == 96


def test_score_resume_shards_and_select(pool):
    tmp, pl, vr = pool
    base = ["--pool_list", str(pl), "--video_root", str(vr), "--batch_size", "2", "--device", "cpu"]
    assert WP.main(base + ["--out", str(tmp / "a" / "scores.jsonl"), "--num_gpus", "1"]) == 0
    A = _scores(tmp / "a" / "scores.csv")
    rec = [json.loads(x) for x in open(tmp / "a" / "scores.jsonl")]
    assert [r["n_frames"] for r in rec] == [96, 96, 96, 96] and "one_minus_surprise" in rec[0] and json.load(open(tmp / "a" / "condition.json"))["center_sec"] == 4.0
    m0 = os.path.getmtime(tmp / "a" / "scores.jsonl")
    assert WP.main(base + ["--out", str(tmp / "a" / "scores.jsonl"), "--num_gpus", "1"]) == 0        # 이어 하기: 다시 재지 않음
    assert len(open(tmp / "a" / "scores.jsonl").readlines()) == 4
    os.environ["MG_TEST_DEVICES"] = "0,1"
    try:
        assert WP.main(base + ["--out", str(tmp / "b" / "scores.jsonl"), "--num_gpus", "2"]) == 0
    finally:
        os.environ.pop("MG_TEST_DEVICES")
    assert _scores(tmp / "b" / "scores.csv") == A
    with pytest.raises(SystemExit):                                                                # 조건이 다름 → 멈춤
        WP.main(base + ["--out", str(tmp / "a" / "scores.jsonl"), "--center_sec", "3.0"])
    out = tmp / "sel"
    args = ["wmreward", "--pool_list", str(pl), "--scores", str(tmp / "a" / "scores.csv"), "--video_root", str(vr), "--frac", "0.5", "--out_dir", str(out)]
    assert S.main(args) == 0
    want = sorted(A, key=lambda i: (A[i], i))[:2]
    assert [r["id"] for r in csv.DictReader(open(out / "selected.csv"))] == want
    assert S.main(args) == 0
    bad = tmp / "bad.csv"; bad.write_text("id,surprise\nc0,0.1\n")
    with pytest.raises(SystemExit):                                                                # 점수가 빠진 clip → 멈춤
        S.main(["wmreward", "--pool_list", str(pl), "--scores", str(bad), "--video_root", str(vr), "--frac", "0.5", "--out_dir", str(tmp / "s2")])
    _mp4(vr / "c1.mp4", 240, 30, 0.9)                                                             # 영상이 바뀜 → select 멈춤
    with pytest.raises(SystemExit, match="sha256"):
        S.main(args[:-1] + [str(tmp / "s3")])



def test_guards(pool):
    """condition.json 없이 옛 점수 → 멈춤, 끊긴 마지막 줄은 잘라 내고 이어 감, 다른 N 의 조각 완료 기록 재사용, min_seconds < center_sec → 멈춤 (Codex r1)."""
    tmp, pl, vr = pool
    base = ["--pool_list", str(pl), "--video_root", str(vr), "--batch_size", "2", "--device", "cpu", "--num_gpus", "1"]
    o = tmp / "g" / "scores.jsonl"; o.parent.mkdir()
    o.write_text('{"id": "c0", "surprise": 0.1}\n')
    with pytest.raises(SystemExit, match="condition"):
        WP.main(base + ["--out", str(o)])
    o.unlink()
    assert WP.main(base + ["--out", str(o)]) == 0
    lines = open(o).read().splitlines()
    p3 = tmp / "g" / "scores.s1of3.jsonl"                                                         # 다른 N 의 조각에 완료 기록 + 끊긴 줄
    p3.write_text(lines[1] + "\n" + '{"id": "c2", "surp')
    o.write_text(lines[0] + "\n")
    os.remove(tmp / "g" / "scores.csv")
    assert WP.main(base + ["--out", str(o)]) == 0
    got = [json.loads(x)["id"] for x in open(o)]
    assert sorted(got) == ["c0", "c1", "c2", "c3"]
    json.dump({"args": {"min_seconds": 2.0}}, open(tmp / "lists.json", "w"))
    with pytest.raises(SystemExit, match="min_seconds"):
        WP.main(base + ["--out", str(tmp / "h" / "scores.jsonl")])
