"""[motive] dynamic_degree CPU 시험: 가짜 RAFT 로 VBench 규칙 (thres·count_num·check_move) · batch 동치 · 이어 하기 · 지문."""
import json
import os

import pytest
import torch

from utils_local.motive import dynamic_degree as DD


class IdPadder:
    def __init__(self, shape):
        self.shape = shape

    def pad(self, *xs):
        return list(xs)


class FakeDD:
    """VBench DynamicDegree 의 method 꼴. 영상 파일 첫 byte = 움직임 크기 (frame 쌍 점수 = 크기 × 쌍 index 짝홀)."""
    def __init__(self):
        self.calls = 0; self.model_calls = 0
        self.model = self._model

    def get_frames(self, path):
        self.calls += 1
        mag = open(path, "rb").read()[0]
        return [torch.full((1, 3, 64, 96), float(mag * (i % 2))) for i in range(16)]    # 짧은 변 64 → thres 1.5, 16 장 → count_num 4

    def set_params(self, frame, count):                              # VBench 식 그대로
        scale = min(list(frame.shape)[-2:])
        self.params = {"thres": 6.0 * (scale / 256.0), "count_num": round(4 * (count / 16.0))}

    def _model(self, i1, i2, iters=20, test_mode=True):
        self.model_calls += 1
        d = (i2 - i1)[:, :2]
        return None, d

    def get_score(self, img, flo):
        assert img.shape[0] == 1 and flo.shape[0] == 1
        return float(flo.abs().mean())

    def check_move(self, score_list):
        c = 0
        for s in score_list:
            if s > self.params["thres"]:
                c += 1
            if c >= self.params["count_num"]:
                return True
        return False


def setup(tmp_path, mags):
    v = tmp_path / "videos"; v.mkdir()
    for i, m in enumerate(mags):
        (v / f"p{i:02d}_s0.mp4").write_bytes(bytes([m]) + b"x" * 10)
    raft = tmp_path / "raft.pth"; raft.write_bytes(b"raft")
    return v, raft


def test_scores_rule_and_batch_equiv(tmp_path):
    v, _ = setup(tmp_path, [0, 5])
    d = FakeDD()
    m0, s0, p = DD.score_video(d, IdPadder, str(v / "p00_s0.mp4"))
    assert m0 == 0 and p == {"thres": 1.5, "count_num": 4} and len(s0) == 15
    m1, s1, _ = DD.score_video(d, IdPadder, str(v / "p01_s0.mp4"), batch_size=1)
    m4, s4, _ = DD.score_video(d, IdPadder, str(v / "p01_s0.mp4"), batch_size=4)
    assert m1 == m4 == 1 and s1 == s4


def test_main_resume_and_outputs(tmp_path):
    v, raft = setup(tmp_path, [0, 5, 7])
    out, rec = tmp_path / "eval", tmp_path / "rec"
    eng = FakeDD(); n_load = []
    loader = lambda r, dev: (n_load.append(r) or eng, IdPadder)
    argv = ["--videos", str(v), "--out", str(out), "--record", str(rec), "--raft", str(raft), "--device", "cpu", "--num_gpus", "1"]
    assert DD.main(argv, loader=loader) == 0
    rows = [json.loads(l) for l in open(out / "dynamic_degree.jsonl")]
    assert [r["video"] for r in rows] == ["p00_s0.mp4", "p01_s0.mp4", "p02_s0.mp4"]
    assert [r["dynamic"] for r in rows] == [0, 1, 1] and rows[1]["n_above"] == 15 and rows[1]["score_max"] == 5.0
    summ = json.load(open(out / "dynamic_degree.json"))
    assert summ["n"] == 3 and abs(summ["mean"] - 2 / 3) < 1e-9
    assert eng.calls == 3
    assert DD.main(argv, loader=loader) == 0                         # 이어 하기: 다 있음 → RAFT 를 읽지도 않음
    assert eng.calls == 3 and len(n_load) == 1
    (v / "p01_s0.mp4").write_bytes(bytes([0]) + b"y" * 10)           # 영상이 바뀜 → 그 영상만 다시
    assert DD.main(argv, loader=loader) == 0
    assert eng.calls == 4
    assert [json.loads(l)["dynamic"] for l in open(out / "dynamic_degree.jsonl")] == [0, 0, 1]
    raft.write_bytes(b"raft2")                                       # RAFT 가중치가 바뀜 → 전부 다시
    assert DD.main(argv, loader=loader) == 0
    assert eng.calls == 7


def test_broken_record_redone(tmp_path):
    v, raft = setup(tmp_path, [5])
    rec = tmp_path / "rec"; rec.mkdir()
    (rec / "p00_s0.json").write_text("{broken")
    eng = FakeDD()
    argv = ["--videos", str(v), "--out", str(tmp_path / "e"), "--record", str(rec), "--raft", str(raft), "--device", "cpu", "--num_gpus", "1"]
    assert DD.main(argv, loader=lambda r, d: (eng, IdPadder)) == 0 and eng.calls == 1


def test_shard_writes_only_records(tmp_path):
    v, raft = setup(tmp_path, [5, 5, 5, 5])
    eng = FakeDD(); out = tmp_path / "e"
    base = ["--videos", str(v), "--out", str(out), "--record", str(tmp_path / "rec"), "--raft", str(raft), "--device", "cpu", "--num_gpus", "1"]
    assert DD.main(base + ["--shard_id", "1", "--num_shards", "2"], loader=lambda r, d: (eng, IdPadder)) == 0
    assert eng.calls == 2 and not out.exists()                       # 합치기는 부모
    assert DD.main(base, loader=lambda r, d: (eng, IdPadder)) == 0 and eng.calls == 4


def test_errors(tmp_path):
    v, raft = setup(tmp_path, [1])
    with pytest.raises(SystemExit):
        DD.main(["--videos", str(v), "--out", "o", "--record", "r", "--raft", str(tmp_path / "none")])
    with pytest.raises(SystemExit):
        DD.main(["--videos", str(tmp_path / "nov"), "--out", "o", "--record", "r", "--raft", str(raft)])


@pytest.mark.skipif(not os.path.isdir(DD.VBENCH), reason="baselines/VBench 없음")
def test_vbench_import_cpu():
    VD, padder = DD.vbench_dd()                                       # easydict 가 없어도 import (RAFT 는 만들지 않음)
    assert hasattr(VD.DynamicDegree, "check_move") and padder.__name__ == "InputPadder"


class NanDD(FakeDD):
    def _model(self, i1, i2, iters=20, test_mode=True):
        d = (i2 - i1)[:, :2]
        return None, d * float("nan")


def test_nonfinite_not_recorded(tmp_path):
    v, raft = setup(tmp_path, [5, 7])
    rec = tmp_path / "rec"; out = tmp_path / "e"
    argv = ["--videos", str(v), "--out", str(out), "--record", str(rec), "--raft", str(raft), "--device", "cpu", "--num_gpus", "1"]
    assert DD.main(argv, loader=lambda r, d: (NanDD(), IdPadder)) == 1          # 실패 → exit 1, 기록·jsonl 없음
    assert not list(rec.glob("*.json")) and not out.exists()
    (rec / "p00_s0.json").write_text(json.dumps({"video": "p00_s0.mp4", "dynamic": 0, "scores": [float("nan")],
                                                  "cond": DD.cond_of(DD.file_fp(str(raft)), str(v / "p00_s0.mp4"))}))
    eng = FakeDD()
    assert DD.main(argv, loader=lambda r, d: (eng, IdPadder)) == 0 and eng.calls == 2   # NaN 기록은 완료로 치지 않음


def test_worker_device_and_full_raft_sha(tmp_path):
    assert DD.worker_argv(["--device", "cuda:1", "--x", "1"]) == ["--device", "cuda", "--x", "1"]
    assert DD.worker_argv(["--device=cuda:2"]) == ["--device=cuda"] and DD.worker_argv(["--device", "cpu"]) == ["--device", "cpu"]
    p = tmp_path / "r.pth"; data = bytearray(b"a" * (5 << 20)); p.write_bytes(bytes(data))
    f1 = DD.file_fp(str(p)); data[len(data) // 2] = 98; p.write_bytes(bytes(data))
    assert DD.file_fp(str(p)) != f1                                               # 가운데가 바뀌어도 지문이 바뀜
