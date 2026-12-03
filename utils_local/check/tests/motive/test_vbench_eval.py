"""[motive] vbench_eval CPU 시험 (가짜 VBench 차원): 이어 하기 · 지문 · --num_gpus 1 vs 2 merge 동일 · dynamic_degree 재사용 · 가중치 없으면 멈춤."""
import json
import os

import pytest

from utils_local.motive import vbench_eval as VE
from utils_local.motive import dynamic_degree as DD

FAKE = "utils_local.check.tests.motive.vbench_fakes:make"
ROOT = VE.ROOT


def setup(tmp_path, n=5):
    v = tmp_path / "videos"; v.mkdir()
    rows = ["video,caption"]
    for i in range(n):
        (v / f"v{i:02d}_s0.mp4").write_bytes(bytes([i * 7 + 1]) + b"x" * 10)
        rows.append(f"v{i:02d}_s0.mp4,prompt {i}")
    (tmp_path / "captions.csv").write_text("\n".join(rows) + "\n")
    ck = tmp_path / "ck"; (ck / "raft" / "models").mkdir(parents=True)
    (ck / "raft" / "models" / "raft-things.pth").write_bytes(b"raft")
    return v, ck


def calls(p):
    return open(p).read().split("\n")[:-1] if os.path.exists(p) else []


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setenv("MOTIVE_VBENCH_FACTORY", FAKE)
    monkeypatch.setenv("VBENCH_FAKE_CALLS", str(tmp_path / "calls.txt"))
    monkeypatch.setenv("PYTHONPATH", ROOT)
    return tmp_path / "calls.txt"


def argv(v, ck, out, rec, *x):
    return ["--videos", str(v), "--captions", str(v.parent / "captions.csv"), "--out", str(out), "--record", str(rec), "--ckpt_root", str(ck),
            "--device", "cpu", *x]


def test_resume_and_fingerprint(tmp_path, fake):
    v, ck = setup(tmp_path)
    out, rec = tmp_path / "e", tmp_path / "r"
    a = argv(v, ck, out, rec, "--num_gpus", "1")
    assert VE.main(a) == 0
    assert len(calls(fake)) == 5 * 6
    per = [json.loads(l) for l in open(out / "vbench_per_video.jsonl")]
    assert [r["video"] for r in per] == [f"v{i:02d}_s0.mp4" for i in range(5)]
    assert set(VE.DIMS6) <= set(per[0]) and per[0]["src"]["subject_consistency"] == "vbench" and per[3]["caption"] == "prompt 3"
    s = json.load(open(out / "vbench.json"))
    assert s["n"] == 5 and abs(s["dims"]["dynamic_degree"]["score"] - sum(r["dynamic_degree"] for r in per) / 5) < 1e-12
    off = json.load(open(out / "vbench_eval_results.json"))
    assert len(off["imaging_quality"][1]) == 5 and off["imaging_quality"][1][0]["video_results"] > 1     # 공식 영상 값 0–100
    assert VE.main(a) == 0 and len(calls(fake)) == 30                     # 이어 하기: 다 있음 → 부르지 않음
    (v / "v02_s0.mp4").write_bytes(bytes([99]) + b"y")                    # 영상이 바뀜 → 그 영상만 6 차원 다시
    assert VE.main(a) == 0 and len(calls(fake)) == 36
    assert {c.split()[1] for c in calls(fake)[30:]} == {"v02_s0.mp4"}
    with open(rec / "aesthetic_quality.jsonl", "a") as f:                 # 끊긴 줄 (줄바꿈 없음) 은 무시
        f.write('{"id": "v00_s0.mp4", "score": 0.5')
    assert VE.main(a + ["--dims", "aesthetic_quality"]) == 0 and len(calls(fake)) == 36
    assert VE.main(a + ["--dims", "imaging_quality", "--imaging_quality_preprocessing_mode", "shorter"]) == 0   # 인자가 지문에 → 다시
    assert len(calls(fake)) == 41


def test_num_gpus_1_vs_2_same(tmp_path, fake, monkeypatch):
    v, ck = setup(tmp_path, n=7)
    o1, r1, o2, r2 = (tmp_path / x for x in ("e1", "r1", "e2", "r2"))
    assert VE.main(argv(v, ck, o1, r1, "--num_gpus", "1")) == 0
    monkeypatch.setenv("MG_TEST_DEVICES", "cpu0,cpu1"); monkeypatch.setenv("MG_SKIP_CUDA_CHECK", "1")
    n0 = len(calls(fake))
    assert VE.main(argv(v, ck, o2, r2, "--num_gpus", "2")) == 0
    assert len(calls(fake)) - n0 == 7 * 6                                 # 두 worker 가 나눠서 모두 한 번씩
    for f in ("vbench_per_video.jsonl", "vbench_eval_results.json"):
        t1 = open(o1 / f).read(); t2 = open(o2 / f).read()
        assert t1.replace(str(o1), "") == t2.replace(str(o2), "")
    j1, j2 = json.load(open(o1 / "vbench.json")), json.load(open(o2 / "vbench.json"))
    assert j1 == j2
    assert set(os.listdir(r2)) - {"log"} == set(os.listdir(r1)) - {"log"}  # 조각 파일은 지워짐 (N = 1 과 같은 파일 이름)
    assert all(".s" not in x for x in os.listdir(r2))
    n1 = len(calls(fake))
    assert VE.main(argv(v, ck, o2, r2, "--num_gpus", "2")) == 0 and len(calls(fake)) == n1   # 이어 하기 (N=2)
    assert VE.main(argv(v, ck, o2, r2, "--num_gpus", "1")) == 0 and len(calls(fake)) == n1   # 다른 N 으로 이어 해도 같음


def test_partial_shard_then_resume(tmp_path, fake):
    v, ck = setup(tmp_path, n=4)
    out, rec = tmp_path / "e", tmp_path / "r"
    assert VE.main(argv(v, ck, out, rec, "--num_gpus", "1", "--shard_id", "1", "--num_shards", "2")) == 0
    assert len(calls(fake)) == 2 * 6 and not out.exists()                 # worker 는 자기 영상만, 출력은 부모
    assert VE.main(argv(v, ck, out, rec, "--num_gpus", "1")) == 0
    assert len(calls(fake)) == 4 * 6 and (out / "vbench.json").exists()


def test_dd_reuse(tmp_path, fake, monkeypatch):
    v, ck = setup(tmp_path, n=3)
    monkeypatch.setattr(VE, "DD_VB_PINNED", VE.vbench_fp("dynamic_degree"))
    raft = ck / "raft" / "models" / "raft-things.pth"
    ddr = tmp_path / "ddrec"; ddr.mkdir()
    for i, name in enumerate(sorted(os.listdir(v))):
        c = DD.cond_of(DD.file_fp(str(raft)), str(v / name))
        if i == 2:
            c = dict(c, raft_fp="other")                                   # 다른 RAFT → 재사용 안 함
        (ddr / name.replace(".mp4", ".json")).write_text(json.dumps({"video": name, "dynamic": 1 - i % 2, "scores": [1.0], "thres": 8.25,
                                                                     "count_num": 10, "cond": c}))
    out, rec = tmp_path / "e", tmp_path / "r"
    assert VE.main(argv(v, ck, out, rec, "--num_gpus", "1", "--dims", "dynamic_degree", "--dd_record", str(ddr))) == 0
    assert calls(fake) == ["dynamic_degree v02_s0.mp4"]
    per = [json.loads(l) for l in open(out / "vbench_per_video.jsonl")]
    assert [r["dynamic_degree"] for r in per][:2] == [1.0, 0.0]
    assert per[0]["src"]["dynamic_degree"].startswith("motive.dynamic_degree") and per[2]["src"]["dynamic_degree"] == "vbench"


def test_missing_weights_stop(tmp_path, monkeypatch):
    monkeypatch.delenv("MOTIVE_VBENCH_FACTORY", raising=False)
    v, ck = setup(tmp_path, n=1)
    assert VE.main(argv(v, ck, tmp_path / "e", tmp_path / "r", "--num_gpus", "1")) == 2          # 받지 않고 멈춤
    assert VE.main(["--check_weights", "--ckpt_root", str(ck), "--dims", "dynamic_degree"]) == 0
    assert VE.main(["--check_weights", "--ckpt_root", str(ck)]) == 1
    assert not (tmp_path / "e").exists()


def test_bad_args(tmp_path, fake):
    v, ck = setup(tmp_path, n=1)
    with pytest.raises(SystemExit):
        VE.main(argv(v, ck, tmp_path / "e", tmp_path / "r", "--dims", "color"))       # custom_input 이 지원하지 않는 차원
    with pytest.raises(SystemExit):
        VE.main(argv(v, ck, "/tmp/outside_vbench_eval", tmp_path / "r"))           # 허용 root 밖


def test_aggregate_frame_weighted():
    rows = [{"score": 1.0, "n_frames": 3}, {"score": 0.0, "n_frames": 5}]
    assert abs(VE.aggregate("subject_consistency", rows) - 2 / 6) < 1e-12        # Σ sim / Σ (frame − 1)
    assert VE.aggregate("motion_smoothness", rows) == 0.5


def test_dd_reuse_needs_pinned_vbench_code(tmp_path, fake, monkeypatch):
    v, ck = setup(tmp_path, n=1)
    raft = ck / "raft" / "models" / "raft-things.pth"
    ddr = tmp_path / "ddrec"; ddr.mkdir()
    (ddr / "v00_s0.json").write_text(json.dumps({"video": "v00_s0.mp4", "dynamic": 1, "scores": [1.0], "thres": 8.25, "count_num": 10,
                                                 "cond": DD.cond_of(DD.file_fp(str(raft)), str(v / "v00_s0.mp4"))}))
    monkeypatch.setattr(VE, "DD_VB_PINNED", "other")                       # VBench dd code 가 바뀐 것으로 → 재사용 안 함
    assert VE.main(argv(v, ck, tmp_path / "e", tmp_path / "r", "--num_gpus", "1", "--dims", "dynamic_degree", "--dd_record", str(ddr))) == 0
    assert calls(fake) == ["dynamic_degree v00_s0.mp4"]


def test_manifest_only(tmp_path, fake):
    v, ck = setup(tmp_path, n=3)
    (v / "old_s9.mp4").write_bytes(b"\x05old")                            # manifest 밖 mp4 → 멈춤
    with pytest.raises(SystemExit):
        VE.main(argv(v, ck, tmp_path / "e", tmp_path / "r", "--num_gpus", "1"))
    os.remove(v / "old_s9.mp4"); os.remove(v / "v01_s0.mp4")              # manifest 영상이 없음 → 멈춤
    with pytest.raises(SystemExit):
        VE.main(argv(v, ck, tmp_path / "e", tmp_path / "r", "--num_gpus", "1"))


def test_nonfinite_not_recorded_and_batch_equiv(tmp_path, fake, monkeypatch):
    v, ck = setup(tmp_path, n=5)
    o1, r1 = tmp_path / "e1", tmp_path / "r1"
    monkeypatch.setenv("VBENCH_FAKE_NAN", "v02_s0.mp4")
    assert VE.main(argv(v, ck, o1, r1, "--num_gpus", "1", "--batch_size", "2", "--dims", "subject_consistency")) == 1   # 실패 → exit 1
    rows = [json.loads(l) for l in open(r1 / "subject_consistency.jsonl")]
    assert sorted(r["id"] for r in rows) == ["v00_s0.mp4", "v01_s0.mp4", "v03_s0.mp4", "v04_s0.mp4"] and not o1.exists()
    monkeypatch.delenv("VBENCH_FAKE_NAN")
    assert VE.main(argv(v, ck, o1, r1, "--num_gpus", "1", "--batch_size", "2", "--dims", "subject_consistency")) == 0   # 그 영상만 다시
    o2, r2 = tmp_path / "e2", tmp_path / "r2"
    assert VE.main(argv(v, ck, o2, r2, "--num_gpus", "1", "--batch_size", "1", "--dims", "subject_consistency")) == 0
    assert open(o1 / "vbench_per_video.jsonl").read() == open(o2 / "vbench_per_video.jsonl").read()          # batch 와 무관


def test_symlink_and_tail(tmp_path, fake):
    v, ck = setup(tmp_path, n=2)
    rec = tmp_path / "r"; rec.mkdir()
    os.symlink(tmp_path / "elsewhere.jsonl", rec / "subject_consistency.jsonl")   # 안쪽 symlink → 멈춤
    with pytest.raises(SystemExit):
        VE.main(argv(v, ck, tmp_path / "e", rec, "--num_gpus", "1", "--dims", "subject_consistency"))
    assert not (tmp_path / "elsewhere.jsonl").exists()
    os.remove(rec / "subject_consistency.jsonl")
    (rec / "subject_consistency.jsonl").write_text('{"id": "v00_s0.mp4", "sc')       # 끊긴 줄 → 잘라내고 이어 씀
    assert VE.main(argv(v, ck, tmp_path / "e", rec, "--num_gpus", "1", "--dims", "subject_consistency")) == 0
    lines = open(rec / "subject_consistency.jsonl").read().splitlines()
    assert len(lines) == 2 and all(json.loads(l)["id"] for l in lines)


def test_device_is_torch_device():
    import torch
    d = VE.vb_device("cuda")
    assert isinstance(d, torch.device) and d != "cuda"                    # 공식 evaluate.py 와 같은 꼴 → motion_smoothness 는 resize 없는 분기
    assert VE.worker_argv(["--device", "cuda:1"]) == ["--device", "cuda"]


@pytest.mark.skipif(not os.path.isfile(os.path.join(VE.VBENCH, "vbench/motion_smoothness.py")), reason="VBench 없음")
def test_motion_smoothness_branch_same_for_any_n():
    """공식 MotionSmoothness.initialization: device == 'cuda' (문자열) 일 때만 VRAM resize 분기. torch.device 는 늘 다른 분기 (anchor 8192²)."""
    import torch
    src = open(os.path.join(VE.VBENCH, "vbench/motion_smoothness.py")).read()
    assert "if self.device == 'cuda':" in src and "self.anchor_resolution = 8192*8192" in src
    for dev in ("cuda", "cuda:0", "cpu"):
        assert (VE.vb_device(dev) == "cuda") is False


def test_code_fp_covers_third_party():
    fp = VE.code_fp("dynamic_degree")
    assert set(fp) == {"vbench", "motive_score_video", "wrapper"} and fp["vbench"] == VE.vbench_fp("dynamic_degree")
    assert fp["wrapper"] == VE.wrapper_fp() and set(VE.code_fp("motion_smoothness")) == {"vbench", "wrapper"}
    assert VE.DD_VB_PINNED == VE.vbench_fp("dynamic_degree")              # baselines/VBench dd code 가 record 를 만든 판 그대로
    assert "vbench/third_party/RAFT" in VE.CODE_FILES["dynamic_degree"]["vbench"] and "vbench/third_party/amt" in VE.CODE_FILES["motion_smoothness"]["vbench"]


def test_amt_proxy_checks_imgt_pred():
    import torch
    m = VE.Finite(lambda *a, **k: {"imgt_pred": torch.tensor([1.0, float("nan")])}, "AMT", key="imgt_pred")
    with pytest.raises(VE.NotFinite):
        m(0, 1)
    ok = VE.Finite(lambda *a, **k: {"imgt_pred": torch.ones(2)}, "AMT", key="imgt_pred")
    assert ok(0, 1)["imgt_pred"].sum() == 2


def test_dd_reuse_rejects_count_num_zero(tmp_path, fake, monkeypatch):
    v, ck = setup(tmp_path, n=1)
    monkeypatch.setattr(VE, "DD_VB_PINNED", VE.vbench_fp("dynamic_degree"))
    raft = ck / "raft" / "models" / "raft-things.pth"
    ddr = tmp_path / "ddrec"; ddr.mkdir()
    (ddr / "v00_s0.json").write_text(json.dumps({"video": "v00_s0.mp4", "dynamic": 1, "scores": [1.0], "thres": 8.25, "count_num": 0,
                                                 "cond": DD.cond_of(DD.file_fp(str(raft)), str(v / "v00_s0.mp4"))}))
    assert VE.main(argv(v, ck, tmp_path / "e", tmp_path / "r", "--num_gpus", "1", "--dims", "dynamic_degree", "--dd_record", str(ddr))) == 0
    assert calls(fake) == ["dynamic_degree v00_s0.mp4"]                    # 재사용 안 하고 새로 계산


def test_outputs_share_gen(tmp_path, fake):
    v, ck = setup(tmp_path, n=2)
    out = tmp_path / "e"
    assert VE.main(argv(v, ck, out, tmp_path / "r", "--num_gpus", "1")) == 0
    meta = json.load(open(out / "vbench.json"))
    assert meta["gen"] == VE.gen_fp(meta["cond"], meta["video_sha256"], meta["captions"])
    assert {json.loads(l)["gen"] for l in open(out / "vbench_per_video.jsonl")} == {meta["gen"]}


def test_sha_cache_outside_only_in_pytest(tmp_path, monkeypatch):
    from utils_local.motive import common as C
    monkeypatch.setenv("MOTIVE_SHA_CACHE", str(tmp_path / "c.json")); monkeypatch.setenv("MOTIVE_ALLOW_OUTSIDE", "1")
    assert C.sha_cache_path() == str(tmp_path / "c.json")                  # 시험 process 안
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    with pytest.raises(SystemExit):                                         # 일반 실행에서는 env 가 있어도 workdir 밖 금지
        C.sha_cache_path()
