"""utils_local/common/shard.py · b5_metrics shard/merge · (pending 적용 뒤) measure·videophy_eval 의 shard — CPU, 가짜 계산만."""
import argparse
import csv
import json
import os

import pytest

from utils_local.common import shard as SH


def test_shard_items_partition_and_order():
    items = list(range(23))
    parts = [SH.shard_items(items, i, 4) for i in range(4)]
    assert sorted(x for p in parts for x in p) == items
    assert all(p == sorted(p) for p in parts) and parts[1] == [1, 5, 9, 13, 17, 21]
    assert SH.shard_items(items, 0, 1) == items
    for bad in ((4, 4), (-1, 2), (0, 0)):
        with pytest.raises(SystemExit):
            SH.shard_items(items, *bad)


def test_env_defaults(monkeypatch):
    monkeypatch.setenv("SHARD_ID", "2"); monkeypatch.setenv("NUM_SHARDS", "4")
    a = SH.add_shard_args(argparse.ArgumentParser()).parse_args([])
    assert (a.shard_id, a.num_shards) == (2, 4)
    a = SH.add_shard_args(argparse.ArgumentParser()).parse_args(["--shard_id", "0", "--num_shards", "1"])
    assert (a.shard_id, a.num_shards) == (0, 1)
    monkeypatch.delenv("SHARD_ID"); monkeypatch.delenv("NUM_SHARDS")
    a = SH.add_shard_args(argparse.ArgumentParser()).parse_args([])
    assert (a.shard_id, a.num_shards) == (0, 1)
    monkeypatch.setenv("NUM_SHARDS", "x")
    with pytest.raises(SystemExit):
        SH.add_shard_args(argparse.ArgumentParser())


def test_part_path():
    assert SH.part_path("/a/m.jsonl", 0, 1) == "/a/m.jsonl"
    assert SH.part_path("/a/m.jsonl", 1, 4) == "/a/m.s1of4.jsonl"
    assert SH.part_paths("/a/m.jsonl", 2) == ["/a/m.s0of2.jsonl", "/a/m.s1of2.jsonl"]


def _w(p, rows, torn=""):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.write(torn)


def test_merge_jsonl(tmp_path):
    out = str(tmp_path / "m.jsonl"); ids = ["a", "b", "c", "d"]
    _w(SH.part_path(out, 0, 2), [{"id": "a", "v": 1}, {"id": "c", "v": float("nan")}], torn='{"id": "x"')
    _w(SH.part_path(out, 1, 2), [{"id": "b", "v": 2}, {"id": "d", "v": 4}])
    assert SH.merge_jsonl(out, 2, ids, need=("v",)) == ["c"] and not os.path.exists(out)     # 빠지면 안 씀
    _w(SH.part_path(out, 0, 2), [{"id": "a", "v": 1}, {"id": "c", "v": float("nan")}, {"id": "c", "v": 3}])
    assert SH.merge_jsonl(out, 2, ids, need=("v",)) == []
    assert [r["v"] for r in SH.read_jsonl(out)] == [1, 2, 3, 4]
    assert SH.merge_jsonl(out, 2, ids, need=("v",), ok=lambda r: r["id"] != "d") == ["d"]   # ok 가 거부 → 빠짐 (out 은 그대로)
    assert len(SH.read_jsonl(out)) == 4


def test_progress_initial(capsys):
    with SH.progress(10, 4, "t") as b:
        b.update(6)
        assert (b.n, b.total) == (10, 10)


def test_cli_check_files(tmp_path):
    (tmp_path / "x.mp4").write_bytes(b"1")
    lst = tmp_path / "list.csv"; lst.write_text("video\nx.mp4\ny.mp4\n")
    assert SH.main(["check_files", "--list", str(lst), "--root", str(tmp_path)]) == 3
    (tmp_path / "y.mp4").write_bytes(b"1")
    assert SH.main(["check_files", "--list", str(lst), "--root", str(tmp_path)]) == 0


# ------------------------------------------------------------------ b5_metrics shard · merge · 재개 (가짜 physics)
@pytest.fixture
def b5(monkeypatch, tmp_path):
    import torch
    from utils_local.physical_aware import b5_metrics as B
    gen = tmp_path / "gen"; (gen / "videos").mkdir(parents=True)
    rows = [{"video": f"videos/v{i}.mp4", "prompt_id": f"p{i % 3}", "seed": str(i), "prompt": f"prompt {i % 3}"} for i in range(9)]
    with open(gen / "list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    calls = []
    monkeypatch.setattr(B, "read_video", lambda p, m=0: torch.full((3, 3, 4, 4), float(os.path.basename(p)[1:-4])))
    monkeypatch.setattr(B, "src_of", lambda g, r: {"video_fp": r["video"], "prompt_sha": r["prompt"]})

    def phys(v, dev):
        calls.append(float(v[0, 0, 0, 0]))
        if os.environ.get("B5_FAIL_AT") == str(int(v[0, 0, 0, 0])):
            raise KeyboardInterrupt
        x = float(v[0, 0, 0, 0])
        return {k: x * (j + 1) + 0.5 for j, k in enumerate(B.PHYS_KEYS)}
    monkeypatch.setattr(B, "physics", phys)
    return B, str(gen), calls


def _b5_run(B, gen, out, *extra):
    return B.main(["--gen_dir", gen, "--out", out, "--clip_model", "", "--device", "cpu", "--batch_size", "2", *extra])


def _vals(p):
    return [(r["id"], [r[k] for k in r if k not in ("sec", "peak_vram_mib", "src")]) for r in SH.read_jsonl(p)]


def test_b5_sharded_equals_single_and_resumes(b5, tmp_path, monkeypatch):
    B, gen, calls = b5
    one = str(tmp_path / "one" / "metrics.jsonl"); assert _b5_run(B, gen, one) == 0
    many = str(tmp_path / "many" / "metrics.jsonl")
    assert _b5_run(B, gen, many, "--num_shards", "3", "--shard_id", "0", "--batch_size", "1") == 0   # 모든 shard 가 같은 batch (batch 통째로 나누므로)
    assert _b5_run(B, gen, many, "--num_shards", "3", "--merge", "1") == 3            # shard 1·2 가 아직 → 빠짐
    monkeypatch.setenv("B5_FAIL_AT", "4")                                                # shard 1 (v1, v4, v7) 이 v4 에서 끊김
    with pytest.raises(KeyboardInterrupt):
        _b5_run(B, gen, many, "--num_shards", "3", "--shard_id", "1", "--batch_size", "1")
    monkeypatch.delenv("B5_FAIL_AT")
    n0 = len(calls)
    assert _b5_run(B, gen, many, "--num_shards", "3", "--shard_id", "1", "--batch_size", "1") == 0
    assert sorted(calls[n0:]) == [4.0, 7.0]                                             # 끝난 v1 은 건너뜀
    monkeypatch.setenv("SHARD_ID", "2"); monkeypatch.setenv("NUM_SHARDS", "3")          # env 로 shard
    assert _b5_run(B, gen, many, "--batch_size", "1") == 0
    monkeypatch.delenv("SHARD_ID"); monkeypatch.delenv("NUM_SHARDS")
    assert _b5_run(B, gen, many, "--num_shards", "3", "--merge", "1") == 0
    assert _vals(many) == _vals(one)                                                    # 순서·값이 한 번에 돈 것과 같음
    assert not os.path.exists(os.path.join(os.path.dirname(many), "condition.json.tmp"))


# ------------------------------------------------------------------ pending (measure·videophy_eval) 적용 뒤에만
def test_measure_env_shard_defaults(monkeypatch):
    from utils_local.jepa_score import measure as M
    if not hasattr(M, "SH"):
        pytest.skip("measure.py shard 기본값 변경 (research_log/batch_infer_261127/pending) 이 아직 적용되지 않음")
    monkeypatch.setenv("SHARD_ID", "1"); monkeypatch.setenv("NUM_SHARDS", "4")
    a = M.parse(["--data_root", ".", "--model_key", "x", "--out", "o"])
    assert (a.shard_id, a.num_shards) == (1, 4)


def test_videophy_eval_shard_then_merge(monkeypatch, tmp_path):
    from utils_local.physbench import videophy_eval as VE
    if not hasattr(VE, "import_shards"):
        pytest.skip("videophy_eval.py shard 변경 (research_log/batch_infer_261127/pending) 이 아직 적용되지 않음")
    vids = tmp_path / "v"; vids.mkdir(); ck = tmp_path / "ck"; ck.mkdir(); (ck / "w.bin").write_bytes(b"w")
    rows = [(f"x{i}.mp4", f"cap {i}") for i in range(7)]
    for v, _ in rows:
        (vids / v).write_bytes(v.encode())
    cap = tmp_path / "cap.csv"
    with open(cap, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption"]); w.writerows(rows)
    seen = []

    def fake(a, todos, rec):           # 공식 script 대신: VideoPhy 꼴 (videopath, caption, score) 를 append
        for t, todo in todos.items():
            with open(os.path.join(rec, f"videophy_{t}.csv"), "a", newline="") as f:
                for vp, c in todo:
                    seen.append((t, os.path.basename(vp)))
                    csv.writer(f).writerow([vp, c, 0.25 if t == "sa" else int(vp[-5]) / 10])
    monkeypatch.setattr(VE, "videophy1", fake)
    base = ["--bench", "videophy", "--videos", str(vids), "--captions", str(cap), "--ckpt", str(ck)]
    one = base + ["--eval_dir", str(tmp_path / "e1"), "--record_dir", str(tmp_path / "r1")]
    assert VE.main(one) == 0
    many = base + ["--eval_dir", str(tmp_path / "e2"), "--record_dir", str(tmp_path / "r2")]
    for i in range(3):
        assert VE.main(many + ["--num_shards", "3", "--shard_id", str(i)]) == 0
    n0 = len(seen)
    assert VE.main(many + ["--num_shards", "1"]) == 0 and len(seen) == n0               # 들여오기만, 다시 평가 안 함
    assert json.load(open(tmp_path / "e1" / "videophy.json")) == json.load(open(tmp_path / "e2" / "videophy.json"))
    assert open(tmp_path / "e1" / "videophy_per_video.csv").read() == open(tmp_path / "e2" / "videophy_per_video.csv").read()


# ------------------------------------------------------------------ gen.py shard (가짜 pipeline: 값 = 항목 seed 의 generator 로 정해짐)
class _SeedPipe:
    _execution_device = "cpu"

    def __init__(self, fail_seed=None, fail_call=None):
        self.calls, self.fail_seed, self.fail_call = [], fail_seed, fail_call

    def encode_prompt(self, p, **k):
        import torch
        return torch.full((1, 2, 2), float(len(p))), None

    def __call__(self, prompt, generator, callback_on_step_end, **k):
        import numpy as np
        import torch
        seeds = [g.initial_seed() for g in generator]
        self.calls.append(list(zip(prompt, seeds)))
        if (self.fail_seed in seeds and len(self.calls) > 1) or (self.fail_call is not None and len(self.calls) == self.fail_call):
            raise KeyboardInterrupt
        z = torch.stack([torch.randn(4, 2, 2, 2, generator=torch.Generator().manual_seed(s)) + len(p) for s, p in zip(seeds, prompt)])
        callback_on_step_end(self, 0, 0, {"latents": z})
        return __import__("types").SimpleNamespace(frames=np.stack([np.full((5, 8, 8, 3), (s % 7) / 7.0) for s in seeds]))


def _gen(monkeypatch, tmp_path, out, pipe, *extra):
    import torch
    from utils_local.jepa_reward import gen as G, wan
    monkeypatch.setattr(wan, "load_pipeline", lambda *a, **k: pipe)
    monkeypatch.setattr(wan, "ckpt_fp", lambda *a, **k: "fp")
    monkeypatch.setattr(wan, "write_mp4", lambda path, frames, fps: (open(path + ".tmp.mp4", "wb").write(frames.tobytes()), os.replace(path + ".tmp.mp4", path)))
    f = tmp_path / "prompts.txt"; f.write_text("a ball falls\na cup tips over\nwater pours\n")
    return G.main(["--ckpt", str(tmp_path), "--prompts", str(f), "--out", str(out), "--n_seeds", "3", "--seed0", "10", "--cpu_offload", "0", *extra])


def _gen_files(out):
    import torch
    lat = {f: torch.load(os.path.join(out, "latents", f)) for f in sorted(os.listdir(os.path.join(out, "latents")))}
    vid = {f: open(os.path.join(out, "videos", f), "rb").read() for f in sorted(os.listdir(os.path.join(out, "videos")))}
    return lat, vid, open(os.path.join(out, "list.csv")).read()


def test_gen_sharded_batched_equals_single_and_resumes(monkeypatch, tmp_path):
    import torch
    one = tmp_path / "one"; assert _gen(monkeypatch, tmp_path, one, _SeedPipe(), "--batch_size", "1") == 0
    many = tmp_path / "many"
    assert _gen(monkeypatch, tmp_path, many, _SeedPipe(), "--batch_size", "2", "--num_shards", "2", "--shard_id", "0") == 0
    p1 = _SeedPipe(fail_call=2)                                    # shard 1 이 두 번째 batch 에서 끊김
    with pytest.raises(KeyboardInterrupt):
        _gen(monkeypatch, tmp_path, many, p1, "--batch_size", "2", "--num_shards", "2", "--shard_id", "1")
    p2 = _SeedPipe()
    monkeypatch.setenv("SHARD_ID", "1"); monkeypatch.setenv("NUM_SHARDS", "2")
    assert _gen(monkeypatch, tmp_path, many, p2, "--batch_size", "2") == 0
    monkeypatch.delenv("SHARD_ID"); monkeypatch.delenv("NUM_SHARDS")
    done_before = {x for c in p1.calls[:-1] for x in c}
    assert done_before and not ({x for c in p2.calls for x in c} & done_before)     # 끊기기 전에 끝난 것은 다시 안 만듦
    la, va, ca = _gen_files(one); lb, vb, cb = _gen_files(many)
    assert ca == cb and va == vb and list(la) == list(lb) and all(torch.equal(la[k], lb[k]) for k in la)
    assert os.path.exists(many / "gen_log.s0of2.csv") and os.path.exists(many / "gen_log.s1of2.csv") and not os.path.exists(many / "gen_log.csv")
    from utils_local.common import shard as S
    assert S.main(["check_files", "--list", str(many / "list.csv"), "--root", str(many)]) == 0
    assert not [f for f in os.listdir(many) if ".tmp" in f]


def test_read_list_rejects_empty_or_bad_header(tmp_path):
    p = tmp_path / "l.csv"
    for txt in ("", "video\n", "other\nx.mp4\n", "video\n\n"):
        p.write_text(txt)
        if txt == "video\n\n":
            p.write_text('video\n""\n')
        with pytest.raises(SystemExit):
            SH.read_list(str(p), "video")


def test_b5_merge_checks_condition_and_shard_rc(b5, tmp_path, monkeypatch):
    B, gen, calls = b5
    many = str(tmp_path / "m" / "metrics.jsonl")
    for i in range(2):
        assert _b5_run(B, gen, many, "--num_shards", "2", "--shard_id", str(i)) == 0
    with pytest.raises(SystemExit):                                   # 다른 조건 (max_frames) 으로 merge → 멈춤
        _b5_run(B, gen, many, "--num_shards", "2", "--merge", "1", "--max_frames", "5")
    assert _b5_run(B, gen, many, "--num_shards", "2", "--merge", "1") == 0
    bad = str(tmp_path / "bad" / "metrics.jsonl")
    monkeypatch.setattr(B, "physics", lambda v, dev: {k: float("nan") for k in B.PHYS_KEYS})
    assert _b5_run(B, gen, bad, "--num_shards", "2", "--shard_id", "0") == 3     # 유한하지 않은 값 → shard rc 3


def test_shard_items_block_keeps_batches_whole():
    items = list(range(11))
    parts = [SH.shard_items(items, i, 2, block=4) for i in range(2)]
    assert parts == [[0, 1, 2, 3, 8, 9, 10], [4, 5, 6, 7]]                       # batch [0..3] [4..7] [8..10] 가 통째로
    assert sorted(parts[0] + parts[1]) == items and SH.shard_items(items, 0, 1, block=4) == items
    with pytest.raises(SystemExit):
        SH.shard_items(items, 0, 2, block=0)


class _BatchSensitivePipe(_SeedPipe):
    """출력이 batch 구성에 달린 가짜 (bf16 batch 수치 차이 흉내): latent += batch 안 seed 합 × 1e-3."""

    def __call__(self, prompt, generator, callback_on_step_end, **k):
        import torch
        seeds = [g.initial_seed() for g in generator]
        def cb(p, i, t, kw):
            kw["latents"] = kw["latents"] + sum(seeds) * 1e-3
            return callback_on_step_end(p, i, t, kw)
        gens = [torch.Generator().manual_seed(s) for s in seeds]
        return super().__call__(prompt, gens, cb, **k)


def test_gen_resume_reruns_partial_batch_whole(monkeypatch, tmp_path):
    """끝난 항목이 섞인 batch 는 통째로 다시 → 다시 만든 항목이 끊기지 않은 실행과 같음 (batch 구성 유지)."""
    import torch
    out = tmp_path / "g"
    assert _gen(monkeypatch, tmp_path, out, _BatchSensitivePipe(), "--batch_size", "2") == 0
    ref = _gen_files(out)
    victim = sorted(os.listdir(out / "latents"))[1]
    os.unlink(out / "latents" / victim); os.unlink(out / "videos" / victim.replace(".pt", ".mp4"))
    p = _BatchSensitivePipe()
    assert _gen(monkeypatch, tmp_path, out, p, "--batch_size", "2") == 0
    assert len(p.calls) == 1 and len(p.calls[0]) == 2                                   # 그 batch 하나를 통째로
    now = _gen_files(out)
    assert all(torch.equal(ref[0][k], now[0][k]) for k in ref[0]) and ref[1] == now[1]
