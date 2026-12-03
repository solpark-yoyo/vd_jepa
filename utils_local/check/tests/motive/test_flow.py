"""motive.flow·clip_io·latents: 작은 mp4 + 가짜 tracker·encoder 로 fps 재표집·이어 하기·shard·GPU 수 (CPU)."""
import csv
import json
import os

import numpy as np
import pytest
import torch

from utils_local.motive import clip_io, common as C, flow as FL, latents as LT
from utils_local.check.tests.motive.fakes import fake_encoder, fake_tracker

IDS = ["v0", "v1", "v2", "v3"]


def _mp4(path, n, fps=24, h=40, w=64, seed=0):
    import av
    rng = np.random.default_rng(seed)
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps); s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"crf": "0"}
        for k in range(n):
            img = np.full((h, w, 3), (k * 9) % 256, np.uint8); img[:, : (k * 3) % w] = rng.integers(0, 255)
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def _data(tmp):
    vr = tmp / "vid"; vr.mkdir()
    for k, i in enumerate(IDS):
        _mp4(vr / f"{i}.mp4", 5 if i == "v2" else 20, seed=k)                # v2 = 짧음 (T=9 @16fps ← 24fps 는 frame 13 개 필요)
    with open(tmp / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "video", "caption"]); w.writerows([[i, f"{i}.mp4", f"a clip {i}"] for i in IDS])
    return vr


def _args(tmp, vr, out, *extra):
    return ["--list", str(tmp / "list.csv"), "--video_root", str(vr), "--out", str(out), "--T", "9", "--fps", "16", "--H", "32", "--W", "48",
            "--device", "cpu", "--num_gpus", "1", "--tracker_ckpt", str(tmp / "none.pth"), *extra]


def test_src_indices_and_load_clip(tmp_path):
    assert clip_io.src_indices(5, 24, 16) == [0, 2, 3, 5, 6]
    assert clip_io.src_indices(3, 16, 16) == [0, 1, 2]
    _mp4(tmp_path / "a.mp4", 20)
    x = clip_io.load_clip(str(tmp_path / "a.mp4"), 9, 16, 32, 48)
    assert x.shape == (9, 3, 32, 48) and x.dtype == torch.uint8
    assert abs(int(x[1, 0, 0, -1]) - (2 * 9) % 256) <= 2                         # frame 1 ← 원 frame 2 (1.5 → half-up)
    assert clip_io.load_clip(str(tmp_path / "a.mp4"), 21, 16, 32, 48) is None    # 원 frame 31 개 필요


def _masks(out):
    return {i: np.load(out / f"{i}.npz")["mask"] for i in IDS if (out / f"{i}.npz").exists()}


def test_flow_resume_shards_gpus(tmp_path, monkeypatch):
    vr = _data(tmp_path)
    out = tmp_path / "f"
    out.mkdir(); np.savez(out / "v2.npz", mask=np.zeros(1), conf_fp=np.array("old"))     # 옛 결과 → skip 때 지워져야 함
    assert FL.main(_args(tmp_path, vr, out, "--batch_size", "2"), tracker_loader=fake_tracker) == 0
    assert not (out / "v2.npz").exists()
    m = _masks(out)
    assert sorted(m) == ["v0", "v1", "v3"] and m["v0"].shape == (3, 2, 3) and m["v0"].dtype == np.float16
    z = np.load(out / "v0.npz"); assert str(z["flow_mode"]) == "pair" and float(z["mag_max"]) >= float(z["mag_mean"])
    assert "v2" in C.read_skipped(str(out))
    mt = {i: os.path.getmtime(out / f"{i}.npz") for i in m}
    calls = []
    assert FL.main(_args(tmp_path, vr, out), tracker_loader=lambda *x: calls.append(1) or fake_tracker(*x)) == 0
    assert not calls and mt == {i: os.path.getmtime(out / f"{i}.npz") for i in m}
    # shard 두 개를 따로
    o2 = tmp_path / "f2"
    monkeypatch.setenv("MG_SKIP_CUDA_CHECK", "1")                             # worker 판 (--num_shards > 1) 의 --device cpu 는 시험에서만
    for s in (0, 1):
        assert FL.main(_args(tmp_path, vr, o2, "--batch_size", "2", "--shard_id", str(s), "--num_shards", "2"), tracker_loader=fake_tracker) == 0
    m2 = _masks(o2)
    assert sorted(m2) == sorted(m) and all(np.array_equal(m[i], m2[i]) for i in m)
    # --num_gpus 2 (CPU worker)
    monkeypatch.setenv("MG_TEST_DEVICES", "cpu0,cpu1"); monkeypatch.setenv("MG_SKIP_CUDA_CHECK", "1")
    monkeypatch.setenv("MOTIVE_TRACKER_FACTORY", "utils_local.check.tests.motive.fakes:fake_tracker"); monkeypatch.setenv("PYTHONPATH", C.ROOT)
    a = _args(tmp_path, vr, tmp_path / "f3", "--flow_mode", "delta"); a[a.index("--num_gpus") + 1] = "2"
    assert FL.main(a) == 0
    m3 = _masks(tmp_path / "f3")
    assert sorted(m3) == sorted(m) and not np.array_equal(m3["v0"], m["v0"])
    # track0 (비권장, 남겨 둠)
    assert FL.main(_args(tmp_path, vr, tmp_path / "f4", "--flow_mode", "track0"), tracker_loader=fake_tracker) == 0
    m4 = _masks(tmp_path / "f4")
    assert sorted(m4) == sorted(m) and str(np.load(tmp_path / "f4" / "v0.npz")["flow_mode"]) == "track0"
    with pytest.raises(SystemExit):
        FL.main(_args(tmp_path, vr, tmp_path / "f5", "--pair_batch", "0"), tracker_loader=fake_tracker)


def test_flow_skip_then_ok_then_skip(tmp_path):
    """설정 A (T=17: v0 짧음) skip → 설정 B (T=9) 성공 (옛 skip 무효화) → A 다시: B 의 npz 를 지우고 skip."""
    vr = _data(tmp_path); out = tmp_path / "f"
    A = _args(tmp_path, vr, out); A[A.index("--T") + 1] = "17"
    assert FL.main(A, tracker_loader=fake_tracker) == 0
    assert not (out / "v0.npz").exists() and "v0" in C.read_skipped(str(out))
    assert FL.main(_args(tmp_path, vr, out), tracker_loader=fake_tracker) == 0
    assert (out / "v0.npz").exists() and "v0" not in C.read_skipped(str(out))
    assert FL.main(A, tracker_loader=fake_tracker) == 0
    assert not (out / "v0.npz").exists() and "v0" in C.read_skipped(str(out))


def test_flow_missing_weights(tmp_path):
    vr = _data(tmp_path)
    with pytest.raises(SystemExit):
        FL.main(_args(tmp_path, vr, tmp_path / "f"))


def test_latents_resume(tmp_path):
    vr = _data(tmp_path)
    (tmp_path / "ckpt").mkdir()
    out = tmp_path / "lat"
    (out / "_meta").mkdir(parents=True); torch.save({"old": 1}, out / "v2.pt"); open(out / "_meta" / "v2.json", "w").write("{}")
    base = ["--ckpt", str(tmp_path / "ckpt"), "--list", str(tmp_path / "list.csv"), "--video_root", str(vr), "--out", str(out),
            "--T", "9", "--fps", "16", "--H", "32", "--W", "48", "--batch_size", "3", "--num_gpus", "1"]
    assert LT.main(base, encoder_factory=fake_encoder) == 0
    d = torch.load(out / "v0.pt", weights_only=False)
    assert d["latents"].shape == (48, 3, 2, 3) and d["prompt_embeds"].dtype == torch.bfloat16 and d["fps"] == 16 and d["id"] == "v0"
    assert "v2" in C.read_skipped(str(out)) and not (out / "v2.pt").exists() and not (out / "_meta" / "v2.json").exists()
    assert d["latents"].shape == tuple(json.load(open(out / "_meta" / "v0.json"))["shape"])
    assert os.path.exists(out / "_meta" / "v0.json")
    mt = os.path.getmtime(out / "v0.pt"); calls = []
    assert LT.main(base, encoder_factory=lambda a: calls.append(1) or fake_encoder(a)) == 0
    assert not calls and os.path.getmtime(out / "v0.pt") == mt


def test_latents_valid_list(tmp_path):
    vr = _data(tmp_path)
    (tmp_path / "ckpt").mkdir()
    out = tmp_path / "lat"
    v = ["valid", "--ckpt", str(tmp_path / "ckpt"), "--list", str(tmp_path / "list.csv"), "--video_root", str(vr), "--lat_dir", str(out),
         "--out", str(tmp_path / "valid.csv"), "--T", "9", "--fps", "16", "--H", "32", "--W", "48"]
    base = ["--ckpt", str(tmp_path / "ckpt"), "--list", str(tmp_path / "list.csv"), "--video_root", str(vr), "--out", str(out),
            "--T", "9", "--fps", "16", "--H", "32", "--W", "48", "--num_gpus", "1", "--limit", "2"]
    assert LT.main(base, encoder_factory=fake_encoder) == 0
    assert LT.main(v) == 3                                                # v2·v3 가 아직 없음
    assert LT.main(base[:-2], encoder_factory=fake_encoder) == 0
    assert LT.main(v) == 0
    rows = list(csv.DictReader(open(tmp_path / "valid.csv")))
    assert [r["id"] for r in rows] == ["v0", "v1", "v3"] and rows[0]["caption"] == "a clip v0" and list(rows[0]) == ["id", "video", "caption"]
    # 입력 (caption) 이 바뀌면 옛 latent 를 승인하지 않음
    txt = open(tmp_path / "list.csv").read().replace("a clip v1", "changed"); open(tmp_path / "list.csv", "w").write(txt)
    assert LT.main(v) == 3
    # 설정이 바뀌면 (T) 다른 conf → 승인하지 않음
    v2 = list(v); v2[v2.index("--T") + 1] = "13"
    assert LT.main(v2) == 3


def test_grads_checks_common_origin_and_outpath(tmp_path, monkeypatch):
    """latents → flow → latents valid → grads --video_root: 출처가 같으면 0, 다른 영상의 mask 를 끼우면 그 clip 만 계산하지 않고 rc 3."""
    import shutil
    from utils_local.motive import grads as G
    from utils_local.check.tests.motive.fakes import FakeTr
    vr = _data(tmp_path); (tmp_path / "ckpt").mkdir()
    lat, fl = tmp_path / "lat", tmp_path / "flow"
    size = ["--T", "9", "--fps", "16", "--H", "32", "--W", "48"]
    assert LT.main(["--ckpt", str(tmp_path / "ckpt"), "--list", str(tmp_path / "list.csv"), "--video_root", str(vr), "--out", str(lat),
                    "--num_gpus", "1", *size], encoder_factory=fake_encoder) == 0
    assert FL.main(_args(tmp_path, vr, fl), tracker_loader=fake_tracker) == 0
    vl = tmp_path / "valid.csv"
    assert LT.main(["valid", "--ckpt", str(tmp_path / "ckpt"), "--list", str(tmp_path / "list.csv"), "--video_root", str(vr),
                    "--lat_dir", str(lat), "--out", str(vl), *size]) == 0

    def tr(ckpt, dev):
        torch.manual_seed(0)
        return FakeTr(c=48, txt=4096).to(torch.bfloat16)
    g = lambda out, *x: ["--ckpt", str(tmp_path / "ckpt"), "--list", str(vl), "--lat_dir", str(lat), "--flow_dir", str(fl), "--out", str(out),
                         "--proj_dim", "32", "--proj_block", "4096", "--device", "cpu", "--num_gpus", "1",
                         "--tracker_ckpt", str(tmp_path / "none.pth"), *x]
    assert G.main(g(tmp_path / "g", "--video_root", str(vr)), tr_loader=tr) == 0
    assert sorted(f for f in os.listdir(tmp_path / "g") if f.endswith(".npy")) == ["v0.npy", "v1.npy", "v3.npy"]
    shutil.copy(fl / "v3.npz", fl / "v1.npz")                                    # 다른 영상의 mask (모양은 같음)
    assert G.main(g(tmp_path / "g", "--video_root", str(vr)), tr_loader=tr) == 3
    assert not (tmp_path / "g" / "v1.npy").exists() and (tmp_path / "g" / "v0.npy").exists()
    # 출력 경로 제한 (시험 허용 env 를 빼면 pytest tmp 는 workdir 밖)
    monkeypatch.delenv("MOTIVE_ALLOW_OUT")
    for fn in (lambda: FL.main(_args(tmp_path, vr, tmp_path / "f9"), tracker_loader=fake_tracker),
               lambda: G.main(g(tmp_path / "g9"), tr_loader=tr),
               lambda: G.main(["merge", "--list", str(vl), "--grad_dir", str(tmp_path / "g"), "--out", str(tmp_path / "G.npz")])):
        with pytest.raises(SystemExit):
            fn()
