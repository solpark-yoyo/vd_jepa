"""motive.grads: 가짜 transformer (CPU bf16) 로 이어 하기·mask none = W 1·GPU 수·batch 크기와 무관·merge."""
import csv
import json
import os

import numpy as np
import pytest
import torch

from utils_local.motive import common as C
from utils_local.motive import grads as G
from utils_local.check.tests.motive.fakes import fake_transformer

IDS = ["c0", "c1", "c2", "c3", "c4"]
FAKE = "utils_local.check.tests.motive.fakes:fake_transformer"


def _data(tmp, ones=False):
    lat, flow = tmp / "lat", tmp / ("flow1" if ones else "flow")
    lat.mkdir(exist_ok=True); flow.mkdir(exist_ok=True)
    for k, i in enumerate(IDS):
        g = torch.Generator().manual_seed(k)
        torch.save({"latents": torch.randn(8, 3, 4, 6, generator=g), "prompt_embeds": torch.randn(8, 16, generator=g).bfloat16(),
                    "caption": f"cap {i}", "id": i, "T": 9}, lat / f"{i}.pt")
        m = np.ones((3, 4, 6), np.float16) if ones else torch.rand(3, 4, 6, generator=g).numpy().astype(np.float16)
        np.savez(flow / f"{i}.npz", mask=m, conf_fp=np.array("x"))
    with open(tmp / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id"]); w.writerows([[i] for i in IDS])
    (tmp / "ckpt").mkdir(exist_ok=True)
    return lat, flow


def _args(tmp, flow, out, *extra):
    return ["--ckpt", str(tmp / "ckpt"), "--list", str(tmp / "list.csv"), "--lat_dir", str(tmp / "lat"), "--flow_dir", str(flow),
            "--out", str(out), "--proj_dim", "64", "--proj_block", "1024", "--device", "cpu", "--num_gpus", "1", *extra]


def _load(out):
    return {i: np.load(out / f"{i}.npy") for i in IDS}


def test_resume_and_outputs(tmp_path):
    _, flow = _data(tmp_path)
    out = tmp_path / "g"
    assert G.main(_args(tmp_path, flow, out), tr_loader=fake_transformer) == 0
    a = _load(out)
    for i in IDS:
        assert a[i].shape == (64,) and a[i].dtype == np.float32 and abs(np.linalg.norm(a[i]) - 1) < 1e-5
        j = json.load(open(out / f"{i}.json"))
        assert j["loss"] > 0 and j["grad_norm_proj"] > 0 and j["conf_fp"] and "sec" in j and "peak_vram_gb" in j
    assert not np.allclose(a["c0"], a["c1"])
    mt = {i: os.path.getmtime(out / f"{i}.npy") for i in IDS}
    calls = []
    assert G.main(_args(tmp_path, flow, out), tr_loader=lambda *x: calls.append(1) or fake_transformer(*x)) == 0
    assert not calls and mt == {i: os.path.getmtime(out / f"{i}.npy") for i in IDS}
    # 설정이 바뀌면 다시 계산
    assert G.main(_args(tmp_path, flow, out, "--t", "500"), tr_loader=fake_transformer) == 0
    assert not np.allclose(_load(out)["c0"], a["c0"])
    # merge
    assert G.main(["merge", "--list", str(tmp_path / "list.csv"), "--grad_dir", str(out), "--out", str(tmp_path / "G.npz")]) == 0
    z = np.load(tmp_path / "G.npz")
    assert list(z["ids"]) == IDS and z["G"].shape == (5, 64)
    os.remove(out / "c3.npy")
    assert G.main(["merge", "--list", str(tmp_path / "list.csv"), "--grad_dir", str(out), "--out", str(tmp_path / "G2.npz")]) == 3


def test_mask_none_equals_ones_and_max(tmp_path):
    _data(tmp_path); _, f1 = _data(tmp_path, ones=True)
    assert G.main(_args(tmp_path, f1, tmp_path / "ones"), tr_loader=fake_transformer) == 0
    assert G.main(_args(tmp_path, "", tmp_path / "none", "--mask", "none"), tr_loader=fake_transformer) == 0
    a, b = _load(tmp_path / "ones"), _load(tmp_path / "none")
    for i in IDS:
        assert np.array_equal(a[i], b[i])
    assert G.main(_args(tmp_path, f1, tmp_path / "mx", "--mot_reduce", "max"), tr_loader=fake_transformer) == 0
    assert not np.allclose(_load(tmp_path / "mx")["c0"], a["c0"])


def test_loss_formula():
    v = torch.zeros(1, 2, 3, 2, 2); t = torch.ones(1, 2, 3, 2, 2)
    W = torch.zeros(3, 2, 2); W[1, 0, 0] = 1.0
    assert abs(float(G.clip_loss(v, t, W, 9, "mean")) - 1 / 12 / 9) < 1e-7
    assert abs(float(G.clip_loss(v, t, W, 9, "max")) - 1 / 3 / 9) < 1e-7


def test_batch_size_and_num_gpus_invariant(tmp_path, monkeypatch):
    _, flow = _data(tmp_path)
    assert G.main(_args(tmp_path, flow, tmp_path / "b1"), tr_loader=fake_transformer) == 0
    assert G.main(_args(tmp_path, flow, tmp_path / "b3", "--batch_size", "3"), tr_loader=fake_transformer) == 0
    monkeypatch.setenv("MG_TEST_DEVICES", "cpu0,cpu1"); monkeypatch.setenv("MG_SKIP_CUDA_CHECK", "1")
    monkeypatch.setenv("MOTIVE_TR_FACTORY", FAKE); monkeypatch.setenv("PYTHONPATH", C.ROOT)
    argv = _args(tmp_path, flow, tmp_path / "n2", "--batch_size", "2")
    argv[argv.index("--num_gpus") + 1] = "2"
    assert G.main(argv) == 0
    a, b, c = _load(tmp_path / "b1"), _load(tmp_path / "b3"), _load(tmp_path / "n2")
    for i in IDS:
        assert np.array_equal(a[i], b[i]) and np.array_equal(a[i], c[i])
    logs = sorted(os.listdir(tmp_path / "n2" / "_log"))
    assert logs == ["shard_0.log", "shard_1.log"]


def test_missing_input_and_latent_skipped(tmp_path):
    _, flow = _data(tmp_path)
    os.remove(tmp_path / "lat" / "c1.pt")
    C.add_skipped(str(tmp_path / "lat"), "c1", "x", "frame < T")
    os.remove(flow / "c2.npz")
    out = tmp_path / "g"
    assert G.main(_args(tmp_path, flow, out), tr_loader=fake_transformer) == 3
    assert sorted(f for f in os.listdir(out) if f.endswith(".npy")) == ["c0.npy", "c3.npy", "c4.npy"]
    assert "c1" in C.read_skipped(str(out))
    assert G.main(["merge", "--list", str(tmp_path / "list.csv"), "--grad_dir", str(out), "--out", str(tmp_path / "G.npz")]) == 3


def test_eps_shape_mismatch(tmp_path):
    _, flow = _data(tmp_path)
    torch.save({"latents": torch.randn(8, 3, 4, 8), "prompt_embeds": torch.randn(8, 16).bfloat16(), "caption": "x", "id": "c4", "T": 9},
               tmp_path / "lat" / "c4.pt")
    np.savez(flow / "c4.npz", mask=np.ones((3, 4, 8), np.float16), conf_fp=np.array("x"))
    with pytest.raises(SystemExit):
        G.main(_args(tmp_path, flow, tmp_path / "g"), tr_loader=fake_transformer)


def test_skip_invalidates_and_merge_checks_inputs(tmp_path, monkeypatch):
    _, flow = _data(tmp_path)
    out = tmp_path / "g"
    assert G.main(_args(tmp_path, flow, out), tr_loader=fake_transformer) == 0
    mg = ["merge", "--list", str(tmp_path / "list.csv"), "--grad_dir", str(out), "--out", str(tmp_path / "G.npz")]
    # latent 가 바뀌면 (옛 gradient) merge 는 rc 3
    d = torch.load(tmp_path / "lat" / "c2.pt", weights_only=False); d["latents"] = d["latents"] + 1; torch.save(d, tmp_path / "lat" / "c2.pt")
    assert G.main(mg) == 3
    assert G.main(_args(tmp_path, flow, out), tr_loader=fake_transformer) == 0 and G.main(mg) == 0
    # latent 단계에서 skip 되면 옛 gradient 를 지우고 rc 3, merge 도 rc 3 (조용히 빼지 않음)
    os.remove(tmp_path / "lat" / "c1.pt"); C.add_skipped(str(tmp_path / "lat"), "c1", "x", "frame < T")
    assert G.main(_args(tmp_path, flow, out), tr_loader=fake_transformer) == 3
    assert not (out / "c1.npy").exists() and not (out / "c1.json").exists()
    assert G.main(mg) == 3


def test_shape_checked_over_whole_list_before_shard(tmp_path, monkeypatch):
    _, flow = _data(tmp_path)
    torch.save({"latents": torch.randn(8, 3, 4, 8), "prompt_embeds": torch.randn(8, 16).bfloat16(), "caption": "x", "id": "c1", "T": 9},
               tmp_path / "lat" / "c1.pt")
    monkeypatch.setenv("MG_SKIP_CUDA_CHECK", "1")
    with pytest.raises(SystemExit):                                       # shard 0 (c0, c2, c4) 에는 c1 이 없어도 멈춤
        G.main(_args(tmp_path, flow, tmp_path / "g", "--shard_id", "0", "--num_shards", "2"), tr_loader=fake_transformer)
    assert not (tmp_path / "g" / "c0.npy").exists()


def test_zero_mask_saves_zero_vector(tmp_path):
    _, flow = _data(tmp_path)
    np.savez(flow / "c2.npz", mask=np.zeros((3, 4, 6), np.float16), conf_fp=np.array("x"))
    out = tmp_path / "g"
    assert G.main(_args(tmp_path, flow, out), tr_loader=fake_transformer) == 0
    j = json.load(open(out / "c2.json"))
    assert j["zero_grad"] is True and not np.any(np.load(out / "c2.npy"))
    assert json.load(open(out / "c0.json"))["zero_grad"] is False
    assert G.main(["merge", "--list", str(tmp_path / "list.csv"), "--grad_dir", str(out), "--out", str(tmp_path / "G.npz")]) == 0
    z = np.load(tmp_path / "G.npz")
    assert list(z["zero_ids"]) == ["c2"] and not np.any(z["G"][2]) and abs(np.linalg.norm(z["G"][0]) - 1) < 1e-5


def test_t_mid_uses_scheduler(tmp_path):
    import shutil
    src = os.path.join(C.ROOT, "ckpt", "original_ckpt", "ours", "Wan2.2-TI2V-5B-Diffusers", "scheduler", "scheduler_config.json")
    if not os.path.exists(src):
        pytest.skip("Wan2.2 scheduler config 없음")
    _, flow = _data(tmp_path)
    (tmp_path / "ckpt" / "scheduler").mkdir()
    shutil.copy(src, tmp_path / "ckpt" / "scheduler" / "scheduler_config.json")
    out = tmp_path / "g"
    assert G.main(_args(tmp_path, flow, out, "--t", "mid"), tr_loader=fake_transformer) == 0
    hp = json.load(open(out / "c0.json"))["hp"]
    assert hp["t"] == "mid" and hp["mid_index"] == 25 and abs(hp["sigma"] - 0.8331) < 1e-3 and hp["t_value"] == 833.0
    with pytest.raises(SystemExit):
        G.main(_args(tmp_path, flow, out, "--t", "abc"), tr_loader=fake_transformer)
