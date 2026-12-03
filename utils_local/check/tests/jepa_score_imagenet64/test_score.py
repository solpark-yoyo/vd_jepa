"""CPU checks with a tiny random VJEPA2 (no weights):  python -m pytest -q utils_local/jepa_score_imagenet64/tests
- batched Jacobian == jepa_scoring.py reference (jacobian(lambda x: f(x).sum(0), x)), chunked == looped
- direct svdvals == gram (float64) singular values, score formula == reference
- measure.py resume: done ids skipped, interrupted last line ignored, batch size does not change scores
- make_imagenet64_npz.py: parquet PNG -> planar npz round trip, labels +1, resume (needs pyarrow, else skipped)
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.autograd.functional import jacobian
from transformers import VJEPA2Config, VJEPA2Model

from utils_local.jepa_score_imagenet64 import vjepa2_score as V

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def tiny_model():
    torch.manual_seed(0)
    cfg = VJEPA2Config(patch_size=16, crop_size=32, frames_per_clip=4, tubelet_size=2, hidden_size=48,
                       num_attention_heads=4, num_hidden_layers=2, pred_hidden_size=24,
                       pred_num_attention_heads=4, pred_num_hidden_layers=1, mlp_ratio=2.0)
    model = VJEPA2Model(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def test_jacobian_and_score_match_reference():
    model = tiny_model()
    x = V.preprocess(torch.randint(0, 256, (3, 1, 3, 20, 20), dtype=torch.uint8), crop_size=32)
    J = V.batched_jacobian(model, x, chunk=16)
    J_loop = V.batched_jacobian(model, x, chunk=0)
    J_ref = jacobian(lambda z: V.embed(model, z).sum(0), x).flatten(2).permute(1, 0, 2)  # jepa_scoring.py
    assert J.shape == (3, 48, 3 * 32 * 32)
    assert torch.allclose(J, J_loop, atol=1e-6) and torch.allclose(J, J_ref, atol=1e-6)
    J1 = jacobian(lambda z: V.embed(model, z)[0], x[1:2]).flatten(1)  # single sample == batch row
    assert torch.allclose(J[1], J1, atol=1e-6)
    sv_d = V.singular_values(J, "direct")
    sv_g = V.singular_values(J, "gram")
    assert torch.allclose(sv_d, sv_g, rtol=1e-3, atol=1e-4)
    score, sv = V.jepa_score(model, x, chunk=16, svd="direct")
    with torch.inference_mode():
        ref = torch.linalg.svdvals(J_ref).clip_(1e-6).log_().sum(1)
    assert torch.allclose(score, ref, atol=1e-4)
    score_v, sv_v = V.jepa_score(model, V.preprocess(torch.rand(2, 4, 3, 32, 32), crop_size=32), chunk=8, svd="gram", store="cpu")
    assert score_v.shape == (2,) and sv_v.shape == (2, 48)


def test_preprocess_short_side_center_crop():
    x = V.preprocess(torch.zeros(1, 2, 3, 40, 80, dtype=torch.uint8), crop_size=32)
    assert x.shape == (1, 2, 3, 32, 32)
    m = torch.tensor(V.IMAGENET_MEAN).view(1, 1, 3, 1, 1)
    sd = torch.tensor(V.IMAGENET_STD).view(1, 1, 3, 1, 1)
    assert torch.allclose(x, (0 - m) / sd)


def test_measure_resume_and_batch(tmp_path):
    model = tiny_model()
    model.save_pretrained(tmp_path / "model")
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, size=(24, 3 * 64 * 64), dtype=np.uint8)
    (tmp_path / "data").mkdir()
    np.savez(tmp_path / "data" / "val_data.npz", data=data, labels=np.repeat(np.arange(1, 4), 8))
    env = {**os.environ, "PYTHONPATH": ROOT}

    def run(out, *extra):
        cmd = [sys.executable, "-m", "utils_local.jepa_score_imagenet64.measure", "--model_key", str(tmp_path / "model"),
               "--data_root", str(tmp_path / "data"), "--out", str(out), "--device", "cpu", "--jac_chunk", "8", *extra]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-2000:]
        return [l for l in r.stdout.splitlines() if l.startswith("[measure]")][0]

    def rows(out):
        out_rows = []
        for l in open(out / "scores.jsonl"):
            try:
                out_rows.append(json.loads(l))
            except json.JSONDecodeError:  # the interrupted line stays in the file and is ignored
                pass
        return out_rows

    assert run(tmp_path / "b4", "--limit", "8", "--batch_size", "4").endswith("0 done, 8 to do -> " + str(tmp_path / "b4" / "scores.jsonl"))
    with open(tmp_path / "b4" / "scores.jsonl", "a") as f:
        f.write('{"id": "val_data:99", "lab')  # interrupted write
    assert run(tmp_path / "b4", "--num_per_class", "4", "--batch_size", "4").startswith("[measure] 8 done, 8 to do")
    run(tmp_path / "b1", "--num_per_class", "4", "--batch_size", "1")
    a, b = rows(tmp_path / "b4"), rows(tmp_path / "b1")
    assert len(a) == 16 and len({r["id"] for r in a}) == 16  # 8 (limit) + 8 new of the 12 chosen
    sa, sb = {r["id"]: r["score"] for r in a}, {r["id"]: r["score"] for r in b}
    assert len(sb) == 12 and set(sb) <= set(sa) and max(abs(sa[i] - sb[i]) for i in sb) < 1e-3
    assert run(tmp_path / "b4", "--num_per_class", "4", "--batch_size", "4").startswith("[measure] 16 done, 0 to do")


def test_make_imagenet64_npz(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import io
    import pyarrow as pa
    from PIL import Image
    from utils_local.jepa_score_imagenet64.imagenet64 import ImageNet64
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(19, 64, 64, 3), dtype=np.uint8)  # 13 train + 6 val
    labels = np.arange(19) % 3

    def png(a):
        b = io.BytesIO()
        Image.fromarray(a).save(b, format="PNG")
        return b.getvalue()

    def write(path, idx):
        col = pa.array([{"bytes": png(imgs[i]), "path": None} for i in idx],
                       pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
        pq.write_table(pa.table({"image": col, "label": pa.array(labels[list(idx)])}), path, row_group_size=4)

    (tmp_path / "hf" / "data").mkdir(parents=True)
    write(tmp_path / "hf" / "data" / "train-00000-of-00002.parquet", range(0, 7))
    write(tmp_path / "hf" / "data" / "train-00001-of-00002.parquet", range(7, 13))
    write(tmp_path / "hf" / "data" / "val-00000-of-00001.parquet", range(13, 19))
    cmd = [sys.executable, os.path.join(ROOT, "utils_local", "jepa_score", "make_imagenet64_npz.py"),
           "--src", str(tmp_path / "hf"), "--out", str(tmp_path / "npz"), "--batch_rows", "5"]

    def run():
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        return r.stdout

    def check():
        for split, idx in (("train", range(0, 13)), ("val", range(13, 19))):
            got = list(ImageNet64(str(tmp_path / "npz"), split).items())
            assert [g[1] for g in got] == labels[list(idx)].tolist()  # reader gives 0-based labels back
            assert all(np.array_equal(g[2], imgs[i].transpose(2, 0, 1)) for g, i in zip(got, idx))
        assert np.load(tmp_path / "npz" / "train_data_batch_2.npz")["labels"].tolist() == (labels[5:13] + 1).tolist()

    run()
    assert sorted(os.listdir(tmp_path / "npz")) == ["train_data_batch_1.npz", "train_data_batch_2.npz", "val_data.npz"]
    check()
    os.remove(tmp_path / "npz" / "train_data_batch_2.npz")
    (tmp_path / "npz" / "_tmp_train_data_batch_2.npz").write_bytes(b"x")  # leftover of an interrupted run
    out = run()
    assert out.count("[skip]") == 2 and out.count("[done]") == 1
    check()
