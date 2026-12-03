"""CPU checks with a tiny random V-JEPA 2 (no weights):  python -m pytest -q utils_local/check/tests/jepa_score
- frame indices == the official V-JEPA 2 loader rule (fps mode), short videos, fixed stride
- vjepa2_torch.py (plain torch) == the official transformers classes: encoder tokens and model input equal bit for bit
  (these two tests need transformers >= 4.53 and are skipped without it; a stored output of the official class is
  checked everywhere), checkpoint reading, the preprocessing steps, vjepa2_torch as a command (--ref_out / --ref / --video)
- frames get the colour matrix and range their stream is tagged with, whatever PyAV is installed
- batched Jacobian == jepa_scoring.py reference, chunked == looped, direct svdvals == gram, score formula
- measure.py on real mp4 files: timing.csv (seconds + peak VRAM per video), sv files, progress.json, resume,
  batch 2 == batch 1, shards, list csv, unreadable video, out-of-memory retry, pause when the GPU is shared
- openvid_sample.py (fixed order, prefix property, eligibility), openvid_fetch.py (list order, CRC check, retry, resume,
  no replacement, read-only files, log), topk_video.py, monitor.py, shell dry run
- the shells and RUN.sh with an `env` first on PATH that runs nothing (like /root/.local/bin/env of the H100 base image)
- one output folder = one condition (condition.json); analyze.py statistics and its four commands on made-up runs
- offline run: census of the clips (videos.py as a command), results.py (one json per milestone: criteria, the gate for
  M1-M3, clip numbers that fit the GPU-hour cap, strict json), RUN.sh in an idea folder (dry run, gate, a real M1,
  background start, no second start, kill)
"""
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.autograd.functional import jacobian

from utils_local.check import gpu_guard, monitor
from utils_local.jepa_score import analyze, measure, openvid_fetch, openvid_sample, results, topk_video, videos
from utils_local.jepa_score import vjepa2_score as V
from utils_local.jepa_score import vjepa2_torch as M

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))   # tests/jepa_score → tests → check → utils_local → ROOT
MSD = os.path.join("workdir", "exp_main", "jepa_openvid", "milestones")   # milestone 결과·로그 (shells/others/exp_main/jepa_openvid/_milestone.sh)
REFD = os.path.join("examples", "assets", "jepa_openvid")   # 온라인에서 만든 기준 ref_*.npz
SH_MAP = {"03_monitor.sh": "shells/others/check/monitor.sh", "run_check.sh": "shells/others/check/run_check.sh",
          "run_main.sh": "shells/others/exp_main/jepa_openvid/_run_main.sh", "RUN.sh": "shells/others/exp_main/jepa_openvid/_milestone.sh"}


def sh_path(name):
    """old shells/jepa_score/{online,ADD_offline}/<name> -> its place in this folder"""
    return os.path.join(ROOT, SH_MAP.get(name, "shells/others/exp_main/jepa_openvid/" + name))
torch.set_num_threads(min(4, torch.get_num_threads()))  # tiny models: more threads do not help, and a shared CPU stays free

TINY = dict(patch_size=16, crop_size=32, frames_per_clip=4, tubelet_size=2, hidden_size=48, num_attention_heads=4,
            num_hidden_layers=2, mlp_ratio=2.0)
# what VJEPA2VideoProcessor(crop_size=32).save_pretrained() of transformers 4.57.6 writes (the keys read here)
TINY_PREPROCESSOR = {"crop_size": {"height": 32, "width": 32}, "do_center_crop": True, "do_convert_rgb": None,
                     "do_normalize": True, "do_rescale": True, "do_resize": True, "do_sample_frames": None,
                     "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225], "resample": 2,
                     "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 36},
                     "video_processor_type": "VJEPA2VideoProcessor"}


def tiny_model(**over):
    """Random encoder, drawn as the official class draws it (weights N(0, 0.02), zero bias)."""
    torch.manual_seed(0)
    model = M.VJEPA2(M.make_config(**{**TINY, **over})).eval()
    for m in model.modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv3d)):
            torch.nn.init.trunc_normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def save_tiny(model, d, preprocessor=TINY_PREPROCESSOR):
    """Checkpoint folder in the HF format: config.json, model.safetensors (encoder.* keys), video_preprocessor_config.json."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"architectures": ["VJEPA2Model"], "model_type": "vjepa2", **vars(model.config)}, f, indent=2)
    save_file({f"encoder.{k}": v.contiguous() for k, v in model.encoder.state_dict().items()},
              os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    if preprocessor is not None:
        with open(os.path.join(d, "video_preprocessor_config.json"), "w") as f:
            json.dump(preprocessor, f, indent=2)


def official():
    """The transformers classes, or skip (transformers 4.49 of the offline image does not have them)."""
    try:
        from transformers import VJEPA2Config, VJEPA2Model, VJEPA2VideoProcessor
    except ImportError:
        pytest.skip("this transformers has no VJEPA2Model (4.53 and later have it)")
    return VJEPA2Config, VJEPA2Model, VJEPA2VideoProcessor


def fixed_weights(model):
    """Weights from integer arithmetic: the same bits on every machine and torch version (no random generator)."""
    with torch.no_grad():
        for j, (name, p) in enumerate(sorted(model.encoder.named_parameters())):
            i = torch.arange(p.numel(), dtype=torch.int64)
            v = (((i * 7919 + j * 104729) % 2001) - 1000).double() / 1000.0  # in [-1, 1]
            norm_weight = "norm" in name and name.endswith("weight")
            p.copy_(((1.0 + 0.2 * v) if norm_weight else 0.05 * v).reshape(p.shape).to(p.dtype))
    return model


def write_video(path, n_frames, fps=24, h=48, w=64, seed=0):
    import av

    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    codec = "libx264"
    try:
        av.codec.Codec(codec, "w")
    except Exception:
        codec = "mpeg4"
    with av.open(str(path), "w") as c:
        st = c.add_stream(codec, rate=fps)
        st.width, st.height, st.pix_fmt = w, h, "yuv420p"
        for i in range(n_frames):
            arr = np.roll(base, shift=2 * i, axis=1)
            for p in st.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                c.mux(p)
        for p in st.encode():
            c.mux(p)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("jepa")
    save_tiny(tiny_model(), d / "model")
    (d / "clips").mkdir()
    for i in range(5):
        write_video(d / "clips" / f"v{i}.mp4", n_frames=40 + 4 * i, seed=i)
    return d


def run_measure(setup, out, *extra):
    argv = ["--data_root", str(setup / "clips"), "--model_key", str(setup / "model"), "--out", str(out),
            "--device", "cpu", "--T", "4", "--fps", "4", "--jac_chunk", "8", *extra]
    return measure.main(argv)


def scores(out):
    rows = {}
    for p in sorted(out.glob("scores*.jsonl")):
        for r in measure.read_jsonl(p):
            rows[r["id"]] = r
    return rows


def test_clip_indices_official_rule():
    idx, fstp, short = videos.clip_indices(300, 23.976, 16, fps=4.0)
    assert (fstp, short) == (6, False)  # ceil(23.976) // 4
    ref = np.clip(np.linspace(102, 198, num=16), 102, 197).astype(np.int64)  # video_dataset.py, window start (300-96)//2
    assert idx.tolist() == ref.tolist() and idx[0] == 102 and idx[-1] == 197
    assert videos.clip_indices(300, 23.976, 16, window="start")[0][0] == 0
    assert videos.clip_indices(300, 30.0, 16)[1] == 7 and videos.clip_indices(300, 60.0, 16)[1] == 15
    idx, fstp, short = videos.clip_indices(50, 24.0, 16)  # 50 <= 96: spread over the video, last frame repeated
    ref = np.clip(np.concatenate((np.linspace(0, 50, num=8), np.ones(8) * 50)), 0, 49).astype(np.int64)
    assert short and idx.tolist() == ref.tolist() and idx[-1] == 49
    assert videos.clip_indices(96, 24.0, 16)[2] and not videos.clip_indices(97, 24.0, 16)[2]
    idx, fstp, short = videos.clip_indices(100, 24.0, 8, stride=2)
    assert fstp == 2 and not short and idx[0] == 42 and len(idx) == 8


def test_read_clip_and_preprocess(setup):
    info = videos.probe(str(setup / "clips" / "v0.mp4"))
    assert info["n_frames"] == 40 and abs(info["fps"] - 24) < 1e-6 and (info["height"], info["width"]) == (48, 64)
    frames, meta = videos.read_clip(str(setup / "clips" / "v0.mp4"), T=4, fps=4.0)
    assert frames.shape == (4, 3, 48, 64) and frames.dtype == torch.uint8
    assert meta["fstp"] == 6 and meta["short"] == 0 and meta["frames"] == videos.clip_indices(40, 24.0, 4)[0].tolist()
    again = videos.read_frames(str(setup / "clips" / "v0.mp4"), meta["frames"])
    assert torch.equal(frames, again)
    proc = V.load_processor(str(setup / "model"))
    assert proc.size["shortest_edge"] == 36 and proc.crop_size == {"height": 32, "width": 32}
    x = V.preprocess(proc, frames)
    assert x.shape == (4, 3, 32, 32) and x.dtype == torch.float32
    # the official steps written out: short side 48 -> 36 (bilinear, antialias), center crop 32, /255, mean/std.
    # The resize runs on uint8; the same resize in float differs by at most one level.
    r = F.interpolate(frames.float(), size=[36, 48], mode="bilinear", align_corners=False, antialias=True)[..., 2:34, 8:40]
    back = V.unnormalize(proc, x)
    assert back.dtype == torch.uint8 and (back.float() - r).abs().max() <= 1.0 and (back.float() - r).abs().mean() < 0.5
    m = torch.tensor(proc.image_mean).view(3, 1, 1)
    s = torch.tensor(proc.image_std).view(3, 1, 1)
    assert torch.allclose(x, (back.float() / 255.0 - m) / s, atol=1e-5)
    assert torch.equal(V.preprocess(proc, frames.flip(0))[0], x[3])  # frame by frame, whatever the batch around it
    full = M.VideoPreprocess()
    assert full.size["shortest_edge"] == 292 and full.crop_size["height"] == 256
    tall = full(torch.zeros(2, 3, 640, 360, dtype=torch.uint8))  # portrait: 360 -> 292, 640 -> int(292 * 640 / 360) = 519
    assert tall.shape == (2, 3, 256, 256) and torch.allclose(tall[0, :, 0, 0], -torch.tensor(full.image_mean) / torch.tensor(full.image_std))
    same = M.VideoPreprocess(crop_size=32)(frames[:, :, :36, :36])  # the short side is 36 already: no resize, crop only
    assert torch.equal(V.unnormalize(proc, same), frames[:, :, 2:34, 2:34])
    with pytest.raises(ValueError):
        full(frames.float())
    with pytest.raises(ValueError):
        M.VideoPreprocess(crop_size={"height": 32, "width": 64})(frames)  # wider than the resized frame


BT601, BT709 = (0.299, 0.114), (0.2126, 0.0722)  # (Kr, Kb) of the two YCbCr matrices


def ycbcr_to_rgb(frame, kr_kb, full):
    """The textbook conversion of a decoded yuv420p frame (each chroma sample for its 2x2 pixels) -> float [h, w, 3]."""
    a = frame.to_ndarray().astype(np.float64)  # [h * 3 / 2, w]: the Y rows, then the U plane, then the V plane
    h, w = frame.height, frame.width
    y, u, v = a[:h], a[h:h + h // 4].reshape(h // 2, w // 2), a[h + h // 4:].reshape(h // 2, w // 2)
    cb, cr = (u - 128).repeat(2, 0).repeat(2, 1), (v - 128).repeat(2, 0).repeat(2, 1)
    if not full:
        y, cb, cr = (y - 16) * 255 / 219, cb * 255 / 224, cr * 255 / 224
    kr, kb = kr_kb
    r, b = y + 2 * (1 - kr) * cr, y + 2 * (1 - kb) * cb
    return np.clip(np.stack([r, (y - kr * r - kb * b) / (1 - kr - kb), b], -1), 0, 255)


def test_rgb_follows_the_stream_colour_tags(tmp_path):
    """The frames get the matrix and range their stream is tagged with, with whatever PyAV is installed
    (PyAV 15 by itself converts every stream with BT.601; 17 follows the tags)."""
    import av

    try:
        av.codec.Codec("libx264", "w")
    except Exception:
        pytest.skip("this PyAV has no libx264 to write tagged clips with")
    rng = np.random.default_rng(0)
    pic = rng.integers(0, 256, (4, 4, 3), dtype=np.uint8).repeat(16, 0).repeat(16, 1)  # 4 x 4 flat colour blocks
    inner = np.zeros((64, 64), bool)
    for i in range(4):
        for j in range(4):
            inner[16 * i + 6:16 * i + 10, 16 * j + 6:16 * j + 10] = True  # the middle of every block
    cases = (({}, BT601, False), ({"colorspace": 1}, BT709, False), ({"colorspace": 1, "color_range": 2}, BT709, True),
             ({"color_range": 2}, BT601, True), ({"colorspace": 5}, BT601, False), ({"colorspace": 6}, BT601, False))
    for k, (tags, matrix, full) in enumerate(cases):
        path = str(tmp_path / f"c{k}.mp4")
        with av.open(path, "w") as c:
            st = c.add_stream("libx264", rate=24)
            st.width, st.height, st.pix_fmt = 64, 64, "yuv420p"
            for name, value in tags.items():
                setattr(st.codec_context, name, value)
            for _ in range(3):
                for p in st.encode(av.VideoFrame.from_ndarray(pic, format="rgb24")):
                    c.mux(p)
            for p in st.encode():
                c.mux(p)
        with videos._open(path) as c:
            frame = next(c.decode(video=0))
            if int(frame.colorspace) != tags.get("colorspace", int(frame.colorspace)) or (int(frame.color_range) == 2) != full:
                pytest.skip(f"this PyAV did not write the tags {tags}")
            want = ycbcr_to_rgb(frame, matrix, full)
            other = ycbcr_to_rgb(frame, BT709 if matrix is BT601 else BT601, full)
            assert np.array_equal(videos.to_rgb(frame), videos.read_frames(path, [0])[0].permute(1, 2, 0).numpy())
            got = videos.to_rgb(frame).astype(np.float64)
        assert got.shape == (64, 64, 3) and np.abs(got - want)[inner].max() <= 3, (tags, np.abs(got - want)[inner].max())
        assert np.abs(got - other)[inner].max() >= 10, tags  # the colours are saturated enough to tell the matrices apart


def test_check_command(setup, tmp_path, capsys):
    """vjepa2_torch as a command: a reference written in one environment is compared in another (here the same one)."""
    model, clips = str(setup / "model"), setup / "clips"
    made = ["--model_key", model, "--T", "4", "--height", "48", "--width", "64"]
    assert M.main(made + ["--ref_out", str(tmp_path / "made.npz")]) == 0
    assert M.main(made + ["--ref", str(tmp_path / "made.npz")]) == 0
    out = capsys.readouterr().out
    assert "frames equal, model input max|diff| 0 (must be 0)" in out and "WITHIN" in out and out.rstrip().endswith("[vjepa2_torch] OK")
    video = ["--model_key", model, "--T", "4", "--video", str(clips / "v0.mp4")]
    assert M.main(video + ["--ref_out", str(tmp_path / "v0.npz")]) == 0 and M.main(video + ["--ref", str(tmp_path / "v0.npz")]) == 0
    assert "clip v0.mp4 frames [" in capsys.readouterr().out
    assert M.main(made + ["--ref", str(tmp_path / "v0.npz")]) == 1  # a reference of another clip is not compared
    assert M.main(video[:-1] + [str(clips / "v1.mp4"), "--ref", str(tmp_path / "v0.npz")]) == 1
    assert capsys.readouterr().out.count("--ref was made for another clip: v0.mp4 frames") == 2
    r = dict(np.load(tmp_path / "v0.npz"))  # the same clip decoded to other colours elsewhere: reported and not accepted
    r["x"] = r["x"] + np.float32(0.0175)
    r["frames_sha"] = np.array("0" * 64)
    np.savez(tmp_path / "other.npz", **r)
    assert M.main(video + ["--ref", str(tmp_path / "other.npz")]) == 1
    out = capsys.readouterr().out
    assert "frames DIFFERENT" in out and "OUTSIDE" in out and out.rstrip().endswith("[vjepa2_torch] FAIL")
    # --json_out: the printed numbers as a file (what the offline M0 keeps)
    js = tmp_path / "j" / "check.json"
    assert M.main(made + ["--ref", str(tmp_path / "made.npz"), "--json_out", str(js)]) == 0
    j = json.load(open(js))
    assert j["ok"] is True and j["clip"] == "made-up" and j["device"] == "cpu" and j["finite"] is True and len(j["frames_sha256"]) == 64
    assert j["reference"]["within"] is True and j["reference"]["frames_equal"] is True and j["reference"]["input_max_abs_diff"] == 0.0
    assert j["reference"]["tolerance"] == 1e-3 and (j["official"] is None or j["official"]["same"] is True)
    assert M.main(video + ["--ref", str(tmp_path / "other.npz"), "--ref_tol", "0.1", "--json_out", str(js)]) == 1
    j = json.load(open(js))
    assert j["ok"] is False and j["reference"]["within"] is False and j["reference"]["frames_equal"] is False
    assert abs(j["reference"]["input_max_abs_diff"] - 0.0175) < 1e-6 and j["reference"]["tolerance"] == 0.1 and j["clip"].startswith("v0.mp4 frames")
    assert M.main(made + ["--ref", str(tmp_path / "v0.npz"), "--json_out", str(js)]) == 1
    j = json.load(open(js))
    assert j["ok"] is False and j["reference"] == {"ref": str(tmp_path / "v0.npz"), "error": "made for another clip", "clip": j["reference"]["clip"]}


def test_checkpoint_reading(tmp_path):
    model = tiny_model()
    save_tiny(model, tmp_path / "a", preprocessor=None)
    proc = V.load_processor(str(tmp_path / "a"))  # no preprocessor file: the defaults for the model's crop size
    assert proc.size["shortest_edge"] == 36 and proc.crop_size["height"] == 32 and proc.image_mean == [0.485, 0.456, 0.406]
    loaded = V.load_vjepa2(str(tmp_path / "a"), torch.device("cpu"))
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters()) and loaded.dtype == torch.float32
    x = torch.randn(2, 4, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(loaded.get_vision_features(x), model.get_vision_features(x))
        assert loaded.get_vision_features(x).shape == (2, 2 * 2 * 2, 48)  # (T / tubelet) * (crop / patch)^2 tokens
        one = loaded.get_vision_features(x[:, :1])  # a single frame is repeated to fill one tubelet
        assert one.shape == (2, 4, 48) and torch.equal(one, loaded.get_vision_features(x[:, [0, 0]]))
    assert V.load_vjepa2(str(tmp_path / "a"), torch.device("cpu"), dtype=torch.float64).dtype == torch.float64
    # position of token n: frame n // 4, row (n % 4) // 2, column n % 2 for a 2 x 2 grid
    ids = loaded.encoder.layer[0].attention.get_position_ids(torch.zeros(1, 8, 48))
    assert [t.tolist() for t in ids] == [[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 0, 0, 1, 1], [0, 1, 0, 1, 0, 1, 0, 1]]
    q = torch.randn(1, 4, 8, 12)
    assert torch.equal(M.rotate_queries_or_keys(q, torch.zeros(8)), q)  # position 0 = no rotation

    # the predictor's weights in the file are not read; a missing encoder weight is an error
    state = {f"encoder.{k}": v for k, v in model.encoder.state_dict().items()}
    os.makedirs(tmp_path / "b")
    os.makedirs(tmp_path / "c")
    for name in ("b", "c"):
        with open(tmp_path / name / "config.json", "w") as f:
            json.dump({"model_type": "vjepa2", **TINY, "pred_hidden_size": 24}, f)
    save_file({**state, "predictor.embeddings.mask_tokens": torch.zeros(3, 1, 1, 24)}, str(tmp_path / "b" / "model.safetensors"))
    with torch.no_grad():
        assert torch.equal(V.load_vjepa2(str(tmp_path / "b"), torch.device("cpu")).get_vision_features(x), model.get_vision_features(x))
    del state["encoder.layer.1.mlp.fc2.bias"]
    save_file(state, str(tmp_path / "c" / "model.safetensors"))
    with pytest.raises(RuntimeError, match="fc2.bias"):
        V.load_vjepa2(str(tmp_path / "c"), torch.device("cpu"))
    save_file({"predictor.x": torch.zeros(1)}, str(tmp_path / "c" / "model.safetensors"))
    with pytest.raises(ValueError, match="no encoder"):
        V.load_vjepa2(str(tmp_path / "c"), torch.device("cpu"))
    for bad in ({"model_type": "videomae"}, {"hidden_act": "silu"}, {"hidden_size": 50}):
        with pytest.raises(ValueError):
            M.make_config(**{**TINY, **bad})
    assert vars(M.make_config()) == M.CONFIG_DEFAULTS and M.make_config(mlp_ratio=4, unknown_key=1).mlp_ratio == 4

    # a preprocessor file that asks for a step not written here is refused
    for bad in ({"do_resize": False}, {"do_center_crop": False}, {"do_normalize": False}, {"do_rescale": False},
                {"resample": 3}, {"rescale_factor": 1.0}, {"do_convert_rgb": True}, {"do_pad": True}):
        save_tiny(model, tmp_path / "d", preprocessor={**TINY_PREPROCESSOR, **bad})
        with pytest.raises(ValueError, match=next(iter(bad))):
            V.load_processor(str(tmp_path / "d"))


# output of the official class (transformers 4.57.6, torch 2.5.1, CPU) for fixed_weights + made_up_clip, see the test below
STORED_NORM = 2.991056203842163
STORED_FIRST = [-0.4312288, 0.2165907, 0.6256509, 0.7799087, -0.3851808, -0.0110265, -0.102521, 0.2937959]


def stored_case():
    model = fixed_weights(tiny_model())
    x = M.VideoPreprocess(crop_size=32)(M.made_up_clip(4, 48, 64))
    return model, x


def test_encoder_matches_stored_output_of_official_class():
    # runs everywhere (also where transformers has no VJEPA2Model): the numbers below came from the official class
    model, x = stored_case()
    with torch.no_grad():
        emb = V.embed(model, x[None])[0]
    assert abs(emb.norm().item() - STORED_NORM) < 1e-4 and torch.allclose(emb[:8], torch.tensor(STORED_FIRST), atol=1e-5)


def test_encoder_equals_official_class(tmp_path):
    VJEPA2Config, VJEPA2Model, _ = official()
    pred = dict(pred_hidden_size=24, pred_num_attention_heads=4, pred_num_hidden_layers=1)
    cases = {"tiny": {},                                             # head dim 12 = three rotated parts of 4
             "head16": dict(hidden_size=64),                         # head dim 16: 4 dims stay unrotated
             "no_qkv_bias": dict(qkv_bias=False),
             "tubelet1_patch8": dict(tubelet_size=1, patch_size=8),  # 4 x 4 grid
             "vitl_layer": dict(hidden_size=1024, num_attention_heads=16, num_hidden_layers=1, crop_size=64, mlp_ratio=4.0)}
    for name, over in cases.items():
        torch.manual_seed(1)
        hf = VJEPA2Model(VJEPA2Config(**{**TINY, **over, **pred})).eval()
        hf.save_pretrained(tmp_path / name)
        ours = V.load_vjepa2(str(tmp_path / name), torch.device("cpu"))
        crop = ours.config.crop_size
        with torch.no_grad():
            for T in (1, 2, 4):
                x = torch.randn(2, T, 3, crop, crop)
                assert torch.equal(ours.get_vision_features(x), hf.get_vision_features(x)), (name, T)
        if name != "vitl_layer":  # the score through the official model object is the same number
            x = torch.randn(2, 2, 3, crop, crop)
            a, sv_a = V.jepa_score(ours, x, chunk=16, svd="direct")
            b, sv_b = V.jepa_score(hf, x, chunk=16, svd="direct")
            assert torch.equal(a, b) and torch.equal(sv_a, sv_b), name
    # the stored numbers of the test above are the official class's output
    model, x = stored_case()
    hf = VJEPA2Model(VJEPA2Config(**{**TINY, **pred})).eval()
    hf.encoder.load_state_dict(model.encoder.state_dict(), strict=True)
    with torch.no_grad():
        emb = V.embed(hf, x[None])[0]
    print("official output:", repr(emb.norm().item()), [round(v, 7) for v in emb[:8].tolist()])
    assert abs(emb.norm().item() - STORED_NORM) < 1e-6 and torch.allclose(emb[:8], torch.tensor(STORED_FIRST), atol=1e-6)


def test_preprocess_equals_official_class(tmp_path):
    _, _, VJEPA2VideoProcessor = official()
    VJEPA2VideoProcessor(crop_size=32).save_pretrained(tmp_path / "p")  # what the official class writes is read back
    with open(tmp_path / "p" / "video_preprocessor_config.json") as f:
        written = json.load(f)
    assert {k: written[k] for k in TINY_PREPROCESSOR} == TINY_PREPROCESSOR
    for crop, shapes in ((32, [(4, 48, 64), (2, 64, 48), (3, 36, 36), (2, 24, 30), (2, 300, 500), (1, 37, 36)]),
                         (256, [(2, 360, 640), (2, 1080, 1920), (1, 640, 360), (1, 240, 426)])):
        hf = VJEPA2VideoProcessor(crop_size=crop)
        ours = M.VideoPreprocess(crop_size=crop)
        assert ours.size == dict(hf.size) and ours.crop_size == dict(hf.crop_size) and ours.image_mean == list(hf.image_mean)
        assert ours.image_std == list(hf.image_std) and ours.rescale_factor == hf.rescale_factor
        for T, h, w in shapes:
            frames = M.made_up_clip(T, h, w)
            x = ours(frames)
            here = hf(frames, return_tensors="pt")["pixel_values_videos"][0]
            assert here.dtype == torch.float32 and here.shape == x.shape
            # as installed, torchvision may resize in float on this CPU: then values are one level off at most
            assert (ours.to_uint8(x).int() - ours.to_uint8(here).int()).abs().max() <= 1, (crop, T, h, w)
            with M.torchvision_uint8_resize() as forced:
                assert forced
                assert torch.equal(x, hf(frames, return_tensors="pt")["pixel_values_videos"][0]), (crop, T, h, w)


def test_decode_does_not_hang_with_torchvision_logging(setup):
    # torchvision turns PyAV's log callback on at import; with it, closing a decoder whose frame threads are still
    # working can wait forever (worker wants the GIL to log, main thread holds it). videos._open turns it off.
    code = ("import sys, av, torchvision\n"
            "from utils_local.jepa_score import videos\n"
            "for k in range(60):\n"
            "    for i in range(5):\n"
            "        videos.read_clip(sys.argv[1] + f'/v{i}.mp4', 4, 4.0)\n"
            "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code, str(setup / "clips")], capture_output=True, text=True, timeout=120,
                       cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stdout[-1000:] + r.stderr[-1000:]


def test_transform_order_and_stats():
    assert videos.transform_order(6, "none") == videos.transform_order(6, "hflip") == [0, 1, 2, 3, 4, 5]
    assert videos.transform_order(6, "reverse") == [5, 4, 3, 2, 1, 0] and videos.transform_order(6, "freeze") == [3] * 6
    a, b = videos.transform_order(8, "shuffle", "0:v.mp4"), videos.transform_order(8, "shuffle", "0:v.mp4")
    assert a == b and sorted(a) == list(range(8)) and a not in (list(range(8)), list(range(7, -1, -1)))
    assert videos.transform_order(8, "shuffle", "1:v.mp4") != a  # the seed changes the order
    assert videos.transform_order(2, "shuffle", "k") == [1, 0] and videos.transform_order(1, "reverse") == [0]
    for T in (3, 4):  # short clips: still neither the original nor the reversed order
        for k in range(20):
            o = videos.transform_order(T, "shuffle", f"{k}")
            assert sorted(o) == list(range(T)) and o not in (list(range(T)), list(range(T - 1, -1, -1)))
    fr = torch.arange(4 * 3 * 2 * 5, dtype=torch.uint8).reshape(4, 3, 2, 5)
    out, order = videos.apply_transform(fr, "reverse")
    assert order == [3, 2, 1, 0] and torch.equal(out, fr.flip(0))
    out, order = videos.apply_transform(fr, "hflip")
    assert order == [0, 1, 2, 3] and torch.equal(out, fr.flip(-1))
    out, order = videos.apply_transform(fr, "freeze")
    assert torch.equal(out, fr[2:3].expand(4, -1, -1, -1))
    torch.manual_seed(0)
    noise = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    flat = torch.full((4, 3, 32, 32), 128, dtype=torch.uint8)
    sn, sf = videos.low_level_stats(noise), videos.low_level_stats(flat)
    assert sn["png_bpp"] > 20 > 1 > sf["png_bpp"] > 0 and sf["frame_diff"] == 0 and sn["frame_diff"] > 50
    assert sf["grad_mag"] == 0 and sn["grad_mag"] > 50 and abs(sf["luma"] - 128) < 0.01
    assert videos.low_level_stats(noise[:1])["frame_diff"] == 0  # one frame: no change to measure
    st = videos.low_level_stats(noise[[2] * 4])
    assert st["frame_diff"] == 0 and st["png_bpp"] > 20  # a frozen clip keeps its spatial complexity


def test_measure_transforms(setup, tmp_path):
    base = tmp_path / "none"
    assert run_measure(setup, base, "--limit", "2") == 0
    a = scores(base)
    for kind in ("reverse", "shuffle", "freeze", "hflip"):
        out = tmp_path / kind
        assert run_measure(setup, out, "--limit", "2", "--transform", kind) == 0
        b = scores(out)
        for i in a:
            assert b[i]["transform"] == kind and a[i]["transform"] == "none" and np.isfinite(b[i]["score"])
            want = [a[i]["frames"][k] for k in videos.transform_order(4, kind, f"0:{i}")]
            assert b[i]["frames"] == want
            if kind in ("reverse", "shuffle", "hflip"):  # the same pixels in another order or mirrored
                assert abs(b[i]["png_bpp"] - a[i]["png_bpp"]) < 0.2 and abs(b[i]["luma"] - a[i]["luma"]) < 1e-2
            if kind == "freeze":
                assert b[i]["frame_diff"] == 0 and len(set(b[i]["frames"])) == 1 and a[i]["frame_diff"] > 0
            if kind == "reverse":
                assert abs(b[i]["frame_diff"] - a[i]["frame_diff"]) < 1e-3
            assert abs(b[i]["score"] - a[i]["score"]) > 1e-4  # the model input changed, so does the score
        assert json.load(open(out / "args.json"))["transform"] == kind
    emb = np.load(base / "emb" / "v0.mp4.npy")
    assert emb.shape == (48,) and emb.dtype == np.float32 and abs(float(np.linalg.norm(emb)) - a["v0.mp4"]["emb_norm"]) < 1e-4
    model, proc = V.load_vjepa2(str(setup / "model"), torch.device("cpu")), V.load_processor(str(setup / "model"))
    frames, _ = videos.read_clip(str(setup / "clips" / "v0.mp4"), 4, 4.0)
    with torch.no_grad():
        ref = V.embed(model, V.preprocess(proc, frames)[None])[0].numpy()
    assert np.allclose(emb, ref, atol=1e-5)
    # the sheet of a mirrored run shows what the model saw
    top = tmp_path / "top"
    assert topk_video.main(["--scores_dir", str(tmp_path / "hflip"), "--data_root", str(setup / "clips"), "--model_key",
                            str(setup / "model"), "--out", str(top), "--ns", "1", "--thumb", "16", "--sheet_frames", "2",
                            "--gif", "0"]) == 0
    rec = scores(tmp_path / "hflip")["v0.mp4"]
    seen = topk_video.model_frames(proc, str(setup / "clips"), rec)
    plain = topk_video.model_frames(proc, str(setup / "clips"), {**rec, "transform": "none"})
    d_flip = np.abs(seen.astype(int) - plain[:, :, ::-1].astype(int))  # resize rounding: mirrored up to 1-2 levels
    assert d_flip.max() <= 2 and np.abs(seen.astype(int) - plain.astype(int)).mean() > 20


def test_jacobian_and_score_match_reference():
    model = tiny_model()
    x = torch.randn(3, 2, 3, 32, 32)
    tm = {}
    J = V.batched_jacobian(model, x, chunk=16)
    J_loop = V.batched_jacobian(model, x, chunk=0)
    J_ref = jacobian(lambda z: V.embed(model, z).sum(0), x).flatten(2).permute(1, 0, 2)  # jepa_scoring.py
    assert J.shape == (3, 48, 2 * 3 * 32 * 32)
    assert torch.allclose(J, J_loop, atol=1e-6) and torch.allclose(J, J_ref, atol=1e-6)
    J1 = jacobian(lambda z: V.embed(model, z)[0], x[1:2]).flatten(1)  # single sample == batch row
    assert torch.allclose(J[1], J1, atol=1e-6)
    assert torch.allclose(V.singular_values(J, "direct"), V.singular_values(J, "gram"), rtol=1e-3, atol=1e-4)
    score, sv = V.jepa_score(model, x, chunk=16, svd="direct", info=tm)
    with torch.inference_mode():
        ref = torch.linalg.svdvals(J_ref).clip_(1e-6).log_().sum(1)
    assert torch.allclose(score, ref, atol=1e-4)
    assert tm["svd"] == "direct" and tm["jacobian_s"] > 0 and tm["svd_s"] > 0
    with torch.no_grad():
        assert tm["embedding"].shape == (3, 48) and torch.allclose(tm["embedding"], V.embed(model, x), atol=1e-6)
    score_g, sv_g = V.jepa_score(model, torch.randn(2, 4, 3, 32, 32), chunk=8, svd="gram", store="cpu")
    assert score_g.shape == (2,) and sv_g.shape == (2, 48)
    assert V.jacobian_bytes(model, x) == 3 * 48 * 2 * 3 * 32 * 32 * 4


def test_direct_svd_out_of_memory_falls_back_to_gram(monkeypatch):
    model = tiny_model()
    x = torch.randn(2, 2, 3, 32, 32)
    ref, sv_ref = V.jepa_score(model, x, chunk=16, svd="direct")
    calls = []
    real_j = V.batched_jacobian
    monkeypatch.setattr(V, "batched_jacobian", lambda *a, **k: (calls.append(1), real_j(*a, **k))[1])
    monkeypatch.setattr(torch.linalg, "svdvals", lambda J: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("fake")))
    live = []  # the exception being handled when singular_values is called: the retry must run after the except block,
    real_sv = V.singular_values  # because the traceback of the failed call still holds the GPU copy of J inside it
    monkeypatch.setattr(V, "singular_values", lambda *a, **k: (live.append(sys.exc_info()[0]), real_sv(*a, **k))[1])
    tm = {}
    score, sv = V.jepa_score(model, x, chunk=16, svd="direct", info=tm)
    assert tm["svd"] == "gram" and len(calls) == 1 and live == [None, None]  # no second Jacobian
    assert torch.allclose(sv[:, :-1], sv_ref[:, :-1], rtol=1e-3, atol=1e-5) and torch.allclose(score, ref, atol=1e-3)


def test_final_layernorm_gives_one_zero_singular_value():
    # every token y = LayerNorm(h) satisfies sum_k (y_k - beta_k) / gamma_k = 0, so does the mean token:
    # (1/gamma)^T J = 0 -> exactly one singular value of J is 0 (float32 noise), the one the eps floor catches
    model = tiny_model()
    ln = model.encoder.layernorm
    torch.manual_seed(1)
    with torch.no_grad():
        ln.weight.copy_(torch.rand(48) + 0.5)
        ln.bias.copy_(torch.randn(48))
    x = torch.randn(2, 4, 3, 32, 32)
    J = V.batched_jacobian(model, x, chunk=16).double()  # [2, 48, N]
    w = (1.0 / ln.weight.double())
    w = w / w.norm()
    assert (w @ J).norm(dim=1).max() < 1e-5 * J.norm(dim=(1, 2)).min()
    score, sv = V.jepa_score(model, x, chunk=16, svd="direct")
    assert ((sv < 1e-6).sum(1) == 1).all() and (sv[:, -2] > 1e-3).all()
    _, sv_g = V.jepa_score(model, x, chunk=16, svd="gram")
    assert ((sv_g < 1e-6).sum(1) == 1).all()


def test_measure_timing_resume_batch(setup, tmp_path, capsys):
    out = tmp_path / "b1"
    assert run_measure(setup, out, "--limit", "2") == 0
    assert "[measure] 0 done, 2 to do" in capsys.readouterr().out
    with open(out / "scores.jsonl", "a") as f:
        f.write('{"id": "v9.mp4", "sco')  # interrupted write
    assert run_measure(setup, out) == 0
    assert "[measure] 2 done, 3 to do" in capsys.readouterr().out
    rows = scores(out)
    assert sorted(rows) == [f"v{i}.mp4" for i in range(5)]
    assert all(np.isfinite(r["score"]) and len(r["frames"]) == 4 and r["fstp"] == 6 for r in rows.values())
    with open(out / "timing.csv", newline="") as f:
        trows = list(csv.DictReader(f))
    assert [t["id"] for t in trows] == [f"v{i}.mp4" for i in range(5)]  # one row per video, header once
    assert list(trows[0]) == measure.TIMING_COLS
    for t in trows:
        assert float(t["total_s"]) > 0 and float(t["jacobian_s"]) > 0 and float(t["peak_vram_mib"]) == 0  # cpu
        assert (t["T"], t["n_tokens"], t["batch_size"], t["jac_chunk"], t["height"], t["width"]) == ("4", "8", "1", "8", "48", "64")
    for i in range(5):
        sv = np.load(out / "sv" / f"v{i}.mp4.npy")
        assert sv.shape == (48,) and sv.dtype == np.float32 and abs(float(np.log(np.clip(sv, 1e-6, None)).sum()) - rows[f"v{i}.mp4"]["score"]) < 1e-2
    prog = json.load(open(out / "progress.json"))
    assert (prog["status"], prog["done"], prog["total"], prog["n_nonfinite"]) == ("completed", 5, 5, 0)
    assert run_measure(setup, out) == 0 and "[measure] 5 done, 0 to do" in capsys.readouterr().out

    out2 = tmp_path / "b2"  # batch of 2 gives the same scores
    assert run_measure(setup, out2, "--batch_size", "2") == 0
    a, b = scores(out), scores(out2)
    assert max(abs(a[i]["score"] - b[i]["score"]) for i in a) < 1e-3
    with open(out2 / "timing.csv", newline="") as f:
        assert [t["batch_size"] for t in csv.DictReader(f)] == ["2", "2", "2", "2", "1"]

    out3 = tmp_path / "sh"  # two shards cover the list once, files are per shard
    assert run_measure(setup, out3, "--num_shards", "2", "--shard_id", "0") == 0
    assert sorted(scores(out3)) == ["v0.mp4", "v2.mp4", "v4.mp4"]
    assert run_measure(setup, out3, "--num_shards", "2", "--shard_id", "1") == 0
    c = scores(out3)
    assert sorted(c) == sorted(a) and max(abs(a[i]["score"] - c[i]["score"]) for i in a) < 1e-3
    assert sorted(p.name for p in out3.glob("timing*.csv")) == ["timing_s0of2.csv", "timing_s1of2.csv"]
    assert run_measure(setup, out3) == 0 and "[measure] 5 done, 0 to do" in capsys.readouterr().out  # 1 shard: all done


def test_measure_stop_and_resume(setup, tmp_path, monkeypatch, capsys):
    import signal

    before = signal.getsignal(signal.SIGTERM)
    real = V.jepa_score
    n = []

    def kill_at_second(model, x, **kw):
        n.append(1)
        if len(n) == 2:
            os.kill(os.getpid(), signal.SIGTERM)  # like `kill <pid>` while the 2nd video is being measured
        return real(model, x, **kw)

    monkeypatch.setattr(V, "jepa_score", kill_at_second)
    out = tmp_path / "stop"
    with pytest.raises(SystemExit) as e:
        run_measure(setup, out)
    assert e.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is before  # the handler of the caller is back
    prog = json.load(open(out / "progress.json"))
    assert prog["status"] == "stopped" and 1 <= len(scores(out)) < 5
    monkeypatch.setattr(V, "jepa_score", real)
    assert run_measure(setup, out) == 0
    assert sorted(scores(out)) == [f"v{i}.mp4" for i in range(5)]
    with open(out / "timing.csv", newline="") as f:
        assert sorted(t["id"] for t in csv.DictReader(f)) == [f"v{i}.mp4" for i in range(5)]
    assert json.load(open(out / "progress.json"))["status"] == "completed"
    assert monitor.main(["--runs", str(out)]) == 0


def test_measure_list_and_unreadable(setup, tmp_path, capsys):
    (setup / "clips" / "broken.mp4").write_bytes(b"not a video")
    try:
        lst = tmp_path / "list.csv"
        with open(lst, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "video", "caption"])
            w.writerows([[0, "v3.mp4", "a, b"], [1, "broken.mp4", "x"], [2, "v1.mp4", "y"]])
        out = tmp_path / "lst"
        # 못 읽은 video 가 남으면 성공 (0) 이 아니라 incomplete (3), done 은 유한 score 수만 (2026-11-17 Codex r1)
        assert run_measure(setup, out, "--list", str(lst)) == measure.INCOMPLETE
        rows = scores(out)
        assert list(rows) == ["v3.mp4", "broken.mp4", "v1.mp4"]  # list order
        assert rows["broken.mp4"]["score"] is None and "error" in rows["broken.mp4"]
        prog = json.load(open(out / "progress.json"))
        assert (prog["status"], prog["done"], prog["n_error"], prog["missing"]) == ("incomplete", 2, 1, ["broken.mp4"])
        capsys.readouterr()                                      # score null (못 읽은 video) 은 끝난 것이 아님 → 다시 시도 (2026-11-17)
        assert run_measure(setup, out, "--list", str(lst)) == measure.INCOMPLETE and "2 done, 1 to do" in capsys.readouterr().out
        assert sum(1 for l in open(out / "scores.jsonl") if '"broken.mp4"' in l) == 2
        only = tmp_path / "only.csv"                             # 전부 못 읽어도 completed·0 이 아님
        with open(only, "w", newline="") as f:
            csv.writer(f).writerows([["video"], ["broken.mp4"]])
        assert run_measure(setup, tmp_path / "all_bad", "--list", str(only)) == measure.INCOMPLETE
        prog = json.load(open(tmp_path / "all_bad" / "progress.json"))
        assert (prog["status"], prog["done"], prog["total"]) == ("incomplete", 0, 1)
    finally:
        (setup / "clips" / "broken.mp4").unlink()


def test_oom_retry_and_gpu_yield(setup, tmp_path, monkeypatch, capsys):
    real = V.jepa_score
    calls = []

    def fake(model, x, chunk=8, **kw):
        calls.append(chunk)
        if chunk > 2:
            raise torch.cuda.OutOfMemoryError("fake")
        return real(model, x, chunk=chunk, **kw)

    monkeypatch.setattr(V, "jepa_score", fake)
    out = tmp_path / "oom"
    assert run_measure(setup, out, "--limit", "2") == 0
    assert calls == [8, 4, 2, 2]  # halved until it fits, then kept
    with open(out / "timing.csv", newline="") as f:
        assert [t["jac_chunk"] for t in csv.DictReader(f)] == ["2", "2"]
    monkeypatch.setattr(V, "jepa_score", lambda *a, **k: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("fake")))
    assert run_measure(setup, tmp_path / "oom2", "--limit", "1") == 1
    assert json.load(open(tmp_path / "oom2" / "progress.json"))["status"] == "failed"
    monkeypatch.setattr(V, "jepa_score", real)

    # out of memory because another job took the GPU while a video was being measured: pause (exit 75, the shell waits
    # for the GPU and starts again) instead of halving the chunk down to 1 and failing
    job, attempts = {"there": False}, []

    def contested(model, x, chunk=8, **kw):
        attempts.append(chunk)
        if len(attempts) >= 2:
            job["there"] = True  # nvidia-smi lists the other job from now on
            raise torch.cuda.OutOfMemoryError("fake")
        return real(model, x, chunk=chunk, **kw)

    monkeypatch.setattr(V, "jepa_score", contested)
    monkeypatch.setattr(gpu_guard, "other_compute_pids", lambda *a, **k: [4242] if job["there"] else [])
    out = tmp_path / "contested"
    assert run_measure(setup, out, "--yield_gpu", "1") == measure.PAUSED and attempts == [8, 8]
    prog = json.load(open(out / "progress.json"))
    assert prog["status"] == "paused" and "4242" in prog["message"] and list(scores(out)) == ["v0.mp4"]
    job["there"] = False
    assert run_measure(setup, out, "--yield_gpu", "1", "--limit", "2") == measure.PAUSED and list(scores(out)) == ["v0.mp4"]
    monkeypatch.setattr(V, "jepa_score", real)
    job["there"] = False
    assert run_measure(setup, out, "--yield_gpu", "1", "--limit", "2") == 0 and list(scores(out)) == ["v0.mp4", "v1.mp4"]

    # pause: pretend the device is a GPU that another job is using
    monkeypatch.setattr(gpu_guard, "other_compute_pids", lambda *a, **k: [4242])
    monkeypatch.setattr(torch, "device", lambda name: type("D", (), {"type": "cuda"})())
    out = tmp_path / "yield"
    assert run_measure(setup, out, "--yield_gpu", "1") == measure.PAUSED
    prog = json.load(open(out / "progress.json"))
    assert prog["status"] == "paused" and "4242" in prog["message"] and scores(out) == {}


def test_measure_one_condition_per_folder(setup, tmp_path, capsys):
    out = tmp_path / "c"
    assert run_measure(setup, out, "--limit", "1") == 0
    cond = json.load(open(out / "condition.json"))
    assert cond == {"model": "model", "T": 4, "fps": 4.0, "stride": 0, "window": "center", "transform": "none",
                    "transform_seed": 0, "eps": 1e-06, "preprocess": "rgb=tagged,resize=uint8"}
    capsys.readouterr()
    assert run_measure(setup, out, "--window", "start") == 2  # another condition: nothing is measured into this folder
    assert "holds scores of another condition" in capsys.readouterr().out and "'window': ('center', 'start')" in str(
        measure.check_condition(measure.parse(["--data_root", "x", "--model_key", str(setup / "model"), "--out", str(out),
                                               "--T", "4", "--window", "start"])))
    assert run_measure(setup, out, "--transform", "reverse") == 2 and run_measure(setup, out, "--T", "2") == 2
    assert sorted(scores(out)) == ["v0.mp4"] and json.load(open(out / "condition.json")) == cond
    assert run_measure(setup, out, "--limit", "2", "--jac_chunk", "4", "--batch_size", "2") == 0  # how it is computed may change
    assert sorted(scores(out)) == ["v0.mp4", "v1.mp4"]
    del cond["preprocess"]  # a folder of v1.1 (other colours and resize; it has no such key) is not continued either
    json.dump(cond, open(out / "condition.json", "w"))
    capsys.readouterr()
    assert run_measure(setup, out, "--limit", "3") == 2
    assert "'preprocess': (None, 'rgb=tagged,resize=uint8')" in capsys.readouterr().out and sorted(scores(out)) == ["v0.mp4", "v1.mp4"]


def test_analyze_statistics():
    assert analyze.rankdata([10.0, 30.0, 20.0, 20.0]).tolist() == [1.0, 4.0, 2.5, 2.5]
    x = np.arange(10.0)
    assert abs(analyze.spearman(x, x ** 3) - 1) < 1e-12 and abs(analyze.spearman(x, -x) + 1) < 1e-12
    assert abs(analyze.kendall_tau_b(x, x ** 3) - 1) < 1e-12 and abs(analyze.kendall_tau_b(x, -x) + 1) < 1e-12
    # tau-b with a tie, by hand: a = 1 2 3 4, b = 1 3 2 2 -> concordant 3, discordant 2, one tied pair in b
    assert abs(analyze.kendall_tau_b([1, 2, 3, 4], [1, 3, 2, 2]) - (3 - 2) / np.sqrt(6 * 5)) < 1e-12
    import math
    d = np.arange(1.0, 11.0)  # all positive: W+ = 55, mean 27.5, variance 96.25
    assert abs(analyze.wilcoxon_p(d) - math.erfc((27.5 - 0.5) / math.sqrt(96.25) / math.sqrt(2))) < 1e-12
    assert analyze.wilcoxon_p(d) == analyze.wilcoxon_p(-d) and analyze.wilcoxon_p(d[:9]) is None
    assert analyze.wilcoxon_p(np.concatenate([d, np.zeros(5)])) == analyze.wilcoxon_p(d)  # zeros are dropped
    assert analyze.wilcoxon_p(np.array([1, -1] * 10, dtype=float)) > 0.9
    h = analyze.holm([0.01, 0.04, None, 0.03])
    assert h[2] is None and np.allclose([h[0], h[1], h[3]], [0.03, 0.06, 0.06])
    assert analyze.bootstrap_ci(np.full(20, 3.0), np.median) == [3.0, 3.0]
    lo, hi = analyze.bootstrap_ci(np.r_[np.ones(60), -np.ones(40)], lambda v, axis: (v < 0).mean(axis=axis))
    assert 0.28 < lo < 0.34 and 0.46 < hi < 0.52 and analyze.bootstrap_ci(np.r_[np.ones(60), -np.ones(40)],
                                                                         lambda v, axis: (v < 0).mean(axis=axis)) == [lo, hi]


def make_run(folder, score, transform="none", extra=None, sv=None):
    folder.mkdir(parents=True)
    with open(folder / "scores.jsonl", "w") as f:
        for i, v in enumerate(score):
            rec = {"id": f"c{i:03d}.mp4", "score": float(v), "transform": transform, **{k: float(x[i]) for k, x in (extra or {}).items()}}
            f.write(json.dumps(rec) + "\n")
        f.write(json.dumps({"id": "bad.mp4", "score": None, "error": "x"}) + "\n")
    if sv is not None:
        (folder / "sv").mkdir()
        for i, row in enumerate(sv):
            np.save(folder / "sv" / f"c{i:03d}.mp4.npy", np.asarray(row, dtype=np.float32))
    return str(folder)


def test_analyze_commands(tmp_path, capsys):
    rng = np.random.default_rng(0)
    n = 60
    bpp = rng.uniform(1, 8, n)
    base_score = 100 * bpp + rng.normal(0, 5, n)  # the score follows png_bpp
    stats = {"png_bpp": bpp, "frame_diff": rng.uniform(0, 30, n), "grad_mag": rng.uniform(0, 20, n), "luma": rng.uniform(0, 255, n),
             "emb_norm": rng.uniform(1, 2, n)}
    base = make_run(tmp_path / "T=4_fps=4", base_score, extra=stats)
    runs = {"reverse": base_score - 5 - rng.uniform(0, 1, n), "shuffle": base_score - 20 + rng.normal(0, 30, n),
            "freeze": base_score + 3 + rng.uniform(0, 1, n), "hflip": base_score + rng.normal(0, 0.1, n)}
    variants = [make_run(tmp_path / f"T=4_fps=4_tf={k}", v, transform=k) for k, v in runs.items()]

    assert analyze.main(["pairs", "--base", base, "--variants", *variants]) == 0
    out = capsys.readouterr().out
    assert "[pairs] reverse | 60 | 1.000 [1, 1]" in out and "(control)" in out and "fewer than 10" not in out
    summ = json.load(open(os.path.join(base, "analysis", "pairs_summary.json")))
    t = {v["variant"]: v for v in summ["variants"]}
    assert summ["control"] == "hflip" and summ["n_base"] == 60 and list(t) == ["reverse", "shuffle", "freeze", "hflip"]
    assert t["reverse"]["share_neg"] == 1.0 and t["freeze"]["share_neg"] == 0.0 and 0.5 < t["shuffle"]["share_neg"] < 1.0
    assert -6.1 < t["reverse"]["median_delta"] < -5 and t["reverse"]["median_delta_ci"][0] <= t["reverse"]["median_delta"] <= t["reverse"]["median_delta_ci"][1]
    assert t["reverse"]["wilcoxon_p"] < 1e-9 and t["reverse"]["holm_p"] >= t["reverse"]["wilcoxon_p"]
    assert "holm_p" not in t["hflip"] and t["hflip"]["abs_delta_over_control"] is None and t["reverse"]["abs_delta_over_control"] > 20
    assert t["shuffle"]["holm_p"] <= 1.0 and 0.3 < t["hflip"]["share_neg"] < 0.7
    with open(os.path.join(base, "analysis", "pairs.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60 and list(rows[0]) == ["id", "score_base", "score_reverse", "delta_reverse", "score_shuffle", "delta_shuffle",
                                                   "score_freeze", "delta_freeze", "score_hflip", "delta_hflip"]
    assert abs(float(rows[0]["delta_reverse"]) - (float(rows[0]["score_reverse"]) - float(rows[0]["score_base"]))) < 1e-9
    few = [make_run(tmp_path / f"few_{k}", v[:4], transform=k) for k, v in runs.items()]  # 4 videos: no test, a note
    assert analyze.main(["pairs", "--base", make_run(tmp_path / "few", base_score[:4]), "--variants", *few, "--out", str(tmp_path / "o")]) == 0
    assert "fewer than 10 videos" in capsys.readouterr().out
    assert json.load(open(tmp_path / "o" / "pairs_summary.json"))["variants"][0]["wilcoxon_p"] is None

    near = make_run(tmp_path / "near", base_score + rng.normal(0, 0.5, n))
    flip = make_run(tmp_path / "flip", -base_score)
    assert analyze.main(["reliability", "--a", base, "--b", near]) == 0 and analyze.main(["reliability", "--a", base, "--b", flip]) == 0
    lines = [json.loads(x) for x in open(os.path.join(base, "analysis", "reliability.jsonl"))]
    assert len(lines) == 2 and lines[0]["n"] == 60 and lines[0]["spearman"] > 0.99 and lines[0]["kendall_tau_b"] > 0.95
    assert lines[0]["top10_jaccard"] > 0.7 and lines[0]["max_abs_diff_over_sd"] < 0.02
    assert abs(lines[1]["spearman"] + 1) < 1e-9 and lines[1]["top10_jaccard"] == 0.0 and lines[1]["bottom10_jaccard"] == 0.0
    assert "top 10 % overlap" in capsys.readouterr().out

    sample = tmp_path / "sample.csv"
    with open(sample, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "video", "caption", "aesthetic score", "motion score", "camera motion", "fps"])
        for i in range(n):
            w.writerow([i, f"c{i:03d}.mp4", "a caption, with a comma", f"{rng.uniform(4, 6):.3f}", f"{rng.uniform(0, 20):.3f}",
                        ["static", "pan_left", "zoom_in", "rare"][0 if i % 3 == 0 else 1 if i % 3 == 1 else 2 if i < 58 else 3], "24"])
    assert analyze.main(["nuisance", "--run", base, "--sample_csv", str(sample)]) == 0
    out = capsys.readouterr().out
    assert "sample csv rows matched: 60/60" in out and "[nuisance] png_bpp | 60 | 0.99" in out
    nu = json.load(open(os.path.join(base, "analysis", "nuisance.json")))
    assert nu["cv_r2"]["pixel"]["covariates"] == ["png_bpp", "frame_diff", "grad_mag", "luma"] and nu["cv_r2"]["pixel"]["cv_r2"] > 0.9
    cols = nu["cv_r2"]["pixel+csv"]["covariates"]
    assert "csv:aesthetic score" in cols and "csv:motion score" in cols and "csv:fps" in cols and "csv:caption" not in str(cols)
    assert sum(c.startswith("csv:camera motion=") for c in cols) == 2 and "csv:camera motion=rare" not in cols  # 3 levels - reference
    assert nu["spearman"]["png_bpp"] > 0.99 and abs(nu["spearman"]["csv:motion score"]) < 0.4 and "emb_norm" in nu["spearman"]
    with open(os.path.join(base, "analysis", "nuisance_residual.csv"), newline="") as f:
        res = list(csv.DictReader(f))
    assert len(res) == 60 and abs(sum(float(r["residual"]) for r in res)) < 1e-4  # least squares with an intercept (6 decimals in the file)
    free = make_run(tmp_path / "free", rng.normal(0, 1, n), extra=stats)  # a score that follows nothing
    assert analyze.main(["nuisance", "--run", free]) == 0
    assert json.load(open(os.path.join(free, "analysis", "nuisance.json")))["cv_r2"]["pixel"]["cv_r2"] < 0.2
    assert "pixel+csv" not in capsys.readouterr().out

    sv = np.exp(rng.normal(0, 1, (n, 8)))
    sv[:, 0] = 1e-7  # the structural zero, below eps
    sv[5, 1] = 2e-7  # one video with two values below eps
    sv[7, 0] = 3e-6  # one video whose smallest value is just above eps
    stored = np.log(np.maximum(sv.astype(np.float32).astype(np.float64), 1e-6)).sum(1)
    frun = make_run(tmp_path / "floor", stored, sv=sv)
    assert analyze.main(["floor", "--run", frun]) == 0
    fl = json.load(open(os.path.join(frun, "analysis", "floor.json")))
    assert fl["n"] == 60 and fl["below_eps_histogram"] == {"0": 1, "1": 58, "2": 1} and fl["max_abs_stored_minus_recomputed"] < 1e-9
    assert fl["spearman_full_vs_without_smallest"] > 0.95 and abs(fl["smallest_log_min"] - np.log(1e-6)) < 1e-9
    assert fl["smallest_log_max"] > np.log(1e-6) and "{'0': 1, '1': 58, '2': 1}" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        analyze.main(["floor", "--run", base])  # no sv files there


def test_openvid_sample(tmp_path):
    src = tmp_path / "OpenVid-1M.csv"
    with open(src, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "caption", "aesthetic score", "motion score", "frame", "fps", "seconds"])
        for i in range(200):
            fps = [24.0, 29.97, 60.0][i % 3]
            frames = 60 + 3 * i  # short ones are not eligible
            w.writerow([f"clip_{i:03d}.mp4", f'caption {i}, with "quotes"\nand a newline', 5.0, 3.0, frames, fps, frames / fps])
        w.writerow(["clip_000.mp4", "duplicate", 1, 1, 999, 24.0, 41.6])

    def run(n, seed=0, *extra):
        out = tmp_path / f"s{seed}_{n}{len(extra)}.csv"
        assert openvid_sample.main(["--csv", str(src), "--out", str(out), "--n", str(n), "--seed", str(seed), *extra]) == 0
        with open(out, newline="") as f:
            return list(csv.DictReader(f))

    a, b = run(10), run(30)
    assert [r["video"] for r in b[:10]] == [r["video"] for r in a] and [r["rank"] for r in a] == [str(i) for i in range(10)]
    assert len({r["video"] for r in b}) == 30 and a[0]["caption"].endswith("and a newline")
    assert list(a[0]) == ["rank", "video", "caption", "aesthetic score", "motion score", "frame", "fps", "seconds"]
    for r in b:  # eligibility: frames > 16 * (ceil(fps) // 4)
        assert float(r["frame"]) > 16 * (int(np.ceil(float(r["fps"]))) // 4)
    assert [r["video"] for r in run(10, 1)] != [r["video"] for r in a]
    every = run(500, 0, "--eligible", "0")
    assert len(every) == 200
    keys = [openvid_sample.sample_key(0, r["video"]) for r in every]
    assert keys == sorted(keys)


def test_openvid_fetch(tmp_path, capsys):
    """The sample clips out of the zip members (a stand-in for the HTTP range reader): list order, first n, CRC check, retry,
    nothing replaced, read-only files, resume, the log and the exit code."""
    import types
    import zipfile
    import zlib
    names = [f"clip_{i}.mp4" for i in range(6)]
    blobs = {n: os.urandom(1000 + 37 * i) for i, n in enumerate(names)}
    zpath = tmp_path / "OpenVid_part7.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for n in names[:5]:  # clip_5 is in no zip
            z.writestr(f"OpenVid_part7/{n}", blobs[n])
    index = tmp_path / "zip_index.csv"
    with zipfile.ZipFile(zpath) as z, open(index, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["basename", "zip", "member", "offset", "csize", "method", "usize", "crc"])
        w.writerow(["other.mp4", "OpenVid_part7", "OpenVid_part7/other.mp4", 0, 1, 8, 1, 0])
        for zi in z.infolist():
            w.writerow([os.path.basename(zi.filename), "OpenVid_part7", zi.filename, zi.header_offset, zi.compress_size,
                        zi.compress_type, zi.file_size, zi.CRC])
    (tmp_path / "zip_index.csv.json").write_text(json.dumps({"parts": {"OpenVid_part7": [["OpenVid_part7.zip", zpath.stat().st_size]]}}))
    lst = tmp_path / "sample.csv"
    with open(lst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "video", "caption"])
        for i, n in enumerate(["clip_3.mp4", "clip_0.mp4", "clip_5.mp4", "clip_1.mp4", "clip_4.mp4", "clip_2.mp4"]):
            w.writerow([i, n, "a, \"b\"\nc"])
    calls, flaky = [], {"clip_1.mp4": 2}

    def read(e):  # what the range reader gives: the member's bytes (it checks size and CRC itself; checked here again)
        n = os.path.basename(e["member"])
        calls.append(n)
        if flaky.get(n):
            flaky[n] -= 1
            raise RuntimeError("Range 미지원 또는 오류: HTTP 429")
        with zipfile.ZipFile(zpath) as z:
            data = z.read(e["member"])
        return (data[:-1] + b"x" if n == "clip_4.mp4" else data), len(data) + 30

    out, logs = tmp_path / "clips", tmp_path / "log"
    args = ["--list", str(lst), "--index", str(index), "--out_dir", str(out), "--log_dir", str(logs), "--workers", "2",
            "--pause", "0", "--min_free_gib", "0"]
    assert openvid_fetch.main(args + ["--n", "2"], read=read) == 0  # the first 2 of the list only
    assert sorted(os.listdir(out)) == ["clip_0.mp4", "clip_3.mp4"] and sorted(calls) == ["clip_0.mp4", "clip_3.mp4"]
    assert (out / "clip_3.mp4").read_bytes() == blobs["clip_3.mp4"] and oct((out / "clip_3.mp4").stat().st_mode & 0o777) == "0o444"
    calls.clear()
    (out / "clip_2.mp4.part").write_bytes(b"half")  # left by a stopped run
    (out / "clip_2.mp4.part").chmod(0o444)
    assert openvid_fetch.main(args, read=read) == 1  # clip_5 is not in the index, clip_4 fails the CRC check: no replacement
    assert sorted(calls) == ["clip_1.mp4"] * 3 + ["clip_2.mp4"] + ["clip_4.mp4"] * 4  # 2 retries for clip_1; clip_4 every try
    assert sorted(os.listdir(out)) == ["clip_0.mp4", "clip_1.mp4", "clip_2.mp4", "clip_3.mp4"]  # no .part, no clip_4, nothing else
    for n in ["clip_0.mp4", "clip_1.mp4", "clip_2.mp4", "clip_3.mp4"]:
        assert (out / n).read_bytes() == blobs[n]
    with open(logs / "fetch_log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    st = {}
    for r in rows:
        st.setdefault(r["video"], []).append(r["status"])
    assert st == {"clip_3.mp4": ["downloaded"], "clip_0.mp4": ["downloaded"], "clip_5.mp4": ["failed"], "clip_1.mp4": ["downloaded"],
                  "clip_4.mp4": ["failed"], "clip_2.mp4": ["downloaded"]}
    by = {r["video"]: r for r in rows}
    assert by["clip_1.mp4"]["sha256"] and by["clip_4.mp4"]["error"].startswith("RuntimeError: size or CRC32")
    assert by["clip_5.mp4"]["error"] == "not in the zip index" and by["clip_0.mp4"]["zip"] == "OpenVid_part7"
    summ = json.loads((logs / "fetch_summary.json").read_text())
    assert summ["n_requested"] == 6 and summ["n_there"] == 4 and summ["downloaded_now"] == 2
    assert summ["failed_now"] == ["clip_4.mp4"] and summ["not_in_index"] == ["clip_5.mp4"]
    # again: what is there is skipped (no read), a clip copied in without a log row gets a "present" row with its sha256
    calls.clear()
    (out / "clip_1.mp4").chmod(0o644)
    os.remove(out / "clip_1.mp4")
    with zipfile.ZipFile(zpath) as z:
        (out / "clip_1.mp4").write_bytes(z.read("OpenVid_part7/clip_1.mp4"))
    with open(logs / "fetch_log.csv", newline="") as f:
        keep = [r for r in csv.DictReader(f) if r["video"] != "clip_1.mp4"]
    with open(logs / "fetch_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=openvid_fetch.LOG_COLS)
        w.writeheader()
        w.writerows(keep)
    assert openvid_fetch.main(args + ["--n", "4"], read=read) == 1  # clip_5 (3rd in the list) is still not in the index
    assert calls == []
    with open(logs / "fetch_log.csv", newline="") as f:
        last = list(csv.DictReader(f))[-2:]
    assert [r["status"] for r in last] == ["failed", "present"] and last[1]["video"] == "clip_1.mp4"
    assert last[1]["sha256"] == __import__("hashlib").sha256(blobs["clip_1.mp4"]).hexdigest()
    out_text = capsys.readouterr().out
    assert "[fetch] list 4 clips: there 3, to download 0" in out_text and "run the same command again" in out_text
    # not enough disk space: nothing is read
    assert openvid_fetch.main(args[:-1] + ["1e9"], read=read) == 1 and calls == []
    assert "not enough disk space" in capsys.readouterr().err
    # the real reader goes through utils_local/proxy/openvid_zip.py (Remote with the zip's parts, read_member with the index row)
    seen = {}

    class Remote:
        def __init__(self, paths_sizes, session=None):
            seen["parts"], seen["session"], self.bytes = paths_sizes, session, 123

    def read_member(rem, entry):
        seen["entry"] = entry
        return b"data"

    fake = types.ModuleType("utils_local.proxy.openvid_zip")
    fake.Remote, fake.read_member = Remote, read_member
    pkg = types.ModuleType("utils_local.proxy")
    pkg.openvid_zip = fake
    old = {k: sys.modules.get(k) for k in ("utils_local.proxy", "utils_local.proxy.openvid_zip")}
    sys.modules.update({"utils_local.proxy": pkg, "utils_local.proxy.openvid_zip": fake})
    try:
        r = openvid_fetch.proxy_reader({"OpenVid_part7": [["a_partaa", 5], ["a_partab", 7]]}, new_session=lambda: "session")
        assert r({"zip": "OpenVid_part7", "offset": "72", "csize": "10", "method": "8", "usize": "20", "crc": "99"}) == (b"data", 123)
        assert seen["parts"] == [("a_partaa", 5), ("a_partab", 7)] and seen["entry"] == (72, 10, 8, 20, 99) and seen["session"] == "session"
    finally:
        openvid_fetch._local.__dict__.clear()
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_topk_and_monitor(setup, tmp_path, capsys, monkeypatch):
    out = tmp_path / "run"
    assert run_measure(setup, out) == 0
    top = tmp_path / "run" / "topk"
    argv = ["--scores_dir", str(out), "--data_root", str(setup / "clips"), "--model_key", str(setup / "model"),
            "--out", str(top), "--ns", "2,9", "--thumb", "24", "--sheet_frames", "4"]
    assert topk_video.main(argv) == 0
    assert "top 9: skipped" in capsys.readouterr().out
    names = sorted(os.listdir(top))
    assert names == ["scores_sorted.csv", "top2_major.csv", "top2_major.gif", "top2_major_sheet.png",
                     "top2_minor.csv", "top2_minor.gif", "top2_minor_sheet.png"]
    with open(top / "scores_sorted.csv", newline="") as f:
        allrows = list(csv.DictReader(f))
    sc = [float(r["score"]) for r in allrows]
    assert len(allrows) == 5 and sc == sorted(sc, reverse=True) and float(allrows[0]["total_s"]) > 0
    with open(top / "top2_minor.csv", newline="") as f:
        assert [r["id"] for r in csv.DictReader(f)] == [allrows[-1]["id"], allrows[-2]["id"]]
    from PIL import Image
    sheet = Image.open(top / "top2_major_sheet.png")
    assert sheet.size == (4 * 26 + 2, 2 * (14 + 24 + 2) + 2)
    gif = Image.open(top / "top2_major.gif")
    assert gif.n_frames == 4 and gif.size == (2 * 26 + 2, 26 + 2)

    # what the machine is doing (sessions, processes, GPU users) must not decide the result of this test
    apps = {"v": ""}
    monkeypatch.setattr(monitor, "sh", lambda cmd: apps["v"] if "--query-compute-apps=pid,process_name,used_memory" in cmd
                        else "0, Fake GPU, 0 %, 10 MiB, 24564 MiB" if cmd[0] == "nvidia-smi" else "")
    monkeypatch.setattr(monitor, "WATCHDOG", str(tmp_path / "no_watchdog"))
    assert monitor.main(["--runs", str(tmp_path), "--log_lines", "5"]) == 0
    text = capsys.readouterr().out
    assert "## 1. What is running" in text and "## 3. Result files" in text and "| completed | 5/5 |" in text
    assert "- OK  no flag" in text and "| 0 | 1–1 | 8 |" in text and "| run/" not in text
    assert f"| {out} | completed" not in text and "| run | completed | 5/5 |" in text  # folder name relative to --runs
    apps["v"] = "4242, /home/x/envs/other/bin/python, 8512 MiB"  # another user's job: a warning, not a failure
    assert monitor.main(["--runs", str(tmp_path), "--log_lines", "5"]) == 0
    text = capsys.readouterr().out
    assert "- WARN other compute process(es) on the GPU: 4242, /home/x/envs/other/bin/python, 8512 MiB" in text and "OK  no flag" not in text
    apps["v"] = ""
    with open(out / "scores.jsonl", "a") as f:
        f.write(json.dumps({"id": "nan.mp4", "score": None}) + "\n")
    prog = json.load(open(out / "progress.json"))
    prog.update(status="running", pid=2 ** 22 + 12345)
    json.dump(prog, open(out / "progress.json", "w"))
    assert monitor.main(["--runs", str(out)]) == 1
    text = capsys.readouterr().out
    assert "BAD  1 non-finite score(s)" in text and "is gone but the status is still running" in text
    assert monitor.main(["--compare", str(out), str(out)]) == 0
    assert "max |diff| 0.0000" in capsys.readouterr().out
    merged = tmp_path / "all" / "timing_all.csv"
    assert monitor.main(["--runs", str(tmp_path), "--merge_timing", str(merged)]) == 0
    with open(merged, newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["run"] + measure.TIMING_COLS and len(rows) == 5 and {r["run"] for r in rows} == {"run"}
    assert sorted(r["id"] for r in rows) == [f"v{i}.mp4" for i in range(5)] and float(rows[0]["total_s"]) > 0


def test_gpu_guard_wait_idle(monkeypatch, capsys):
    seq = iter([([5000], [77]), ([200], []), ([300], []), ([100], [])])
    state = {}

    def nxt():
        state["cur"] = next(seq)

    monkeypatch.setattr(gpu_guard, "memory_used_mib", lambda gpu=None: (nxt(), state["cur"][0])[1])
    monkeypatch.setattr(gpu_guard, "compute_pids", lambda gpu=None: state["cur"][1])
    assert gpu_guard.wait_idle(checks=3, interval=0.0) == 0
    assert capsys.readouterr().out.count("[gpu_guard]") == 4
    # quick start: one look is enough while nobody was seen; after one busy look the full count is needed again
    seq = iter([([200], []), ([5000], [77]), ([200], []), ([300], []), ([100], [])])
    assert gpu_guard.wait_idle(checks=3, interval=0.0, quick=1) == 0
    assert capsys.readouterr().out.count("[gpu_guard]") == 1
    assert gpu_guard.wait_idle(checks=3, interval=0.0, quick=1) == 0
    out = capsys.readouterr().out
    assert out.count("[gpu_guard]") == 4 and "idle 0/3" in out and "idle 3/3" in out and "/1" not in out
    monkeypatch.setattr(gpu_guard, "memory_used_mib", lambda gpu=None: [10])
    monkeypatch.setattr(gpu_guard, "compute_pids", lambda gpu=None: [])
    assert gpu_guard.main(["--checks", "2", "--interval", "0", "--quick", "1"]) == 0 and "idle 1/1" in capsys.readouterr().out
    monkeypatch.setattr(gpu_guard, "memory_used_mib", lambda gpu=None: [9000])
    monkeypatch.setattr(gpu_guard, "compute_pids", lambda gpu=None: [1])
    assert gpu_guard.wait_idle(checks=2, interval=0.0, timeout_min=1e-9) == 3
    monkeypatch.setattr(gpu_guard, "compute_pids", lambda gpu=None: [os.getpid(), 9])
    assert gpu_guard.other_compute_pids() == [9]


# /root/.local/bin/env of the H100 base image (uv's PATH setup, first on that image's PATH): it runs nothing and exits 0,
# so `env X=1 bash script.sh` did nothing there and every measure step "passed" (found by the smoke inside the run image)
UV_ENV = """#!/bin/sh
# add binaries to PATH if they aren't added yet
# affix colons on either side of $PATH to simplify matching
case ":${PATH}:" in
    *:"$HOME/.local/bin":*)
        ;;
    *)
        # Prepending path in case a system-installed binary needs to be overridden
        export PATH="$HOME/.local/bin:$PATH"
        ;;
esac
"""


def shadow_env(folder):
    """folder (to go first on PATH) with that `env`."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "env"), "w") as f:
        f.write(UV_ENV)
    os.chmod(os.path.join(folder, "env"), 0o755)
    return str(folder)


def test_shell_dry_run(tmp_path):
    conda = tmp_path / "conda" / "etc" / "profile.d"
    conda.mkdir(parents=True)
    (conda / "conda.sh").write_text("conda() { return 0; }\n")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    os.symlink(sys.executable, bindir / "python")
    # only these variables reach the shells: a Config value exported by whoever starts pytest (IDLE_CHECKS=5 bash run_check.sh)
    # must not change what is tested here
    env = {k: os.environ[k] for k in ("HOME", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    env.update({"CONDA_ROOT": str(tmp_path / "conda"), "DRY_RUN": "1", "PATH": f"{bindir}:{os.environ['PATH']}"})
    shadow_env(bindir)  # every run below has an `env` first on PATH that runs nothing, like the H100 base image
    r = subprocess.run(["bash", "-c", "env X=1 echo ran"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and r.stdout == ""  # (that is what it does)

    def run(name, **kw):
        r = subprocess.run(["bash", sh_path(name)], capture_output=True,
                           text=True, env={**env, **kw}, cwd=str(tmp_path))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        return r.stdout

    out = run("01_measure.sh")
    assert f"ori={os.path.basename(ROOT)}" in out
    assert "-m utils_local.check.gpu_guard --checks 30 --interval 60 --max_used_mib 1024 --timeout_min 0 --quick 0" in out
    assert ("-m utils_local.jepa_score.measure --data_root datasets/openvid/pilot_clips --model_key "
            "ckpt/original_ckpt/vjepa2-vitl-fpc64-256 --out workdir/jepa_score/videos=pilot_clips/vjepa2-vitl-fpc64-256/T=16_fps=4 ") in out
    assert ("--T 16 --fps 4 --stride 0 --window center --transform none --transform_seed 0 --batch_size 1 --jac_chunk 8 "
            "--svd gram") in out and "--yield_gpu 1" in out
    out = run("01_measure.sh", T="4", TRANSFORM="reverse", TAG="x")
    assert "/T=4_fps=4_tf=reverse_x " in out and "--transform reverse " in out
    out = run("01_measure.sh", T="8", TAG="batch2", BATCH="2", LIMIT="2", WAIT_IDLE="0", DATA_NAME="jepa_sample",
              LIST="datasets/openvid/jepa_sample/sample.csv")
    assert "gpu_guard" not in out and "T=8_fps=4_batch2 " in out and "--list datasets/openvid/jepa_sample/sample.csv" in out
    assert "--limit 2" in out and "--batch_size 2" in out and "--data_root datasets/openvid/jepa_sample " in out
    out = run("01_measure.sh", WINDOW="start", STRIDE="3", TRANSFORM="hflip")  # every non-default condition is in the folder name
    assert "/T=16_fps=4_stride=3_win=start_tf=hflip " in out and "--stride 3 --window start --transform hflip" in out
    out = run("01_measure.sh", WINDOW="0")  # inside GNU screen WINDOW is the number of the screen window, not ours
    assert "/T=16_fps=4 " in out and "--window center " in out
    base16 = "workdir/jepa_score/videos=pilot_clips/vjepa2-vitl-fpc64-256/T=16_fps=4"
    out = run("04_analyze.sh", TRANSFORM="reverse", TAG="x")  # pairs: the base is the folder without transform and tag
    assert (f"-m utils_local.jepa_score.analyze pairs --base {base16} --variants {base16}_tf=reverse {base16}_tf=shuffle "
            f"{base16}_tf=freeze {base16}_tf=hflip --control hflip") in out
    out = run("04_analyze.sh", MODE="reliability", A=base16, B=f"{base16}_win=start")
    assert f"analyze reliability --a {base16} --b {base16}_win=start" in out
    out = run("04_analyze.sh", MODE="nuisance", DATA_NAME="jepa_sample", LIST="datasets/openvid/jepa_sample/sample_seed=0.csv")
    assert ("analyze nuisance --run workdir/jepa_score/videos=jepa_sample/vjepa2-vitl-fpc64-256/T=16_fps=4 "
            "--sample_csv datasets/openvid/jepa_sample/sample_seed=0.csv") in out
    out = run("04_analyze.sh", MODE="floor", T="8")
    assert "analyze floor --run workdir/jepa_score/videos=pilot_clips/vjepa2-vitl-fpc64-256/T=8_fps=4 --eps 1e-6" in out
    out = run("02_topk.sh")
    assert "-m utils_local.jepa_score.topk_video --scores_dir workdir/jepa_score/videos=pilot_clips/vjepa2-vitl-fpc64-256/T=16_fps=4 " in out
    out = run("03_monitor.sh")
    assert "-m utils_local.check.monitor --runs workdir/jepa_score" in out and "--merge_timing" not in out
    out = run("00_sample.sh", OPENVID_CSV="datasets/openvid/OpenVid-1M.csv", N="100")
    assert "-m utils_local.jepa_score.openvid_sample --csv datasets/openvid/OpenVid-1M.csv" in out and "--n 100 --seed 0" in out
    out = run("00b_fetch.sh")
    assert ("-m utils_local.jepa_score.openvid_fetch --list datasets/openvid/jepa_sample/sample_seed=0.csv --index "
            "datasets/openvid/zip_index.csv --out_dir datasets/openvid/jepa_sample --n 0 --workers 4 --log_dir "
            "research_log/jepa_openvid/fetch") in out
    assert "--n 100 --workers 8 " in run("00b_fetch.sh", N="100", WORKERS="8")
    out = run("run_check.sh")
    assert out.count("utils_local.jepa_score.measure") == 11 and "pytest" in out and "topk_video" in out
    assert out.count("gpu_guard --checks 30 ") == 11 and out.count("--quick 0") == 1 and out.count("--quick 1") == 10  # full idle wait once
    assert "tests/jepa_score -p no:cacheprovider" in out
    assert "--merge_timing workdir/jepa_score/timing_all.csv" in out and "모든 단계 통과" in out
    for t, tag in (("2", ""), ("4", ""), ("8", ""), ("16", ""), ("8", "_chunk16"), ("4", "_batch2"), ("4", "_tf=reverse"),
                   ("4", "_tf=shuffle"), ("4", "_tf=freeze"), ("4", "_tf=hflip")):
        assert f"/T={t}_fps=4{tag} " in out
    base = "workdir/jepa_score/videos=pilot_clips/vjepa2-vitl-fpc64-256"
    assert out.count("check.monitor --compare") == 5 and f"--compare {base}/T=4_fps=4 {base}/T=4_fps=4_tf=hflip" in out
    assert f"--compare {base}/T=4_fps=4 {base}/T=4_fps=4_batch2" in out and "R002 LIMIT=0 (0 = 전부)" in out

    # offline driver: one shard per GPU, no GPU waiting, the sample list, every step of the plan, analysis at the end
    out = run("_run_main.sh", GPUS="0 1")
    sample = "videos=jepa_sample/vjepa2-vitl-fpc64-256"
    assert out.count("utils_local.jepa_score.measure") == 14 and "gpu_guard" not in out and out.count("--yield_gpu 0") == 14
    assert out.count("--shard_id 0 --num_shards 2") == 7 and out.count("--shard_id 1 --num_shards 2") == 7
    assert out.count("--list datasets/openvid/jepa_sample/sample_seed=0.csv") == 14 and out.count("--limit 0 ") == 2 and out.count("--limit 200 ") == 12
    for tag in ("T=16_fps=4 ", "T=16_fps=4_tf=reverse ", "T=16_fps=4_tf=shuffle ", "T=16_fps=4_tf=freeze ", "T=16_fps=4_tf=hflip ",
                "T=16_fps=4_win=start ", "T=8_fps=4 "):
        assert out.count(f"--out workdir/jepa_score/{sample}/{tag}") == 2, tag
    assert f"analyze pairs --base workdir/jepa_score/{sample}/T=16_fps=4 --variants workdir/jepa_score/{sample}/T=16_fps=4_tf=reverse " in out
    assert f"analyze reliability --a workdir/jepa_score/{sample}/T=16_fps=4 --b workdir/jepa_score/{sample}/T=16_fps=4_win=start" in out
    assert f"analyze reliability --a workdir/jepa_score/{sample}/T=16_fps=4 --b workdir/jepa_score/{sample}/T=8_fps=4" in out
    assert (f"analyze nuisance --run workdir/jepa_score/{sample}/T=16_fps=4 --sample_csv datasets/openvid/jepa_sample/sample_seed=0.csv" in out
            and f"analyze floor --run workdir/jepa_score/{sample}/T=16_fps=4 " in out and "topk_video" in out)
    assert "--merge_timing workdir/jepa_score/timing_all.csv" in out and "[run_main] 모든 단계 통과" in out
    out = run("_run_main.sh", GPUS="3", STEPS="R104 R302", N_MAIN="50", T_MAIN="8", T_ALT="4")
    assert out.count("utils_local.jepa_score.measure") == 2 and "--shard_id 0 --num_shards 1" in out and "analyze" not in out
    assert "/T=8_fps=4 " in out and "--limit 50 " in out and "/T=4_fps=4 " in out and "--limit 200 " in out

    # a given python instead of conda (the offline run image has no conda): PYTHON_BIN, and B_PYTHON for the offline driver only
    py = tmp_path / "py" / "python3"
    py.parent.mkdir()
    os.symlink(sys.executable, py)
    no_conda = str(tmp_path / "no_conda")
    out = run("01_measure.sh", PYTHON_BIN=str(py), CONDA_ROOT=no_conda)
    assert f"+ {py} -m utils_local.check.gpu_guard" in out and f"+ {py} -m utils_local.jepa_score.measure" in out
    out = run("01_measure.sh", PYTHON_BIN="py/python3", CONDA_ROOT=no_conda)  # relative to where the shell was started
    assert f"+ {py} -m utils_local.jepa_score.measure" in out
    out = run("_run_main.sh", GPUS="0", STEPS="R104 R105", B_PYTHON=str(py), CONDA_ROOT=no_conda)
    assert out.count(f"+ {py} -m utils_local.jepa_score.") + out.count(f"+ {py} -m utils_local.check.monitor") == 5 and "[run_main] 모든 단계 통과" in out  # measure, topk, 2 analyze, monitor
    out = run("01_measure.sh", B_PYTHON=str(py))  # the online shells keep the conda env
    assert " -m utils_local.jepa_score.measure" in out and f"+ {py} " not in out
    for kw in ({"PYTHON_BIN": str(tmp_path / "missing" / "python")}, {"CONDA_ROOT": no_conda}):
        r = subprocess.run(["bash", sh_path("01_measure.sh")], capture_output=True,
                           text=True, env={**env, **kw}, cwd=str(tmp_path))
        assert r.returncode == 1 and f"Error: {next(iter(kw))}=" in r.stderr, r.stdout[-500:] + r.stderr[-500:]

    # a failing measure step (here T=16) is recorded and the later steps still run; exit 1 at the end
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "python").write_text('#!/bin/bash\ncase "$*" in *"--T 16 "*) echo "stub fail"; exit 1;; esac\necho "stub ok"; exit 0\n')
    (stub / "python").chmod(0o755)
    conda2 = tmp_path / "conda2" / "etc" / "profile.d"  # like the real `conda activate`: the env's python comes first
    conda2.mkdir(parents=True)
    (conda2 / "conda.sh").write_text(f'conda() {{ export PATH="{stub}:${{PATH}}"; return 0; }}\n')
    work = tmp_path / "ori_vd_9"
    work.mkdir()
    env2 = {**env, "DRY_RUN": "0", "ROOT": str(work), "CONDA_ROOT": str(tmp_path / "conda2")}
    r = subprocess.run(["bash", sh_path("run_check.sh")], capture_output=True, text=True,
                       env=env2, cwd=str(tmp_path))
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-2000:]
    assert "[run_check] 실패 (exit 1): R001 sweep T=16" in r.stdout and "R005 major·minor" in r.stdout
    assert "의 시간 기록이 없어 앞 2 clip 만 잰다" in r.stdout and "R002 LIMIT=2 " in r.stdout  # the stub prints no number
    assert "[run_check] 실패한 단계: R001 sweep T=16, 앞 2 clip (exit 1)" in r.stdout and "ori=ori_vd_9" in r.stdout
    assert sorted(os.listdir(work)) == ["workdir"]  # only logs under workdir of the root that was asked for
    r = subprocess.run(["bash", sh_path("run_check.sh")], capture_output=True, text=True,
                       env={**env2, "SWEEP_T": "2 4"}, cwd=str(tmp_path))
    assert r.returncode == 0 and "모든 단계 통과" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]

    # paused by another GPU job (exit 75): the next start waits the full idle time again, also in a step that began quick
    count = tmp_path / "calls"
    (stub / "python").write_text('#!/bin/bash\ncase "$*" in *jepa_score.measure*) n=$(cat "$CALLS" 2>/dev/null || echo 0); '
                                 'echo $((n + 1)) > "$CALLS"; [[ $n == 0 ]] && exit 75;; esac\nexit 0\n')
    r = subprocess.run(["bash", sh_path("01_measure.sh")], capture_output=True, text=True,
                       env={**env2, "CALLS": str(count), "IDLE_QUICK": "1", "IDLE_CHECKS": "7", "PAUSE_SLEEP": "0"}, cwd=str(tmp_path))
    assert r.returncode == 0 and count.read_text().strip() == "2", r.stdout[-2000:] + r.stderr[-2000:]
    guards = [l for l in r.stdout.splitlines() if "check.gpu_guard" in l]
    assert len(guards) == 2 and "--checks 7 " in guards[0] and guards[0].endswith("--quick 1") and guards[1].endswith("--quick 0")
    assert r.stdout.count("멈춤 (exit 75") == 1


def test_census(tmp_path, capsys):
    """One look at every clip before a measurement: missing, unreadable and short clips, pixel formats, colour tags."""
    d = tmp_path / "data"
    (d / "part0").mkdir(parents=True)
    write_video(d / "part0" / "long.mp4", n_frames=120, seed=1)
    write_video(d / "short.mp4", n_frames=30, seed=2)
    (d / "broken.mp4").write_bytes(b"not a video " * 50)
    lst = tmp_path / "sample.csv"
    with open(lst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "video"])
        for i, n in enumerate(["part0/long.mp4", "short.mp4", "broken.mp4", "gone.mp4"]):
            w.writerow([i, n])
    out = tmp_path / "o" / "census.json"
    assert videos.main(["--data_root", str(d), "--list", str(lst), "--T", "16", "--json_out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "[census] 4 clips in the list: missing 1, unreadable 1, shorter than one window (T=16) 1, more than 8 bits 0" in text
    c = json.load(open(out))
    assert (c["n"], c["n_missing"], c["n_unreadable"], c["n_short"], c["n_ten_bit"]) == (4, 1, 1, 1, 0)
    assert c["missing"] == ["gone.mp4"] and c["unreadable"][0]["id"] == "broken.mp4" and c["short"] == ["short.mp4"]
    assert c["pix_fmt"] == {"yuv420p": 2} and c["size"] == {"64x48": 2} and c["fps"] == {"24.0": 2}
    assert sum(c["colorspace"].values()) == 2 and sum(c["codec"].values()) == 2 and c["T"] == 16
    # T=4: one window is 4 * 6 = 24 native frames, so 30 frames are enough; no list = every video below the folder
    assert videos.main(["--data_root", str(d), "--T", "4", "--verbose", "1"]) == 0
    text = capsys.readouterr().out
    assert "[census] 3 clips in the list: missing 0, unreadable 1, shorter than one window (T=4) 0" in text
    assert "[census] part0/long.mp4 " in text and " 120 frames" in text
    assert videos.main(["--data_root", str(d), "--limit", "1"]) == 0 and "[census] 1 clips in the list" in capsys.readouterr().out
    assert videos.main(["--data_root", str(tmp_path / "nothing_here")]) == 2


def fake_run(folder, score, seconds, clipped=1, errors=0, nonfinite=0, chunk="8"):
    """A run folder as measure.py leaves it (scores.jsonl, timing.csv, progress.json), without measuring."""
    folder.mkdir(parents=True)
    with open(folder / "scores.jsonl", "w") as f:
        for i, v in enumerate(score):
            f.write(json.dumps({"id": f"c{i:03d}.mp4", "score": float(v), "n_clipped": clipped}) + "\n")
        for i in range(errors):
            f.write(json.dumps({"id": f"bad{i}.mp4", "score": None, "error": "cannot decode"}) + "\n")
        for i in range(nonfinite):
            f.write(json.dumps({"id": f"nan{i}.mp4", "score": None}) + "\n")
    with open(folder / "timing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "total_s", "peak_vram_mib", "jac_chunk"])
        for i in range(len(score)):
            w.writerow([f"c{i:03d}.mp4", seconds, 1000.0 + i, chunk])
    with open(folder / "progress.json", "w") as f:
        json.dump({"status": "completed", "total": len(score) + errors + nonfinite}, f)
    return str(folder)


def strict_json(path):
    """Read a json file that must not hold NaN or Infinity (other readers than Python reject them)."""
    def bad(token):
        raise ValueError(f"{token} in {path}")
    with open(path) as f:
        return json.load(f, parse_constant=bad)


def test_results_json(tmp_path, capsys):
    """results.py: the numbers a milestone left -> one json (criteria, the gate for M1-M3, clip numbers that fit the cap)."""
    root = tmp_path / "runs"
    sc = np.array([-900.0, -940.0, -870.0])
    base = fake_run(root / "T=16_fps=4", sc, 100.0)
    alt = fake_run(root / "T=8_fps=4", sc[:2] + 300, 40.0)
    fake_run(root / "T=16_fps=4_chunk32", sc[:2] + np.array([1e-4, -5e-5]), 90.0, chunk="32")
    lst = tmp_path / "sample.csv"
    with open(lst, "w", newline="") as f:
        f.write("rank,video\n" + "".join(f"{i},c{i:03d}.mp4\n" for i in range(1000)))
    parts = tmp_path / "parts"
    parts.mkdir()

    def part(name, obj):
        with open(parts / f"{name}.json", "w") as f:
            json.dump(obj, f)
        return str(parts / f"{name}.json")

    ref = {"frames_equal": True, "input_max_abs_diff": 0.0, "embedding_max_abs_diff": 2e-6, "tolerance": 1e-3, "within": True}
    cpu = part("M0_ref_made_cpu", {"device": "cpu", "reference": ref})
    gpu = part("M0_ref_made_cuda", {"device": "cuda", "reference": {**ref, "embedding_max_abs_diff": 0.03, "tolerance": 0.01, "within": False}})
    cen = part("M0_census", {"n": 1000, "n_missing": 2, "n_unreadable": 3, "n_short": 7, "n_ten_bit": 1})
    out = str(tmp_path / "res" / "M0.json")
    bud = tmp_path / "res" / "budget.json"
    common = ["--out", out, "--runs_root", str(root), "--list", str(lst), "--budget", str(bud)]

    assert results.main(["M0", *common, "--exit_code", "0", "--parts", cpu, cen]) == 0
    r = strict_json(out)
    used = (3 * 100 + 2 * 40 + 2 * 90) / 3600
    total = (1000 * 100 + 4 * 200 * 100 + 200 * (100 + 40)) / 3600
    f = 0.95 * (48 - used) / total
    assert r["status"] == "done" and r["milestone"] == "M0" and r["gate"] == {"pass": True, "failed": []}
    # a reference that was not carried in (here clip0) is shown as not measured and does not close the gate
    assert [c["id"] for c in r["criteria"]] == ["M0_ref_made_cpu", "M0_ref_clip0", "data", "timing", "eps_floor", "finite"]
    assert [c["pass"] for c in r["criteria"]] == [True, None, True, True, True, True] and r["criteria"][2]["value"]["share"] == 0.995
    assert "examples/assets/jepa_openvid/ref_clip0.npz is not here" in r["criteria"][1]["note"] and r["criteria"][1]["value"] is None
    assert r["criteria"][0]["value"]["device"] == "cpu" and r["criteria"][3]["value"]["T_main"]["mean"] == 100.0
    pj, b = r["projected_gpu_hours"], r["budget"]
    assert abs(pj["total"] - total) < 1e-9 and abs(pj["M1"] - 1000 * 100 / 3600) < 1e-9 and (pj["n_main"], pj["n_sub"]) == (1000, 200)
    assert b["fits"] is False and abs(b["scale"] - f) < 1e-12 and (b["n_main"], b["n_sub"]) == (int(1000 * f), int(200 * f)) == (786, 157)
    assert abs(b["used_gpu_hours"] - used) < 1e-12 and b["projected_gpu_hours"] <= 0.95 * (48 - used) and b["cap_gpu_hours"] == 48.0
    assert r["gpu_hours"] == {"all_run_folders": b["used_gpu_hours"], "n_run_folders": 3}
    assert r["design"] == {"n_main": 1000, "n_sub": 200, "T_main": 16, "T_alt": 8, "fps": "4"}  # 0 = all: the length of the list
    assert r["numeric"]["jac_chunk"]["n"] == 2 and abs(r["numeric"]["jac_chunk"]["max_abs_diff"] - 1e-4) < 1e-9
    assert set(r["runs"]) == {"T=16_fps=4", "T=8_fps=4", "T=16_fps=4_chunk32"} and r["runs"]["T=16_fps=4"]["peak_vram_mib_max"] == 1002.0
    assert strict_json(bud) == b and b["made_utc"]  # the file RUN.sh reads for M1-M3
    text = capsys.readouterr().out
    assert "[results] M0: status done (exit code 0); criteria met 5, not met 0, not measured 1" in text
    assert "gate for M1-M3: pass" in text and "scaled by 0.787: n_main 786, n_sub 157" in text and "M0_ref_clip0: not measured" in text

    # M0 again after the main measurement has started (the hours used then hold that measurement): the clip numbers stay
    (tmp_path / "res" / "M2.json").write_text("{}")
    assert results.main(["M0", *common, "--exit_code", "0", "--parts", cpu, cen, "--max_gpu_hours", "10"]) == 0
    r = strict_json(out)
    assert {k: v for k, v in r["budget"].items() if k != "kept"} == b and strict_json(bud) == b and "since M2 started" in r["budget"]["kept"]
    assert "scaled by 0.787: n_main 786, n_sub 157" in capsys.readouterr().out
    os.remove(tmp_path / "res" / "M2.json")
    assert results.main(["M0", *common, "--exit_code", "0", "--parts", cpu, cen, "--max_gpu_hours", "0.1"]) == 0
    r = strict_json(out)  # nothing has started: made again; less than the hours already used = no clip fits
    assert (r["budget"]["n_main"], r["budget"]["n_sub"], r["budget"]["scale"]) == (0, 0, 0.0) and strict_json(bud) == r["budget"]
    assert r["gate"]["pass"] is True and "kept" not in r["budget"]
    capsys.readouterr()

    assert results.main(["M0", *common, "--exit_code", "0", "--parts", cpu, cen, "--max_gpu_hours", "100", "--n_main", "500"]) == 0
    r = strict_json(out)  # a larger cap and 500 clips asked for: the design fits as it is
    assert r["budget"]["fits"] is True and (r["budget"]["n_main"], r["budget"]["n_sub"]) == (500, 200) and r["projected_gpu_hours"]["n_main"] == 500
    assert "-> fits: n_main 500, n_sub 200" in capsys.readouterr().out and r["design"]["n_main"] == 500
    assert (results.clips(0, 150), results.clips(200, 150), results.clips(7, 150), results.clips(0, None), results.clips(7, None)) == (
        150, 150, 7, None, 7)  # a limit never counts more clips than the list has
    assert results.main(["M0", *common, "--exit_code", "0", "--parts", cpu, gpu, cen]) == 0
    r = strict_json(out)  # the GPU output is outside its tolerance: M1-M3 must not start
    assert r["status"] == "done" and r["gate"] == {"pass": False, "failed": ["M0_ref_made_cuda"]}
    assert "gate for M1-M3: NOT passed ['M0_ref_made_cuda']" in capsys.readouterr().out
    assert results.main(["M0", *common, "--exit_code", "1", "--parts", cpu, cen]) == 0
    r = strict_json(out)  # a step of the check failed (exit code): no start either
    assert r["status"] == "failed" and r["gate"] == {"pass": False, "failed": ["exit code"]}
    cen_bad = part("M0_census", {"n": 1000, "n_missing": 20, "n_unreadable": 0, "n_short": 0, "n_ten_bit": 0})
    assert results.main(["M0", "--out", out, "--exit_code", "0", "--runs_root", str(tmp_path / "none"), "--parts", cen_bad]) == 0
    r = strict_json(out)  # nothing measured: no budget; 2 % of the clips missing: the gate stays closed
    assert "budget" not in r and r["gate"]["failed"] == ["data"] and r["gpu_hours"] == {"all_run_folders": 0, "n_run_folders": 0}
    assert {c["id"]: c["pass"] for c in r["criteria"]} == {"M0_ref_made": None, "M0_ref_clip0": None, "data": False, "timing": False,
                                                          "eps_floor": None, "finite": None}
    capsys.readouterr()

    # M1: success rate, eps floor, numeric check against the chunk folder of M0, nuisance (a fit that gave no number = not measured)
    out1 = str(tmp_path / "res" / "M1.json")
    os.makedirs(os.path.join(base, "analysis"))
    with open(os.path.join(base, "analysis", "nuisance.json"), "w") as fh:
        json.dump({"spearman": {"png_bpp": -0.3, "csv:fps": float("nan")}, "cv_r2": {"pixel": {"covariates": ["png_bpp"], "cv_r2": float("nan")}}}, fh)
    args1 = ["M1", "--out", out1, "--exit_code", "0", "--runs_root", str(root), "--n_main", "3"]
    assert results.main(args1) == 0
    r = strict_json(out1)
    c = {x["id"]: x for x in r["criteria"]}
    assert list(c) == ["B1.success_rate", "B1.finite", "B1.eps_floor", "B2.numeric", "B3.cv_r2_pixel", "B3.rho_png_bpp"]
    assert c["B1.success_rate"]["value"] == 1.0 and c["B1.success_rate"]["pass"] is True and c["B1.eps_floor"]["pass"] is True
    assert abs(c["B2.numeric"]["value"] - 1e-4 / np.std(sc, ddof=1)) < 1e-9 and c["B2.numeric"]["pass"] is True
    assert c["B3.cv_r2_pixel"] == {"id": "B3.cv_r2_pixel", "criterion": c["B3.cv_r2_pixel"]["criterion"], "value": None, "pass": None,
                                   "note": "computed, but not a number"}
    assert c["B3.rho_png_bpp"]["pass"] is True and r["analysis"]["nuisance"]["spearman"]["csv:fps"] is None and r["analysis"]["floor"] is None
    assert r["run"]["n_scored"] == 3 and abs(r["run"]["gpu_hours"] - 300 / 3600) < 1e-12 and "gate" not in r
    assert r["design"] == {"n_main": 3, "T_main": 16, "T_alt": 8, "fps": "4"}
    assert "B3.cv_r2_pixel: not measured  value null" in capsys.readouterr().out
    shutil.rmtree(base)
    fake_run(root / "T=16_fps=4", sc, 100.0, clipped=2, errors=1, nonfinite=1)
    assert results.main(args1) == 0
    c = {x["id"]: x for x in strict_json(out1)["criteria"]}
    assert c["B1.success_rate"]["value"] == 0.6 and c["B1.success_rate"]["pass"] is False and c["B1.finite"] == {
        "id": "B1.finite", "criterion": "no non-finite score", "value": 1, "pass": False}
    assert c["B1.eps_floor"]["value"] == 2 and c["B1.eps_floor"]["pass"] is False and c["B3.cv_r2_pixel"]["pass"] is None
    capsys.readouterr()

    # M2: the paired analysis of the variants
    out2 = str(tmp_path / "res" / "M2.json")
    args2 = ["M2", "--out", out2, "--exit_code", "0", "--runs_root", str(root)]
    assert results.main(args2) == 0
    r = strict_json(out2)
    assert [x["pass"] for x in r["criteria"]] == [None] * 4 and r["runs"] == dict.fromkeys(["reverse", "shuffle", "freeze", "hflip"])
    assert r["design"] == {"n_sub": 200, "T_main": 16, "T_alt": 8, "fps": "4"}
    os.makedirs(os.path.join(base, "analysis"), exist_ok=True)
    with open(os.path.join(base, "analysis", "pairs_summary.json"), "w") as fh:
        json.dump({"variants": [{"variant": "reverse", "share_neg": 0.7, "share_neg_ci": [0.62, 0.78], "median_abs_delta": 3.0},
                                {"variant": "shuffle", "share_neg": 0.75, "share_neg_ci": [0.7, 0.8], "median_abs_delta": 0.5},
                                {"variant": "hflip", "share_neg": 0.5, "share_neg_ci": [0.4, 0.6], "median_abs_delta": 1.0}]}, fh)
    fake_run(root / "T=16_fps=4_tf=reverse", sc - 5, 100.0)
    assert results.main(args2) == 0
    r = strict_json(out2)
    assert {x["id"]: x["pass"] for x in r["criteria"]} == {"B4.reverse_share": True, "B4.shuffle_share": False,
                                                          "B4.reverse_over_control": True, "B4.shuffle_over_control": False}
    assert r["runs"]["reverse"]["n_scored"] == 3 and r["runs"]["hflip"] is None and r["gpu_hours"]["n_run_folders"] == 4

    # M3: the newest line of each comparison in reliability.jsonl
    out3 = str(tmp_path / "res" / "M3.json")
    with open(os.path.join(base, "analysis", "reliability.jsonl"), "w") as fh:
        for b_, rho in ((f"{base}_win=start", 0.5), (alt, 0.65), (f"{base}_win=start/", 0.9)):
            fh.write(json.dumps({"a": base, "b": b_, "n": 3, "spearman": rho}) + "\n")
    assert results.main(["M3", "--out", out3, "--exit_code", "0", "--runs_root", str(root)]) == 0
    r = strict_json(out3)
    assert {x["id"]: (x["value"], x["pass"]) for x in r["criteria"]} == {"B2.window": (0.9, True), "B2.T": (0.65, False)}
    assert r["runs"]["T=8"]["n_scored"] == 2 and r["runs"]["window=start"] is None

    # smoke: the pytest summary line
    log = tmp_path / "pytest.txt"
    outs = str(tmp_path / "res" / "smoke.json")
    for text, want in (("...\n23 passed, 2 skipped in 30.12s\n", True), ("F.\n1 failed, 22 passed, 2 skipped in 3.10s\n", False),
                       ("==== 2 errors in 0.52s ====\n", False)):
        log.write_text(text)
        assert results.main(["smoke", "--out", outs, "--exit_code", "0" if want else "1", "--pytest_log", str(log)]) == 0
        r = strict_json(outs)
        assert r["criteria"][0]["pass"] is want and r["status"] == ("done" if want else "failed") and "design" not in r
    assert r["pytest"]["errors"] == 2
    assert results.main(["smoke", "--out", outs, "--exit_code", "1", "--pytest_log", str(tmp_path / "no_log")]) == 0
    assert strict_json(outs)["criteria"][0]["pass"] is None and strict_json(outs)["pytest"] is None
    assert results.strict({"a": [float("inf"), np.float32(1.5), np.int64(3)], "b": (float("nan"),)}) == {"a": [None, 1.5, 3], "b": [None]}


def make_idea(tmp_path, n_clips=4):
    """An aris_ps_v0 idea folder with this code in it, a tiny checkpoint and a few clips where the harness keeps them."""
    idea = tmp_path / "runs" / "run_x" / "ideas" / "idea_01"
    for sub in ("utils_local", "shells"):
        shutil.copytree(os.path.join(ROOT, sub), idea / sub, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    (idea / "RUN.sh").write_text('#!/usr/bin/env bash\nexec bash "$(cd "$(dirname "$0")" && pwd -P)/shells/others/exp_main/jepa_openvid/_milestone.sh" "$@"\n')
    (idea / "ps").mkdir()
    (idea / "ps" / "ckpt_path.py").write_text('import os, sys\nprint(os.path.join(os.environ["PS_HF_CKPT_DIR"], sys.argv[1]))\n')
    save_tiny(tiny_model(), tmp_path / "hf" / "ParkSol" / "ori_vd_jepa" / "ckpt" / "original_ckpt" / "vjepa2-vitl-fpc64-256")
    data = tmp_path / "data" / "openvid_jepa_sample"
    names = [f"part{i % 2}/clip{i:02d}.mp4" for i in range(n_clips)]
    for i, n in enumerate(names):
        os.makedirs(os.path.dirname(data / n), exist_ok=True)
        write_video(data / n, n_frames=100 + 8 * i, seed=i)
    with open(data / "sample_seed=0.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "video", "fps", "frame"])
        for i, n in enumerate(names):
            w.writerow([i, n, 24, 100 + 8 * i])
    env = {k: os.environ[k] for k in ("HOME", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    env.update({"PATH": f"{shadow_env(tmp_path / 'uvbin')}:{os.environ['PATH']}", "B_PYTHON": sys.executable,
                "PS_DATA_ROOT": str(tmp_path / "data"),
                "PS_HF_CKPT_DIR": str(tmp_path / "hf")})
    return idea, env


def test_offline_entry(tmp_path):
    """RUN.sh, the one command the offline loop calls, in an idea folder (smoke and M0 run pytest themselves and are not started here)."""
    idea, env = make_idea(tmp_path)
    py, model = sys.executable, str(tmp_path / "hf" / "ParkSol" / "ori_vd_jepa" / "ckpt" / "original_ckpt" / "vjepa2-vitl-fpc64-256")
    data = str(tmp_path / "data" / "openvid_jepa_sample")

    def run(*args, code=0, **kw):
        r = subprocess.run(["bash", "RUN.sh", *args], capture_output=True, text=True, env={**env, **kw}, cwd=str(idea))
        assert r.returncode == code, f"exit {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
        return r.stdout + r.stderr

    assert "usage: bash RUN.sh" in run(code=1) and "unknown milestone: M9" in run("M9", code=2)
    assert "unknown option: --what" in run("M1", "--what", code=2) and "unknown option: 1x=3" in run("M1", "1x=3", code=2)
    env_no = {k: v for k, v in env.items() if k != "PS_DATA_ROOT"}
    r = subprocess.run(["bash", "RUN.sh", "M0"], capture_output=True, text=True, env=env_no, cwd=str(idea))
    assert r.returncode == 3 and "PS_DATA_ROOT not set" in r.stderr and not (idea / MSD / "results").exists()
    # M1-M3 wait for a passed M0
    assert "no results/M0.json: run `bash RUN.sh M0` first" in run("M1", "--fg", "DEVICE=cpu", code=5)
    (idea / MSD / "results").mkdir(parents=True)
    (idea / MSD / "results" / "M0.json").write_text(json.dumps({"status": "done", "gate": {"pass": False, "failed": ["M0_ref_made_cpu"]}}))
    assert "M0 did not pass (status done, failed checks ['M0_ref_made_cpu'])" in run("M2", code=5)
    assert sorted(os.listdir(idea / MSD / "results")) == ["M0.json"] and not (idea / MSD / "runs.pid").exists() and not (idea / MSD / "logs").exists()

    # dry run: the commands of every milestone, nothing written
    out = run("M0", "DRY_RUN=1", "DEVICE=cpu")
    assert "examples/assets/jepa_openvid/ref_made.npz 없음" in out and "examples/assets/jepa_openvid/ref_clip0.npz 없음" in out and "vjepa2_torch" not in out
    assert f"+ {py} -m utils_local.jepa_score.videos --data_root {data} --list {data}/sample_seed=0.csv --T 16 --json_out workdir/exp_main/jepa_openvid/milestones/results/M0_census.json" in out
    base = "workdir/jepa_score/videos=jepa_sample/vjepa2-vitl-fpc64-256"
    assert out.count("utils_local.jepa_score.measure") == 9 and "gpu_guard" not in out and "tests/jepa_score -p no:cacheprovider" in out
    for tag in ("T=8_fps=4 ", "T=16_fps=4 ", "T=16_fps=4_chunk32 ", "T=8_fps=4_batch2 ", "T=8_fps=4_tf=reverse ", "T=8_fps=4_tf=hflip "):
        assert f"--out {base}/{tag}" in out, tag
    assert f"--compare {base}/T=8_fps=4 {base}/T=8_fps=4_batch2" in out and "--jac_chunk 32 " in out and f"--model_key {model} " in out
    assert "--merge_timing workdir/exp_main/jepa_openvid/milestones/results/timing_all.csv" in out and "--yield_gpu 0" in out and f"--list {data}/sample_seed=0.csv" in out
    (idea / REFD).mkdir(parents=True)
    (idea / REFD / "ref_made.npz").write_bytes(b"")
    (idea / REFD / "ref_clip0.npz").write_bytes(b"")
    out = run("M0", "DRY_RUN=1")  # GPU run: every reference on the CPU and on the GPU (with the wider tolerance)
    ref = f"+ {py} -m utils_local.jepa_score.vjepa2_torch --model_key {model} --device"
    assert f"{ref} cpu --ref examples/assets/jepa_openvid/ref_made.npz --json_out workdir/exp_main/jepa_openvid/milestones/results/M0_ref_made_cpu.json" in out
    assert f"{ref} cuda --ref examples/assets/jepa_openvid/ref_made.npz --ref_tol 1e-2 --json_out workdir/exp_main/jepa_openvid/milestones/results/M0_ref_made_cuda.json" in out
    assert f"{ref} cpu --video {data}/part0/clip00.mp4 --ref examples/assets/jepa_openvid/ref_clip0.npz --json_out workdir/exp_main/jepa_openvid/milestones/results/M0_ref_clip0_cpu.json" in out
    assert out.count("utils_local.jepa_score.vjepa2_torch") == 4 and run("M0", "DRY_RUN=1", "DEVICE=cpu").count("jepa_score.vjepa2_torch") == 2
    out = run("M2", "DRY_RUN=1", "N_SUB=3", "GPUS=0 1")  # the clips the variants are compared with (R104, the first N_SUB) come first
    assert out.count("utils_local.jepa_score.measure") == 10 and out.count("--limit 3 ") == 10 and out.count("--num_shards 2") == 10
    assert "analyze pairs" in out and "--transform shuffle" in out and "N_SUB=3" in out and out.count(f"--out {base}/T=16_fps=4 ") == 2
    assert out.index(f"--out {base}/T=16_fps=4 ") < out.index("--transform reverse")
    out = run("M3", "DRY_RUN=1")
    assert out.count("--limit 200 ") == 3 and "--window start" in out and out.count("analyze reliability") == 2 and "/T=8_fps=4 " in out
    # names that choose the run folder or the clips are not taken from the environment around (TAG, BATCH ...), only as NAME=value
    out = run("M1", "DRY_RUN=1", "N_MAIN=4", TRANSFORM="reverse", TAG="x", NUM_SHARDS="4", WINDOW="0", BATCH="2", SHARD_ID="3")
    assert f"--out {base}/T=16_fps=4 --device" in out and "--window center --transform none " in out and "--batch_size 1 " in out
    assert "--shard_id 0 --num_shards 1 " in out and f"--scores_dir {base}/T=16_fps=4 " in out
    assert "--batch_size 2 " in run("M1", "DRY_RUN=1", "N_MAIN=4", "BATCH=2")
    out = run("M1", "DRY_RUN=1", "N_MAIN=4")  # (with the `env` that runs nothing first on PATH, see make_idea)
    assert out.count("utils_local.jepa_score.measure") == 1 and "topk_video" in out and "analyze nuisance" in out
    assert "analyze floor" in out and "check.monitor" in out and "[run_main] 모든 단계 통과" in out
    pybin = tmp_path / "pybin"  # no B_PYTHON: the python3 of PATH, passed on as an absolute path (the online shells put
    pybin.mkdir()               # /usr/bin first on PATH, so a bare name would become another python there)
    os.symlink(py, pybin / "python3")
    env_nb = {k: v for k, v in env.items() if k != "B_PYTHON"}
    r = subprocess.run(["bash", "RUN.sh", "M1", "DRY_RUN=1", "N_MAIN=4"], capture_output=True, text=True,
                       env={**env_nb, "PATH": f"{pybin}:{env['PATH']}"}, cwd=str(idea))
    assert r.returncode == 0 and f"+ {pybin}/python3 -m utils_local.jepa_score.measure" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    assert "pytest -q utils_local/check/tests/jepa_score" in run("smoke", "DRY_RUN=1")
    assert sorted(os.listdir(idea / MSD / "results")) == ["M0.json"] and not (idea / MSD / "runs.pid").exists() and not (idea / "workdir" / "jepa_score").exists()

    # a passed M0 with clip numbers fitted to the GPU-hour cap: M1 takes them, a number on the command line wins
    (idea / MSD / "results" / "M0.json").write_text(json.dumps({"status": "done", "gate": {"pass": True, "failed": []}}))
    (idea / MSD / "results" / "budget.json").write_text(json.dumps({"n_main": 0, "n_sub": 2}))
    # no clip of M1 fits into the hours left: no start (0 must not be read as "all"), not with --force either
    assert "no clip of M1 fits into the GPU hours that are left (results/budget.json: n_main 0): give N_MAIN=" in run("M1", code=5)
    assert "no clip of M1 fits" in run("M1", "--force", "DRY_RUN=1", code=5) and "--limit 2 " in run("M2", "DRY_RUN=1")
    (idea / MSD / "results" / "budget.json").write_text(json.dumps({"n_main": 3, "n_sub": 0}))
    assert "results/budget.json: n_sub 0): give N_SUB=" in run("M3", code=5) and "--limit 5 " in run("M3", "DRY_RUN=1", "N_SUB=5")
    (idea / MSD / "results" / "budget.json").write_text(json.dumps({"n_main": 3, "n_sub": 2}))
    assert "--limit 4 " in run("M1", "DRY_RUN=1", "N_MAIN=4") and "--limit 0 " in run("M1", "DRY_RUN=1", "N_MAIN=0")
    assert sorted(os.listdir(idea / MSD / "results")) == ["M0.json", "budget.json"]
    out = run("M1", "--fg", "DEVICE=cpu")
    assert "N_MAIN=3 N_SUB=2" in out and "--limit 3 " in out and "[run_main] 모든 단계 통과" in out
    assert "[results] M1: status done (exit code 0)" in out and "[measure] 3/3" in out
    r = strict_json(idea / MSD / "results" / "M1.json")
    assert r["status"] == "done" and r["design"]["n_main"] == 3 and r["run"]["n_scored"] == 3 and r["run"]["n_listed"] == 3
    assert "n_sub" not in r["design"]
    assert [c["id"] for c in r["criteria"]][:3] == ["B1.success_rate", "B1.finite", "B1.eps_floor"] and r["criteria"][0]["pass"] is True
    assert r["gpu_hours"]["all_run_folders"] > 0 and r["run"]["seconds_per_video"]["mean"] > 0
    assert os.path.isfile(idea / MSD / "results" / "M1_topk" / "scores_sorted.csv") and "[results] M1: status done" in (idea / MSD / "logs" / "M1.log").read_text()
    with open(idea / MSD / "results" / "timing_all.csv", newline="") as f:
        assert [row["id"] for row in csv.DictReader(f)] == ["part0/clip00.mp4", "part1/clip01.mp4", "part0/clip02.mp4"]
    assert not (idea / MSD / "runs.pid").exists() and not list(idea.rglob("__pycache__"))  # foreground: no pid line; no cache in the idea folder

    # background: returns at once with the pid, no second start of the same milestone, kill ends everything below it
    out = run("M2", "DEVICE=cpu")
    pid = int(out.split("pid=")[1].split()[0])
    assert out.startswith(f"launched M2  pid={pid}  log=workdir/exp_main/jepa_openvid/milestones/logs/M2.log  results=workdir/exp_main/jepa_openvid/milestones/results/M2.json")
    assert (idea / MSD / "runs.pid").read_text().startswith(f"{pid} M2 20")
    st = json.loads((idea / MSD / "results" / "M2.json").read_text())
    assert st["status"] == "running" and st["pid"] == pid and st["milestone"] == "M2"
    assert f"M2 is already running here (pid {pid})" in run("M2", "DEVICE=cpu", code=4)
    assert f"M2 is already running here (pid {pid}), one milestone at a time" in run("M3", "DEVICE=cpu", code=4)
    assert (idea / MSD / "runs.pid").read_text().count("\n") == 1 and not (idea / MSD / "results" / "M3.json").exists()
    log = idea / MSD / "logs" / "M2.log"

    def wait_for(what, n=600):
        for _ in range(n):
            if what():
                return True
            time.sleep(0.05)
        return False

    def left():  # processes that belong to this idea folder: by command line or by working directory (the measuring python
        found = []  # is started there and names the folder nowhere); the watcher's own "sleep 2" is not counted
        for p in os.listdir("/proc"):
            if p.isdigit():
                try:
                    with open(f"/proc/{p}/cmdline", "rb") as f:
                        cmd = f.read()
                    if not cmd.startswith(b"sleep\0") and (str(idea).encode() in cmd or os.readlink(f"/proc/{p}/cwd").startswith(str(idea))):
                        found.append(p)
                except OSError:
                    pass
        return found

    def gone(p):  # the process has ended (in a container whose first process does not reap, it stays in /proc as a zombie)
        try:
            with open(f"/proc/{p}/stat") as f:
                return f.read().rsplit(") ", 1)[1].split()[0] == "Z"
        except OSError:
            return True

    def work_group():  # process group of the work (run_main.sh) while it runs
        for p in left():
            try:
                with open(f"/proc/{p}/cmdline", "rb") as f:
                    if b"run_main.sh" in f.read():
                        return os.getpgid(int(p))
            except OSError:
                pass
        return None

    assert wait_for(lambda: log.exists() and "R201" in log.read_text())  # the milestone has started its work
    # the work is a process group of its own: one signal to the group ends it, also a child that is being forked at that moment
    # (a list of pids read from /proc misses that child: the measurement then went on after "stopped")
    assert work_group() not in (None, os.getpgid(pid), os.getpgid(0))
    os.kill(pid, signal.SIGTERM)  # sent while the step starts its python
    assert wait_for(lambda: gone(pid))
    st = json.loads((idea / MSD / "results" / "M2.json").read_text())
    assert st["status"] == "stopped" and log.read_text().rstrip().endswith("[RUN] M2 stopped")
    assert wait_for(lambda: left() == [], 10)  # nothing is left behind (only the watcher needs a moment to go)
    time.sleep(0.5)
    assert left() == [] and log.read_text().rstrip().endswith("[RUN] M2 stopped")  # and nothing writes later
    out = run("M2", "DRY_RUN=1")  # after a stop the same command starts again (here only printed), with the fitted number
    assert out.count("--limit 2 ") == 5 and "already running" not in out

    # kill -9 leaves RUN.sh no chance to end what it started: what is below it ends within seconds all the same
    size = len(log.read_text())
    pid = int(run("M2", "DEVICE=cpu").split("pid=")[1].split()[0])
    assert wait_for(lambda: "R201" in log.read_text()[size:])
    assert len(left()) > 1
    os.kill(pid, signal.SIGKILL)
    assert wait_for(lambda: json.loads((idea / MSD / "results" / "M2.json").read_text())["status"] == "stopped" and left() == [])
    text = log.read_text()  # the log of the first start is still there
    assert text.rstrip().endswith("[RUN] M2 stopped (RUN.sh itself was killed)") and text.count("[RUN] M2 20") == 2


# ---------------------------------------------------------------- 2026-11-17 Codex r1 (JS_measure·JS_torch) 고친 것들
def test_measure_source_json(setup, tmp_path, capsys):
    """한 out 폴더 = 한 data_root·한 checkpoint (source.json). 옛 폴더 (source.json 없음) 는 args.json 으로 확인 뒤 이어 감."""
    out = tmp_path / "src"
    assert run_measure(setup, out, "--limit", "1") == 0
    src = json.load(open(out / "source.json"))
    assert set(src) == {"data_root", "model_key", "model_fingerprint"} and src["model_fingerprint"]["model.safetensors"] != "missing"
    assert json.load(open(out / "condition.json")) == measure.condition_of(measure.parse(
        ["--data_root", "x", "--model_key", str(setup / "model"), "--out", "x", "--T", "4"]))  # condition.json 은 그대로
    other = tmp_path / "clips2"
    shutil.copytree(setup / "clips", other)
    argv = ["--model_key", str(setup / "model"), "--out", str(out), "--device", "cpu", "--T", "4", "--limit", "2"]
    capsys.readouterr()
    assert measure.main(["--data_root", str(other)] + argv) == 2           # 다른 data_root: 섞지 않음
    assert "another data_root / checkpoint" in capsys.readouterr().out and sorted(scores(out)) == ["v0.mp4"]
    (out / "source.json").unlink()                                         # 옛 폴더: args.json 의 data_root 와 비교
    assert measure.main(["--data_root", str(other)] + argv) == 2 and not (out / "source.json").exists()
    assert run_measure(setup, out, "--limit", "2") == 0 and json.load(open(out / "source.json")) == src
    m2 = tmp_path / "model2"                                               # 같은 경로, 다른 내용의 checkpoint
    shutil.copytree(setup / "model", m2)
    out2 = tmp_path / "src2"
    assert measure.main(["--data_root", str(setup / "clips"), "--model_key", str(m2), "--out", str(out2), "--device", "cpu",
                         "--T", "4", "--limit", "1"]) == 0
    cfg = json.load(open(m2 / "config.json")); cfg["note"] = "changed"; json.dump(cfg, open(m2 / "config.json", "w"))
    capsys.readouterr()
    assert measure.main(["--data_root", str(setup / "clips"), "--model_key", str(m2), "--out", str(out2), "--device", "cpu",
                         "--T", "4", "--limit", "2"]) == 2
    assert "model_fingerprint" in capsys.readouterr().out


def test_measure_duplicate_ids_and_sv_name_clash(setup, tmp_path, capsys):
    lst = tmp_path / "dup.csv"
    with open(lst, "w", newline="") as f:
        csv.writer(f).writerows([["video"], ["v1.mp4"], ["v0.mp4"], ["v1.mp4"]])
    out = tmp_path / "dup"
    assert run_measure(setup, out, "--list", str(lst)) == 0
    assert "1 id(s) more than once" in capsys.readouterr().out
    assert [json.loads(l)["id"] for l in open(out / "scores.jsonl")] == ["v1.mp4", "v0.mp4"]  # 한 번씩, 처음 자리 순서
    root = tmp_path / "clash"
    (root / "a").mkdir(parents=True)
    write_video(root / "a" / "b.mp4", 30)
    write_video(root / "a__b.mp4", 30, seed=1)
    assert measure.sv_collisions(["a/b.mp4", "a__b.mp4", "c.mp4"]) == {"a__b.mp4.npy": ["a/b.mp4", "a__b.mp4"]}
    capsys.readouterr()
    assert measure.main(["--data_root", str(root), "--model_key", str(setup / "model"), "--out", str(tmp_path / "clash_out"),
                         "--device", "cpu", "--T", "4"]) == 2
    assert "share one sv/ emb/ file" in capsys.readouterr().out and not (tmp_path / "clash_out" / "scores.jsonl").exists()


def test_read_clip_records_frames_it_really_holds(setup, monkeypatch):
    """container 가 실제보다 많은 frame 수를 적었을 때: 채운 frame 은 그것을 채운 frame (decode 된 것 중 원한 마지막) 의 index 로 기록 (pixel 은 그대로)."""
    path = str(setup / "clips" / "v0.mp4")                     # 40 frame
    real = videos.probe(path)
    assert real["n_frames"] == 40
    frames0, meta0 = videos.read_clip(path, 4, 4.0)
    assert meta0["eof_filled"] == 0
    monkeypatch.setattr(videos, "probe", lambda p: {**real, "n_frames": 60})  # 60 이라 적힌 40 frame video
    frames, meta = videos.read_clip(path, 4, 4.0)
    planned = videos.clip_indices(60, real["fps"], 4, 4.0)[0].tolist()
    assert max(planned) > 39 and meta["eof_filled"] == sum(1 for i in planned if i > 39)
    tail = max(i for i in planned if i <= 39)                 # 채우는 frame = decode 된 것 중 원한 마지막 frame
    assert meta["frames"] == [i if i <= 39 else tail for i in planned]
    assert torch.equal(frames, videos.read_frames(path, meta["frames"]))  # 기록한 index 로 다시 읽으면 같은 pixel


def test_probe_counts_decoded_frames_without_stored_count(tmp_path):
    """frame 수를 적지 않은 container (mkv): packet 수가 아니라 decoder 가 내는 frame 수 (flush 포함)."""
    import av
    p = tmp_path / "x.mkv"
    write_video(p, 23)
    with av.open(str(p)) as c:
        stored = int(c.streams.video[0].frames or 0)
    if stored > 0:
        pytest.skip("this PyAV / FFmpeg stores a frame count in mkv")
    assert videos.probe(str(p))["n_frames"] == 23


def test_measure_round2_guards(setup, tmp_path, capsys):
    """2026-11-17 Codex r2: 없는 data_root·빈 목록 = 거부 (exit 2, completed 아님); condition.json·source.json 은 온전한 파일로만 생김;
    가중치 fingerprint 는 파일 전체 (가운데만 바뀌어도 다름); vjepa2_torch --ref 와 --ref_out 이 같은 파일이면 거부."""
    assert measure.main(["--data_root", str(tmp_path / "nowhere"), "--model_key", str(setup / "model"), "--out",
                         str(tmp_path / "o1"), "--device", "cpu", "--T", "4"]) == 2
    assert "is not a folder" in capsys.readouterr().out and not (tmp_path / "o1").exists()
    empty = tmp_path / "empty.csv"
    empty.write_text("video\n")
    assert run_measure(setup, tmp_path / "o2", "--list", str(empty)) == 2 and "no video to measure" in capsys.readouterr().out
    assert not list((tmp_path / "o2").glob("*.tmp")) and json.load(open(tmp_path / "o2" / "condition.json"))
    p = tmp_path / "c.json"
    assert measure.create_json_once(str(p), {"a": 1}) is True and measure.create_json_once(str(p), {"a": 2}) is False
    assert json.load(open(p)) == {"a": 1} and not list(tmp_path.glob("c.json.*.tmp"))
    w = tmp_path / "w.bin"
    w.write_bytes(bytes(5 << 20))
    h0 = measure.file_sha(str(w))
    with open(w, "r+b") as f:
        f.seek(5 << 19); f.write(b"\x01")                      # 가운데 한 byte
    assert measure.file_sha(str(w)) != h0
    made = ["--model_key", str(setup / "model"), "--T", "4", "--height", "48", "--width", "64"]
    ref = tmp_path / "same.npz"
    assert M.main(made + ["--ref_out", str(ref), "--ref", str(ref)]) == 2 and not ref.exists()
    assert "same file" in capsys.readouterr().out
