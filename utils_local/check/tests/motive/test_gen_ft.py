"""[motive] gen_ft CPU 시험: 가짜 diffusers 로 transformer 바꿔 끼우기 · gen_conf 의 FT 지문 · --num_gpus worker 경로 · 끝나면 원래대로."""
import json
import os
import sys
import types

import numpy as np
import pytest
import torch

from utils_local.common import multi_gpu as MG
from utils_local.jepa_reward import gen as G
from utils_local.jepa_reward import wan as WAN
from utils_local.motive import gen_ft as GF


class FakePipe:
    def __init__(self, transformer):
        self.transformer = transformer; self.placed = None; self._execution_device = "cpu"

    def enable_model_cpu_offload(self, device="cuda"):
        self.placed = ("offload", self.transformer)

    def to(self, device):
        self.placed = ("to", self.transformer); return self

    def encode_prompt(self, p, do_classifier_free_guidance=False, max_sequence_length=512, device=None):
        return torch.ones(1, 4, 8), None

    def __call__(self, prompt, height, width, num_frames, callback_on_step_end=None, **kw):
        B, F = len(prompt), (num_frames - 1) // 4 + 1
        callback_on_step_end(self, 0, 0, {"latents": torch.zeros(B, 48, F, height // 16, width // 16)})
        return types.SimpleNamespace(frames=np.zeros((B, num_frames, height, width, 3), np.float32))


class FakeWanPipeline:
    calls = []

    @classmethod
    def from_pretrained(cls, ckpt, vae=None, torch_dtype=None, local_files_only=True, transformer=None):
        cls.calls.append(transformer)
        return FakePipe(transformer if transformer is not None else "BASE")


@pytest.fixture(autouse=True)
def _sha_cache_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("GEN_FT_SHA_CACHE", str(tmp_path / "_sha_cache"))


@pytest.fixture
def fake_diffusers(monkeypatch):
    m = types.ModuleType("diffusers")
    FakeWanPipeline.calls = []
    m.WanPipeline = FakeWanPipeline
    m.AutoencoderKLWan = types.SimpleNamespace(from_pretrained=lambda *a, **k: "VAE")
    monkeypatch.setitem(sys.modules, "diffusers", m)
    return m


def make_tr(path, val=b"w1"):
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, "config.json"), "w").write('{"_class_name": "WanTransformer3DModel"}')
    open(os.path.join(path, "diffusion_pytorch_model.safetensors"), "wb").write(val)
    return str(path)


def test_split_argv():
    t, rest = GF.split_argv(["--ckpt", "c", "--transformer=/x/tr", "--H", "16"])
    assert t == "/x/tr" and rest == ["--ckpt", "c", "--H", "16"]
    with pytest.raises(SystemExit):
        GF.split_argv(["--ckpt", "c"])


def test_patched_swaps_and_restores(tmp_path, fake_diffusers):
    tdir = make_tr(tmp_path / "tr")
    orig = (WAN.load_pipeline, G.gen_conf, MG.run_on_gpus, FakeWanPipeline.__dict__["from_pretrained"])
    sentinel = object()
    with GF.patched(tdir, loader=lambda p: sentinel) as fp:
        assert fp == GF.full_fp(tdir)
        pipe = WAN.load_pipeline(str(tmp_path / "ck"), None, 16, cpu_offload=True)
        assert pipe.transformer is sentinel and pipe.placed == ("offload", sentinel)     # offload 는 바꿔 끼운 것에
        pipe = WAN.load_pipeline(str(tmp_path / "ck"), None, 16, cpu_offload=False)
        assert pipe.placed == ("to", sentinel)
        a = types.SimpleNamespace(ckpt=str(tmp_path / "ck"), lora="", rank=16, H=16, W=16, T=5, nfe=2, guidance=5.0, fps=16, backbone="wan")
        c = G.gen_conf(a)
        assert c[GF.FP_KEY] == fp and c["ckpt_fp"] == orig[1](a)["ckpt_fp"]
        with pytest.raises(SystemExit):
            G.gen_conf(types.SimpleNamespace(**dict(vars(a), backbone="cogvideox")))
    assert (WAN.load_pipeline, G.gen_conf, MG.run_on_gpus, FakeWanPipeline.__dict__["from_pretrained"]) == orig
    assert FakeWanPipeline.from_pretrained("x").transformer == "BASE"                  # 밖에서는 원래 class


def test_run_on_gpus_reroutes_workers(tmp_path, monkeypatch):
    tdir = make_tr(tmp_path / "tr"); seen = {}

    def rec(module, argv, n, log_dir, **kw):
        seen.update(module=module, argv=list(argv), n=n); return 0
    monkeypatch.setattr(MG, "run_on_gpus", rec)
    with GF.patched(tdir, loader=lambda p: None):
        MG.run_on_gpus(GF.GEN_MODULE, ["--ckpt", "c", "--num_gpus", "2"], 2, str(tmp_path))
    assert seen["module"] == GF.SELF_MODULE and seen["argv"][-2:] == ["--transformer", tdir]
    with GF.patched(tdir, loader=lambda p: None):                                       # 다른 module 은 그대로
        MG.run_on_gpus("utils_local.x", ["--a"], 2, str(tmp_path))
    assert seen["module"] == "utils_local.x" and seen["argv"] == ["--a"]


def test_main_end_to_end_conf_and_resume_guard(tmp_path, fake_diffusers, monkeypatch):
    monkeypatch.setattr(WAN, "write_mp4", lambda p, frames, fps: open(p, "wb").write(b"mp4"))
    ck = tmp_path / "ck"; ck.mkdir()
    pr = tmp_path / "p.txt"; pr.write_text("a ball rolls\n")
    t1, t2 = make_tr(tmp_path / "tr1", b"w1"), make_tr(tmp_path / "tr2", b"w2")
    out = str(tmp_path / "out")
    base = ["--ckpt", str(ck), "--prompts", str(pr), "--out", out, "--n_seeds", "1", "--H", "32", "--W", "32", "--T", "5", "--nfe", "2", "--cpu_offload", "0"]
    loaded = []
    assert GF.main(base + ["--transformer", t1], loader=lambda p: loaded.append(p) or f"TR:{p}") == 0
    assert loaded == [t1] and FakeWanPipeline.calls == [f"TR:{t1}"]
    conf = json.load(open(os.path.join(out, "gen_conf.json")))
    assert conf[GF.FP_KEY] == GF.full_fp(t1)
    assert os.path.exists(os.path.join(out, "videos", "p00_s0.mp4"))
    assert GF.main(base + ["--transformer", t1], loader=lambda p: loaded.append(p)) == 0     # 이어 하기: 다 끝남 → 읽지 않음
    assert loaded == [t1]
    with pytest.raises(SystemExit):                                                    # 다른 FT ckpt → 옛 영상 재사용 금지
        GF.main(base + ["--transformer", t2], loader=lambda p: None)
    with pytest.raises(SystemExit):                                                    # 같은 폴더를 gen.py (FT 없음) 로 → 멈춤
        G.main(base)


def test_main_requires_config(tmp_path):
    with pytest.raises(SystemExit):
        GF.main(["--transformer", str(tmp_path / "none"), "--ckpt", "c"])


def test_adopt_legacy_forbidden(tmp_path):
    tdir = make_tr(tmp_path / "tr")
    for bad in (["--adopt_legacy", "1"], ["--adopt_legacy=1"]):
        with pytest.raises(SystemExit, match="adopt_legacy"):
            GF.main(["--transformer", tdir, "--ckpt", "c"] + bad)
    assert GF.split_argv(["--transformer", tdir, "--adopt_legacy", "0", "--H", "8"])[1] == ["--H", "8"]


def test_full_fp_sees_middle_bytes_and_caches(tmp_path, monkeypatch):
    d = tmp_path / "tr"; d.mkdir()
    (d / "config.json").write_text("{}")
    w = d / "diffusion_pytorch_model.safetensors"
    data = bytearray(b"a" * (3 << 20)); w.write_bytes(bytes(data))
    f1 = GF.full_fp(str(d))
    assert os.path.isfile(GF.cache_path(str(d))) and not [x for x in os.listdir(d) if x.startswith(".")]   # cache 는 입력 폴더 밖
    assert GF.full_fp(str(d)) == f1
    data[len(data) // 2] = ord("b"); w.write_bytes(bytes(data))                # 가운데 1 byte (앞뒤 1 MiB 밖)
    import os as _os
    st = _os.stat(w); _os.utime(w, ns=(st.st_atime_ns, st.st_mtime_ns + 10))
    assert WAN.file_fp(str(w)) == WAN.file_fp(str(w))                            # (참고) 앞뒤만 보는 옛 지문
    f2 = GF.full_fp(str(d))
    assert f2 != f1
    calls = []
    from utils_local.motive import common as C
    monkeypatch.setattr(C, "content_sha", lambda p: calls.append(p) or "x")
    assert GF.full_fp(str(d)) == f2 and calls == []                             # 크기·mtime 이 같으면 cache 로 (다시 읽지 않음)
