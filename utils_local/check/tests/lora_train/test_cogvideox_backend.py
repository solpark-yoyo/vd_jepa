"""B16 CogVideoX backend 시험 (CPU, diffusers 의 아주 작은 CogVideoXTransformer3DModel·AutoencoderKLCogVideoX, 가중치 없이).
- 학습 목표가 VideoREPA lora_trainer.compute_loss (scheduler.add_noise·get_velocity·1/(1−ᾱ)) 와 같은지
- 공식 frame 규칙, LoRA 저장 형식 (diffusers CogVideoX loader 로 읽힘, 공개 VideoREPA_5B 와 같은 key 꼴), resume = 끊지 않은 것과 같음
- repa·aprx_vjs 가 backend 로 돎, decode VJP = autograd, Wan 기본값·conf 가 그대로, 다른 backbone data·loss 는 멈춤."""
import csv
import json
import math
import os
import re

import pytest
import torch

from utils_local.lora_train import backbone as BB
from utils_local.lora_train import cogvideox as CG
from utils_local.lora_train import losses as L
from utils_local.lora_train import train as TR
from utils_local.lora_train.losses import repa as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SCHED = {"_class_name": "CogVideoXDDIMScheduler", "beta_end": 0.012, "beta_schedule": "scaled_linear", "beta_start": 0.00085,
         "clip_sample": False, "num_train_timesteps": 1000, "prediction_type": "v_prediction", "rescale_betas_zero_snr": True,
         "set_alpha_to_one": True, "snr_shift_scale": 1.0, "steps_offset": 0, "timestep_spacing": "trailing"}      # CogVideoX-5b scheduler_config
KEY = re.compile(r"^transformer\.transformer_blocks\.\d+\.attn1\.(to_q|to_k|to_v|to_out\.0)\.lora_[AB]\.weight$")


def tiny_tr():
    from diffusers import CogVideoXTransformer3DModel
    torch.manual_seed(321)
    return CogVideoXTransformer3DModel(num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4, num_layers=2,
                                       text_embed_dim=8, time_embed_dim=8, sample_width=8, sample_height=8, sample_frames=9,
                                       max_text_seq_length=5, use_rotary_positional_embeddings=True, patch_size=2)


def tiny_vae():
    from diffusers import AutoencoderKLCogVideoX
    torch.manual_seed(5)
    return AutoencoderKLCogVideoX(block_out_channels=(8, 8, 8, 8), latent_channels=4, layers_per_block=1, norm_num_groups=4).eval()


def sched():
    from diffusers import CogVideoXDPMScheduler
    return CogVideoXDPMScheduler.from_config({k: v for k, v in SCHED.items() if not k.startswith("_")})


# ---------------------------------------------------------------- 공식 식과 같은지
def test_frame_rule_matches_official():
    # F/datasets/utils.py: n ≥ T → range(0, n, n // T)[:T]; n < T → 0..n−1 + 마지막 반복
    assert CG.frame_indices(100, 49) == list(range(0, 100, 2))[:49]
    assert CG.frame_indices(230, 49) == list(range(0, 230, 4))[:49]
    assert CG.frame_indices(5, 9) == [0, 1, 2, 3, 4, 4, 4, 4, 4]
    x = torch.rand(9, 3, 90, 200) * 255
    y = CG.center_crop_resize(x, 32, 48)                        # 90×200 → crop 90×135 (h/w < 2/3) → 32×48
    assert y.shape == (9, 3, 32, 48)
    with pytest.raises(SystemExit):
        CG.check_size(480, 720, 13)                            # 8N+1 아님
    with pytest.raises(SystemExit):
        CG.check_size(472, 720, 49)


def test_objective_matches_videorepa_compute_loss():
    s = sched()
    bk = CG.CogVideoXBackend(TR.parser().parse_args(["--loss", "base", "--ckpt", "c", "--data", "d", "--out", "o", "--backbone", "cogvideox"]))
    bk.ac, bk.n_train = s.alphas_cumprod.float(), 1000
    data = [{"latents": torch.randn(4, 3, 4, 4)} for _ in range(3)]
    b = bk.make_batch(data, 2, 2, 7)
    bk.prepare(b, torch.device("cpu"))
    x0 = b["x0"]
    xt_off = s.add_noise(x0, b["eps"], b["t"])                                      # M:264
    assert torch.allclose(b["xt"], xt_off.float(), atol=1e-5)
    v = torch.randn_like(x0)
    lp = s.get_velocity(v, b["xt"], b["t"])                                          # M:416
    w = (1 / (1 - s.alphas_cumprod[b["t"]])).view(-1, 1, 1, 1, 1)                    # M:418–421
    want = torch.mean((w * (lp - x0) ** 2).reshape(2, -1), dim=1)                     # M:423
    assert torch.allclose(bk.per_sample(v, b), want.float(), rtol=1e-4, atol=1e-5)
    assert torch.allclose(bk.x0hat(b, v), lp.float(), atol=1e-5)
    assert torch.allclose(bk.dx0_dv(b).flatten(), -(1 - s.alphas_cumprod[b["t"]]).sqrt().float())
    # 같은 (seed, step) → 같은 batch (모든 arm 공통)
    b2 = bk.make_batch(data, 2, 2, 7)
    assert b2["idx"] == b["idx"] and torch.equal(b2["eps"], b["eps"]) and torch.equal(b2["t"], b["t"])


def test_decode_vjp_equals_autograd():
    vae = tiny_vae()
    z = torch.randn(1, 4, 3, 4, 4)                   # latent frame 3 → batch 1 개 (cache 근사 없음) → 정확 VJP 와 같아야 함
    idx = [0, 3, 8]
    g = torch.randn(1, len(idx), 3, 32, 32)
    got = CG.decode_vjp(vae, z, g, idx)
    zz = z.clone().requires_grad_(True)
    out = vae.decode(zz).sample
    sel = torch.stack([out[:, :, t] for t in idx], dim=1) * 0.5
    want = torch.autograd.grad((sel * g).sum(), zz)[0]
    assert torch.allclose(got, want, atol=1e-5)
    vae.enable_gradient_checkpointing()                 # VJP 의 VAE checkpointing (메모리만; 값은 같아야 함)
    assert torch.allclose(CG.decode_vjp(vae, z, g, idx), want, atol=1e-5)
    vae.disable_gradient_checkpointing()
    # 두 batch (latent 5 → [0,3) + [3,5)): 첫 batch 의 frame 만 고르면 정확 VJP 와 같음 (cache 는 뒤 batch 로만 감)
    z5 = torch.randn(1, 4, 5, 4, 4)
    got5 = CG.decode_vjp(vae, z5, g, idx)
    zz = z5.clone().requires_grad_(True)
    out = vae.decode(zz).sample
    assert out.shape[2] == 17
    want5 = torch.autograd.grad((torch.stack([out[:, :, t] for t in idx], dim=1) * 0.5 * g).sum(), zz)[0]
    assert torch.allclose(got5, want5, atol=1e-5)


# ---------------------------------------------------------------- 가짜 CogVideoX 로 학습 loop
@pytest.fixture
def cog_data(tmp_path, monkeypatch):
    monkeypatch.setattr(CG, "load_tr", lambda ckpt, dev: tiny_tr())
    d = tmp_path / "data"; d.mkdir()
    stems = ["c0", "c1", "c2"]
    g = torch.Generator().manual_seed(0)
    for s in stems:
        torch.save({"latents": torch.randn(4, 3, 4, 4, generator=g), "prompt_embeds": torch.randn(5, 8, generator=g).bfloat16(),
                    "caption": s, "stem": s, "T": 9, "H": 32, "W": 32}, d / f"{s}.pt")
    json.dump({"stems": stems, "T": 9, "H": 32, "W": 32, "clips": "none.csv", "backbone": "cogvideox"}, open(d / "manifest.json", "w"))
    ck = tmp_path / "ckpt"; (ck / "scheduler").mkdir(parents=True)
    json.dump(SCHED, open(ck / "scheduler" / "scheduler_config.json", "w"))
    return tmp_path, str(d), str(ck)


def _run(ck, data, out, loss, *extra):
    return TR.main(["--loss", loss, "--backbone", "cogvideox", "--ckpt", ck, "--data", data, "--out", out, "--steps", "4", "--batch_size", "2",
                    "--seed", "3", "--rank", "4", "--device", "cpu", *extra])


def _log(out):
    return list(csv.DictReader(open(os.path.join(out, "train_log.csv"))))


def test_cog_train_resume_and_lora_format(cog_data):
    tmp, data, ck = cog_data
    a, b = str(tmp / "full"), str(tmp / "cut")
    assert _run(ck, data, a, "base") == 0
    _run(ck, data, b, "base", "--stop_after", "2")
    assert not os.path.exists(os.path.join(b, CG.LORA_NAME)) and len(_log(b)) == 2
    _run(ck, data, b, "base", "--stop_after", "2")
    from safetensors.torch import load_file
    x, y = load_file(os.path.join(a, CG.LORA_NAME)), load_file(os.path.join(b, CG.LORA_NAME))
    assert x.keys() == y.keys() and all(torch.allclose(x[k], y[k], atol=1e-6) for k in x)
    assert [r["step"] for r in _log(b)] == ["1", "2", "3", "4"] and _log(a) and all(float(r["base"]) > 0 for r in _log(a))
    assert all(KEY.match(k) for k in x) and len(x) == 2 * 4 * 2                        # 2 block × 4 module × A·B
    assert any(float(v.abs().max()) > 0 for k, v in x.items() if "lora_B" in k)         # 학습이 B (0 시작) 를 움직임
    meta = json.load(open(os.path.join(a, CG.LORA_NAME + ".json")))
    assert meta["rank"] == 4 and meta["lora_alpha"] == 2.0 and meta["conf"]["backbone"] == "cogvideox"
    assert _run(ck, data, b, "base") == 0                                                # 끝난 것은 건너뜀
    with pytest.raises(SystemExit):
        _run(ck, data, b, "base", "--lora_alpha", "4")                                  # 설정이 다르면 멈춤
    # 공식 loader (diffusers CogVideoXPipeline.lora_state_dict → transformer.load_lora_adapter) 로 읽으면 같은 출력 변화
    from diffusers import CogVideoXPipeline
    sd = CogVideoXPipeline.lora_state_dict(a, weight_name=CG.LORA_NAME)
    sd = sd[0] if isinstance(sd, tuple) else sd
    t1 = tiny_tr(); t1.load_lora_adapter(sd, prefix="transformer", adapter_name="x")
    t1.set_adapters(["x"], weights=[meta["lora_alpha"] / meta["rank"]])                 # vrepa_gen: fuse_lora(lora_scale = alpha / r)
    t2 = tiny_tr(); bk = CG.CogVideoXBackend(TR.parser().parse_args(["--loss", "base", "--ckpt", ck, "--data", data, "--out", a,
                                                                      "--backbone", "cogvideox", "--rank", "4"]))
    bk.inject(t2, 4); bk.load_lora_state(t2, {k[len("transformer."):]: v for k, v in x.items()})
    h = torch.randn(1, 3, 4, 4, 4); c = torch.randn(1, 5, 8); t = torch.tensor([500])
    rot = CG.rotary(t1.config, 3, 4, 4, "cpu")
    with torch.no_grad():
        o1 = t1(hidden_states=h, encoder_hidden_states=c, timestep=t, image_rotary_emb=rot, return_dict=False)[0]
        o2 = t2(hidden_states=h, encoder_hidden_states=c, timestep=t, image_rotary_emb=rot, return_dict=False)[0]
    assert torch.allclose(o1, o2, atol=1e-5)


def test_public_videorepa_lora_same_key_form():
    p = os.path.join(ROOT, "ckpt/original_ckpt/baselines/videorepa/released/VideoREPA_5B", CG.LORA_NAME)
    if not os.path.exists(p):
        pytest.skip("공개 VideoREPA_5B LoRA 없음")
    from safetensors import safe_open
    with safe_open(p, "pt") as f:
        keys = list(f.keys())
        a = f.get_slice(next(k for k in keys if k.endswith("lora_A.weight"))).get_shape()
    assert keys and all(KEY.match(k) for k in keys) and len(keys) == 42 * 4 * 2 and a[0] == 128


def test_cog_repa_and_aprx_vjs_run(cog_data, monkeypatch):
    tmp, data, ck = cog_data
    feats = tmp / "teach"; feats.mkdir()
    ta = TR.parser().parse_args(["--loss", "repa", "--ckpt", ck, "--data", data, "--out", "x", "--backbone", "cogvideox"])
    tid = json.loads(json.dumps(TR.path_id(TR.teacher_ckpt(ta))))
    # 32×32×9, latent 3×4×4 → token 3×2×2, ds 1 → student 2·2·2·2 = 16 (teacher 입력 32×32 ← teacher_size px 16)
    assert R.teacher_size(32, 32, 1, px=16) == (32, 32) and R.teacher_size(480, 720, 3, px=16) == (160, 240)
    for s in ("c0", "c1", "c2"):
        torch.save(torch.randn(16, 16).half(), feats / f"{s}.pt")
    json.dump({s: R.teacher_fp("VideoMAEv2", tid, None, 9, 32, 32, 1, CG.TEACHER_PREP) for s in ("c0", "c1", "c2")}, open(feats / "manifest.json", "w"))
    o = str(tmp / "repa")
    assert _run(ck, data, o, "repa", "--repa_layer", "1", "--repa_ds", "1", "--repa_projector_dim", "8", "--teacher_cache", str(feats)) == 0
    lg = _log(o)
    assert all(float(r["aux"]) >= 0 for r in lg) and len(lg) == 4
    conf = json.load(open(os.path.join(o, "conf.json")))
    assert conf["repa_layer"] == 1 and conf["backbone"] == "cogvideox"
    # 기본값: cogvideox 18·3, wan 13·1
    assert (L.get("repa")(ta).layer, L.get("repa")(ta).ds) == (18, 3)
    tw = TR.parser().parse_args(["--loss", "repa", "--ckpt", ck, "--data", data, "--out", "x"])
    assert (L.get("repa")(tw).layer, L.get("repa")(tw).ds) == (13, 1)
    # aprx_vjs: VAE·V-JEPA 를 작은 가짜로
    from utils_local.jepa_reward import jepa_grad as JG
    monkeypatch.setattr(CG.CogVideoXBackend, "load_vae", lambda self, ckpt, dev: tiny_vae())
    monkeypatch.setattr(JG, "load_vjepa2", lambda path, dev: None)

    def fake_rsvd(vj, xj, k, p, q, gen):
        S = xj.float().pow(2).mean(dim=tuple(range(1, xj.dim())))
        return S, 2 * xj / xj[0].numel(), None
    monkeypatch.setattr(JG, "rsvd_topk_grad", fake_rsvd)
    monkeypatch.setattr(JG, "preprocess_diff", lambda fr: fr * 2 - 1)
    o = str(tmp / "vjs")
    assert _run(ck, data, o, "aprx_vjs_loss", "--jepa_T", "4", "--jepa_stride", "2", "--offload_transformer", "0") == 0
    lg = _log(o)
    assert all(float(r["gnorm_aux"]) > 0 for r in lg)
    assert json.load(open(os.path.join(o, "conf.json")))["decode"] == "cogvideox_framebatch_notiling_vjp"


def test_backbone_mismatch_and_unsupported_loss_stop(cog_data, tmp_path):
    tmp, data, ck = cog_data
    with pytest.raises(SystemExit):
        _run(ck, data, str(tmp / "m"), "pgml_trans_loss")                       # motion loss 는 Wan 전용
    with pytest.raises(SystemExit):                                              # cogvideox data 를 Wan 으로
        TR.main(["--loss", "base", "--ckpt", ck, "--data", data, "--out", str(tmp / "w"), "--device", "cpu"])
    wd = tmp / "wdata"; wd.mkdir()
    json.dump({"stems": ["a"], "T": 9, "H": 32, "W": 32, "clips": "x"}, open(wd / "manifest.json", "w"))
    with pytest.raises(SystemExit):                                              # Wan data 를 cogvideox 로
        _run(ck, str(wd), str(tmp / "c"), "base")
    with pytest.raises(SystemExit):                                              # Wan 에 --lora_alpha
        TR.main(["--loss", "base", "--ckpt", ck, "--data", str(wd), "--out", str(tmp / "w2"), "--lora_alpha", "8", "--device", "cpu"])


def test_wan_defaults_unchanged():
    a = TR.parser().parse_args(["--loss", "base", "--ckpt", "c", "--data", "d", "--out", "o"])
    assert a.backbone == "wan" and a.grad_ckpt == 1 and a.lora_alpha is None
    bk = BB.get("wan")(a)
    assert bk.conf() == {} and bk.lora_name == "lora.safetensors" and bk.token_px == 32
    c = TR.make_conf(a, L.get("base")(a), ["s"], 5.0, None, bk.conf())
    assert set(c) == {"loss", "steps", "batch_size", "lr", "rank", "seed", "ckpt", "data", "shift"}
    # Wan prepare = 옛 train.py 의 식
    b = TR.make_batch([{"latents": torch.randn(48, 2, 4, 4)}], 0, 1, 0, 5.0)
    bk.prepare(b, torch.device("cpu"))
    s5 = b["sig"].view(-1, 1, 1, 1, 1)
    assert torch.equal(b["xt"], (1 - s5) * b["x0"] + s5 * b["eps"]) and torch.equal(b["target"], b["eps"] - b["x0"])
    assert b["ts"].shape == (1, 2 * 2 * 2) and torch.equal(b["ts"][0, 0], b["sig"][0] * 1000)


def test_cog_optimizer_official_and_wan_unchanged(cog_data):
    # WarmupDecayLR (deepspeed, log warmup): k=0 → 0, k=1 → g(0)=0, k=2 → log2/logW, k=W+1 → 1, 끝 (k=N+1) → 0
    W, N, lr = 100, 300, 1e-4
    assert CG.warmup_decay_lr(0, lr, W, N) == 0.0 and CG.warmup_decay_lr(1, lr, W, N) == 0.0
    assert abs(CG.warmup_decay_lr(2, lr, W, N) - lr * math.log(2) / math.log(100)) < 1e-15
    assert abs(CG.warmup_decay_lr(W + 1, lr, W, N) - lr) < 1e-15 and CG.warmup_decay_lr(N + 1, lr, W, N) == 0.0
    assert abs(CG.warmup_decay_lr(W + 1 + 100, lr, W, N) - lr * (N - W - 100) / (N - W)) < 1e-15
    tmp, data, ck = cog_data
    a = TR.parser().parse_args(["--loss", "base", "--backbone", "cogvideox", "--ckpt", ck, "--data", data, "--out", "o", "--steps", "300"])
    bk = CG.CogVideoXBackend(a)
    opt = bk.make_optimizer([torch.nn.Parameter(torch.zeros(2))])
    g = opt.param_groups[0]
    assert g["betas"] == (0.9, 0.999) and g["weight_decay"] == 1e-4 and g["eps"] == 1e-8      # 실제 공식 DeepSpeed 동작 (β 는 전달 안 됨)
    a2 = TR.parser().parse_args(["--loss", "base", "--backbone", "cogvideox", "--ckpt", ck, "--data", data, "--out", "o", "--cog_beta2", "0.95"])
    assert CG.CogVideoXBackend(a2).make_optimizer([torch.nn.Parameter(torch.zeros(2))]).param_groups[0]["betas"] == (0.9, 0.95)
    assert bk.set_lr(opt, 150) == opt.param_groups[0]["lr"] == CG.warmup_decay_lr(150, 1e-4, 100, 300)
    assert bk.conf()["optim"]["warmup"] == 100 and bk.conf()["optim"]["total"] == 300
    # 같은 명령 다른 optimizer → resume 거부; 학습 log 에 lr 기록
    o = str(tmp / "opt")
    assert _run(ck, data, o, "base", "--stop_after", "2") == 0
    assert all("lr=" in r["aux_extra"] for r in _log(o))
    with pytest.raises(SystemExit):
        _run(ck, data, o, "base", "--cog_optim", "same_as_wan")
    with pytest.raises(SystemExit):
        _run(ck, data, o, "base", "--warmup_steps", "10")
    with pytest.raises(SystemExit):
        _run(ck, data, o, "base", "--cog_beta2", "0.95")
    with pytest.raises(SystemExit):                                        # videorepa optimizer 는 3 step 이상
        _run(ck, data, str(tmp / "two"), "base", "--steps", "2")
    # Wan: 옛 AdamW (wd 0, 기본 β) 그대로, set_lr 없음
    w = BB.get("wan")(TR.parser().parse_args(["--loss", "base", "--ckpt", "c", "--data", "d", "--out", "o"]))
    ow = w.make_optimizer([torch.nn.Parameter(torch.zeros(2))])
    assert ow.param_groups[0]["weight_decay"] == 0.0 and ow.param_groups[0]["betas"] == (0.9, 0.999) and w.set_lr(ow, 5) is None


def test_gen_lora_rank_alpha(tmp_path):
    f = tmp_path / CG.LORA_NAME; f.write_bytes(b"x")
    with pytest.raises(SystemExit):
        CG.lora_rank_alpha(str(f), None, None)                                   # json 없음 + 인자 없음
    assert CG.lora_rank_alpha(str(f), 128, 64) == (128, 64)                       # 공개 VideoREPA_5B
    json.dump({"rank": 16, "lora_alpha": 8.0}, open(str(f) + ".json", "w"))
    assert CG.lora_rank_alpha(str(f), None, None) == (16, 8.0)
    with pytest.raises(SystemExit):
        CG.lora_rank_alpha(str(f), 32, None)
    from utils_local.jepa_reward import gen as G
    with pytest.raises(SystemExit):                                               # Wan 에 --lora_alpha
        G.main(["--ckpt", "c", "--prompts", "p", "--out", str(tmp_path / "o"), "--lora_alpha", "2"])
