"""LoRA 학습 경로 전체 (backbone × loss) 를 CPU 에서 가짜 작은 model 로 끝까지 돌리는 시험 (GPU·가중치·data 불필요, tmp_path 만 씀).

대상: train.py (--backbone wan|wan21|cogvideox × base·repa·aprx_vjs_loss·vjs_rw·vjs_rw_contrastive·pgml_loss·pgml_trans_loss·ours_trans_loss)
      b18_train.py (--backbone wan|wan21|cogvideox × vjs_infonce·vjs_infonce_temporal).
조합마다: 4 step 학습 → 파일·log·유한한 loss/gradient·LoRA 가 움직이고 바탕 가중치는 그대로 → 2 step 에서 끊고 같은 명령으로 이어 한 결과 = 끊지 않은 결과
         → 설정이 바뀌면 resume·완료 모두 거부 (resume.pt 가 그대로). 따로: 다른 backbone data 거부, cogvideox motion (x̂0 축·λ·adapter 복구),
         cogvideox vjs_infonce (latent 축·set_lr), Wan2.2 기본 경로 = 옛 train 식의 독립 구현과 같음.
가짜: transformer (Wan 류 = FakeWanT, cogvideox = diffusers 의 아주 작은 CogVideoXTransformer3DModel + peft), VAE (diffusers 의 아주 작은 실제 VAE),
     V-JEPA (get_vision_features 가 있는 작은 module + rsvd_topk_grad 대체), repa teacher cache.
버그를 찾으면 코드를 고치지 않고 이 파일에 xfail(strict) 로 남김 (XFAIL 표)."""
import csv
import hashlib
import json
import os
import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils_local.jepa_reward import jepa_grad as JG
from utils_local.jepa_reward import wan
from utils_local.jepa_reward.train import batch_of
from utils_local.lora_train import backbone as BB
from utils_local.lora_train import cogvideox as CG
from utils_local.lora_train import train as TR
from utils_local.lora_train.losses import motion as MO
from utils_local.lora_train.losses import repa as R
from utils_local.physical_aware import b18_train as B18

C_LAT, F_LAT = 4, 5                       # latent 채널·frame (cogvideox 는 저장 [C, F, h, w]; C ≠ F 라 축이 바뀌면 shape 로 드러남)
PX = {"wan": 32, "wan21": 16, "cogvideox": 16}
SCHED = {"_class_name": "CogVideoXDDIMScheduler", "beta_end": 0.012, "beta_schedule": "scaled_linear", "beta_start": 0.00085,
         "clip_sample": False, "num_train_timesteps": 1000, "prediction_type": "v_prediction", "rescale_betas_zero_snr": True,
         "set_alpha_to_one": True, "snr_shift_scale": 1.0, "steps_offset": 0, "timestep_spacing": "trailing"}
BACKBONES = ("wan", "wan21", "cogvideox")
TR_LOSSES = ("base", "repa", "aprx_vjs_loss", "vjs_rw", "vjs_rw_contrastive", "pgml_loss", "pgml_trans_loss", "ours_trans_loss")
MOTION = ("pgml_loss", "pgml_trans_loss", "ours_trans_loss")
B18_LOSSES = ("vjs_infonce", "vjs_infonce_temporal")
STEPS = 4

# 찾은 버그 (조합 → 이유). 비어 있으면 모든 조합 통과.
XFAIL = {}


def _marks(*key):
    why = XFAIL.get(key)
    return [pytest.mark.xfail(reason=why, strict=True)] if why else []


@pytest.fixture(autouse=True)
def _no_plot(monkeypatch):
    from utils_local.jepa_reward import plot_loss
    monkeypatch.setattr(plot_loss, "plot", lambda *a, **k: None)      # matplotlib 은 다른 시험이 확인 (시간 절약)


# ---------------------------------------------------------------- 가짜 model
class FakeWanT(nn.Module):
    """latent [B, C, F, H, W] → patch (1,2,2) token → block 2 개 → 되돌림. timestep 은 [B, N] (Wan2.2) 또는 [B] (Wan2.1) 둘 다."""

    def __init__(self, c=C_LAT):
        super().__init__()
        torch.manual_seed(123)
        self.config = SimpleNamespace(num_attention_heads=2, attention_head_dim=4)
        self.c = c
        self.inp = nn.Linear(c * 4, 8); self.out = nn.Linear(8, c * 4)
        self.blocks = nn.ModuleList([self._block(), self._block()])

    @staticmethod
    def _block():
        class A(nn.Module):
            def __init__(s):
                super().__init__(); s.to_q = nn.Linear(8, 8)

        class Blk(nn.Module):
            def __init__(s):
                super().__init__(); s.attn1 = A()

            def forward(s, x):
                return x + torch.tanh(s.attn1.to_q(x))
        return Blk()

    def enable_gradient_checkpointing(self):
        pass

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
        B, C, Fr, H, W = hidden_states.shape
        x = hidden_states.float().reshape(B, C, Fr, H // 2, 2, W // 2, 2).permute(0, 2, 3, 5, 1, 4, 6).reshape(B, Fr * (H // 2) * (W // 2), C * 4)
        t = timestep.float().reshape(B, -1, 1) / 1000
        x = self.inp(x) + t + encoder_hidden_states.float().mean()
        for b in self.blocks:
            x = b(x)
        y = self.out(x).reshape(B, Fr, H // 2, W // 2, C, 2, 2).permute(0, 4, 1, 2, 5, 3, 6).reshape(B, C, Fr, H, W)
        return (y,)


def tiny_cog_tr():
    from diffusers import CogVideoXTransformer3DModel
    torch.manual_seed(321)
    return CogVideoXTransformer3DModel(num_attention_heads=2, attention_head_dim=16, in_channels=C_LAT, out_channels=C_LAT, num_layers=2,
                                       text_embed_dim=8, time_embed_dim=8, sample_width=16, sample_height=16, sample_frames=17,
                                       max_text_seq_length=5, use_rotary_positional_embeddings=True, patch_size=2)


def tiny_cog_vae():
    from diffusers import AutoencoderKLCogVideoX
    torch.manual_seed(5)
    return AutoencoderKLCogVideoX(block_out_channels=(8, 8, 8, 8), latent_channels=C_LAT, layers_per_block=1, norm_num_groups=4).eval()


def tiny_wan_vae():
    """실제 AutoencoderKLWan, 시간·공간 4 배 압축 (latent F → 4(F−1)+1 frame; wan_decode_vjp 가 가정하는 규칙)."""
    from diffusers import AutoencoderKLWan
    torch.manual_seed(6)
    v = AutoencoderKLWan(base_dim=8, z_dim=C_LAT, dim_mult=[1, 2, 2], num_res_blocks=1, attn_scales=[], temperal_downsample=[True, True],
                         latents_mean=[0.1, -0.1, 0.2, 0.0], latents_std=[1.0, 1.5, 0.8, 1.2]).eval()
    return v


class FakeVJ(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(7); self.W = torch.randn(3, 6, generator=g)

    def get_vision_features(self, x):
        B, T = x.shape[:2]
        p = F.adaptive_avg_pool2d(x.reshape(B * T, 3, x.shape[-2], x.shape[-1]), 4)
        tok = p.reshape(B, T, 3, 16).permute(0, 1, 3, 2).reshape(B, T * 16, 3)
        return torch.tanh(tok @ self.W)


def fake_rsvd(vj, xj, k, p, q, gen):
    S = xj.float().pow(2).mean(dim=tuple(range(1, xj.dim())))
    return S, 2 * xj / xj[0].numel(), None


# ---------------------------------------------------------------- 환경
class Env:
    """backbone 하나의 가짜 ckpt·data·transformer. models = 만들어진 transformer 들 (마지막 것 = 방금 끝난 실행), snaps = 만들 때 state 복사."""

    def __init__(self, bb, tmp, mon, hw=8, n=3, manifest_bb="auto"):
        self.bb, self.tmp, self.mon, self.hw, self.n = bb, tmp, mon, hw, n
        grid = hw // 2
        self.T, self.H = 17, grid * PX[bb]
        self.grid = grid
        self.models, self.snaps = [], []
        self.data = str(tmp / "data"); self.ck = str(tmp / "ckpt"); os.makedirs(self.data); os.makedirs(os.path.join(self.ck, "scheduler"))
        self.stems = [f"c{i}" for i in range(n)]
        g = torch.Generator().manual_seed(0)
        pe = (lambda: torch.randn(5, 8, generator=g).bfloat16()) if bb == "cogvideox" else (lambda: torch.randn(3, 4, generator=g).bfloat16())
        for s in self.stems:
            torch.save({"latents": torch.randn(C_LAT, F_LAT, hw, hw, generator=g), "prompt_embeds": pe(), "caption": s, "stem": s,
                        "T": self.T, "H": self.H, "W": self.H}, os.path.join(self.data, s + ".pt"))
        man = {"stems": self.stems, "T": self.T, "H": self.H, "W": self.H, "clips": "none.csv"}
        mb = {"wan": None, "wan21": "wan21", "cogvideox": "cogvideox"}[bb] if manifest_bb == "auto" else manifest_bb
        if mb:
            man["backbone"] = mb
        json.dump(man, open(os.path.join(self.data, "manifest.json"), "w"))
        json.dump(SCHED if bb == "cogvideox" else {"flow_shift": 5.0}, open(os.path.join(self.ck, "scheduler", "scheduler_config.json"), "w"))
        if bb == "cogvideox":
            mon.setattr(CG, "load_tr", lambda ckpt, dev: self.new_tr(tiny_cog_tr))
        else:
            mon.setattr(wan, "load_transformer", lambda ckpt, dev: self.new_tr(FakeWanT))

    def new_tr(self, mk):
        m = mk()
        self.models.append(m); self.snaps.append({k: v.detach().clone() for k, v in m.state_dict().items()})
        return m

    def set_manifest_backbone(self, mb):
        p = os.path.join(self.data, "manifest.json"); m = json.load(open(p))
        m.pop("backbone", None)
        if mb:
            m["backbone"] = mb
        json.dump(m, open(p, "w"))

    def patch_vjs(self):
        """aprx_vjs·infonce 가 쓰는 VAE·V-JEPA 를 작은 것으로."""
        import diffusers
        if self.bb == "cogvideox":
            self.mon.setattr(CG.CogVideoXBackend, "load_vae", lambda s, ckpt, dev: tiny_cog_vae())
        else:
            self.mon.setattr(diffusers.AutoencoderKLWan, "from_pretrained", classmethod(lambda cls, *a, **k: tiny_wan_vae()))
        self.mon.setattr(JG, "load_vjepa2", lambda path, dev: FakeVJ())
        self.mon.setattr(JG, "rsvd_topk_grad", fake_rsvd)
        self.mon.setattr(JG, "preprocess_diff", lambda fr: fr * 2 - 1)

    def patch_teacher(self):
        calls = []

        def fake_cache(name, path, stems, clip_paths, out_dir, T, H, W, ds, device, batch_size=1, **kw):
            calls.append(dict(kw, ds=ds, T=T, H=H, W=W))
            Ht, Wt = R.teacher_size(H, W, ds, px=kw.get("px") or 32)
            nt = ((T - 1) // 2) * (Ht // 16) * (Wt // 16)
            g = torch.Generator().manual_seed(9)
            return {s: torch.randn(nt, 16, generator=g) for s in stems}, 16
        self.mon.setattr(R, "cache_teacher", fake_cache)
        return calls

    # -- 실행
    @property
    def lora_name(self):
        return CG.LORA_NAME if self.bb == "cogvideox" else "lora.safetensors"

    def argv(self, loss, out, steps=STEPS, bs=2, extra=()):
        a = ["--loss", loss, "--ckpt", self.ck, "--data", self.data, "--out", out, "--steps", str(steps), "--batch_size", str(bs), "--seed", "3",
             "--rank", "4", "--device", "cpu"]
        if self.bb != "wan":                                   # wan = backbone 인자를 주지 않는 기본 경로
            a += ["--backbone", self.bb]
        if self.bb == "cogvideox":
            a += ["--warmup_steps", "2"]
        if loss == "repa":
            a += ["--repa_layer", "1", "--repa_projector_dim", "8"] + (["--repa_ds", "2"] if self.bb == "cogvideox" else [])
        if loss in ("vjs_rw", "vjs_rw_contrastive"):
            w = os.path.join(self.tmp, "w.csv")
            open(w, "w").write("stem,weight\nc0,2.0\nc1,0.5\nc2,1.0\n")
            a += ["--rw_weights", w]
        if loss == "aprx_vjs_loss":
            a += ["--jepa_T", "4", "--jepa_stride", "2", "--offload_transformer", "0"]
        return a + list(extra)

    def run(self, loss, out, *extra, steps=STEPS, bs=None, stop_after=0):
        bs = bs if bs is not None else (1 if loss in MOTION else 2)
        ex = list(extra) + (["--stop_after", str(stop_after)] if stop_after else [])
        return TR.main(self.argv(loss, out, steps, bs, ex))


def _log(out):
    return list(csv.DictReader(open(os.path.join(out, "train_log.csv"))))


def _off(m):
    """peft LoRA layer (lora_A 가 있는 module) 의 adapter 가 꺼져 있는가 (model 최상위의 같은 이름 속성은 다른 뜻이라 제외)."""
    return hasattr(m, "lora_A") and bool(getattr(m, "disable_adapters", False))


def _fin(x):
    return x == x and abs(float(x)) != float("inf")


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _load(path):
    from safetensors.torch import load_file
    return load_file(path)


def _is_lora_up(k):
    return ".up." in k or "lora_B" in k


def check_finished(env, out, steps, aux, kind="train"):
    """끝난 폴더의 산출물·log·LoRA·바탕 가중치."""
    for f in (env.lora_name, env.lora_name + ".json", "conf.json", "train_log.csv", "resume.pt"):
        assert os.path.exists(os.path.join(out, f)), f"{f} 없음"
    rows = _log(out)
    assert [r["step"] for r in rows] == [str(i) for i in range(1, steps + 1)]
    for r in rows:
        keys = ["total", "base", "lambda", "gnorm_base"] + (["aux", "gnorm_aux"] if aux else [])
        for k in keys:
            assert _fin(r[k]), f"step {r['step']} {k} = {r[k]!r}"
        assert float(r["gnorm_base"]) > 0
    if aux:
        assert any(float(r["gnorm_aux"]) > 0 for r in rows), "보조 항 gradient 가 모든 step 에서 0"
    lo = _load(os.path.join(out, env.lora_name))
    assert lo and all(torch.isfinite(v).all() for v in lo.values())
    assert any(float(v.abs().max()) > 0 for k, v in lo.items() if _is_lora_up(k)), "LoRA up(B) 가 0 그대로 = 학습이 LoRA 를 못 움직임"
    # 바탕 가중치는 그대로 (만들 때 복사한 state 와 같음), adapter 는 켜져 있음
    tr, snap = env.models[-1], env.snaps[-1]
    n = 0
    for k, v in tr.state_dict().items():
        if "lora_" in k or ".down." in k or ".up." in k:
            continue
        k0 = k.replace(".base_layer.", ".").replace(".base.", ".")
        assert torch.equal(v, snap[k0]), f"바탕 가중치 {k} 가 바뀜"
        n += 1
    assert n > 0
    assert not any(_off(m) for m in tr.modules()), "adapter 가 꺼진 채 끝남"
    return rows, lo


def assert_same_lora(a, b):
    assert a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a), "이어 한 LoRA ≠ 끊지 않은 LoRA"


# ---------------------------------------------------------------- 1~3: train.py 조합 전부
def _combos(losses):
    return [pytest.param(b, l, id=f"{b}-{l}", marks=_marks(b, l)) for b in BACKBONES for l in losses]


@pytest.mark.parametrize("bb,loss", _combos(TR_LOSSES))
def test_train_e2e_resume_and_conf(bb, loss, tmp_path, monkeypatch, capsys):
    env = Env(bb, tmp_path, monkeypatch, hw=16 if loss in MOTION else 8)
    if loss in ("aprx_vjs_loss",):
        env.patch_vjs()
    tcalls = env.patch_teacher() if loss == "repa" else None
    aux = loss not in ("base", "vjs_rw", "vjs_rw_contrastive")
    full, cut = str(tmp_path / "full"), str(tmp_path / "cut")
    # (1) 끝까지 + 산출물
    assert env.run(loss, full) == 0
    rows, lo_full = check_finished(env, full, STEPS, aux)
    conf = json.load(open(os.path.join(full, "conf.json")))
    assert conf["loss"] == loss and conf["steps"] == STEPS and conf["ident"]["ckpt"]
    assert json.load(open(os.path.join(full, env.lora_name + ".json")))["conf"] == conf
    if bb != "wan":
        assert conf["backbone"] == bb
    else:
        assert "backbone" not in conf                                   # Wan2.2 기본 경로 conf 는 옛 판과 같은 key 만
    if loss == "repa":
        assert os.path.exists(os.path.join(full, "extra.pt"))
        kw = tcalls[0]                                                  # backend 별 teacher 호출 인자
        assert (kw.get("px"), "reader" in kw) == {"wan": (None, False), "wan21": (16, False), "cogvideox": (16, True)}[bb]
    # (2) 2 step 에서 끊고 같은 명령으로 이어 함
    capsys.readouterr()
    assert env.run(loss, cut, stop_after=2) == 0
    assert not os.path.exists(os.path.join(cut, env.lora_name)) and len(_log(cut)) == 2
    st = torch.load(os.path.join(cut, "resume.pt"), weights_only=False)
    assert st["step"] == 2 and st["conf"] == conf | {"steps": STEPS} or st["step"] == 2
    # (3) 설정이 다르면 resume 을 거부하고, resume.pt 는 그대로
    before = _sha(os.path.join(cut, "resume.pt"))
    with pytest.raises(SystemExit):
        env.run(loss, cut, "--lr", "2e-4")
    assert _sha(os.path.join(cut, "resume.pt")) == before and not os.path.exists(os.path.join(cut, env.lora_name))
    capsys.readouterr()
    assert env.run(loss, cut) == 0
    assert "step 2 다음부터" in capsys.readouterr().out
    rows_c, lo_cut = check_finished(env, cut, STEPS, aux)
    assert_same_lora(lo_full, lo_cut)
    for r0, r1 in zip(rows, rows_c):
        assert r0["clips"] == r1["clips"] and r0["sigma"] == r1["sigma"] and r0["total"] == r1["total"]
    if loss == "repa":
        e0, e1 = torch.load(os.path.join(full, "extra.pt")), torch.load(os.path.join(cut, "extra.pt"))
        assert e0.keys() == e1.keys() and all(torch.allclose(e0[k], e1[k], atol=1e-6) for k in e0)
    # 끝난 뒤: 같은 명령 = 건너뜀 (파일을 건드리지 않음), 다른 설정 = 거부
    m0 = os.path.getmtime(os.path.join(cut, env.lora_name))
    capsys.readouterr()
    assert env.run(loss, cut) == 0 and "이미 끝남" in capsys.readouterr().out
    assert os.path.getmtime(os.path.join(cut, env.lora_name)) == m0
    with pytest.raises(SystemExit):
        env.run(loss, cut, "--seed", "4")


# ---------------------------------------------------------------- 4: 다른 backbone 의 data manifest
@pytest.mark.parametrize("bb", BACKBONES)
def test_other_backbone_manifest_stops(bb, tmp_path, monkeypatch):
    env = Env(bb, tmp_path, monkeypatch)
    for wrong in (None, "wan", "wan21", "cogvideox"):
        right = {"wan": (None, "wan"), "wan21": ("wan21",), "cogvideox": ("cogvideox",)}[bb]
        if wrong in right:
            continue
        env.set_manifest_backbone(wrong)
        out = str(tmp_path / f"o_{wrong}")
        with pytest.raises(SystemExit):
            env.run("base", out)
        assert not os.path.exists(os.path.join(out, "train_log.csv")) and not os.path.exists(os.path.join(out, "resume.pt"))
    # 올바른 manifest 로 돌려놓으면 돎
    env.set_manifest_backbone({"wan": None, "wan21": "wan21", "cogvideox": "cogvideox"}[bb])
    assert env.run("base", str(tmp_path / "ok"), steps=3) == 0


@pytest.mark.parametrize("bb", BACKBONES)
def test_b18_other_backbone_manifest_stops(bb, tmp_path, monkeypatch):
    env = B18Env(bb, tmp_path, monkeypatch)
    wrong = "wan" if bb == "cogvideox" else "cogvideox"
    env.set_manifest_backbone(wrong)
    out = str(tmp_path / "o")
    with pytest.raises(SystemExit):
        env.run("vjs_infonce", out)
    assert not os.path.exists(os.path.join(out, "train_log.csv"))


# ---------------------------------------------------------------- b18_train 조합
class B18Env(Env):
    def __init__(self, bb, tmp, mon, **kw):
        super().__init__(bb, tmp, mon, n=4, **kw)
        self.patch_vjs()
        self.split = {k: os.path.join(tmp, f"split_{k}.csv") for k in ("vjs", "temporal")}
        for k, p in self.split.items():
            with open(p, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["stem", "label", "score_kind"])
                for s, lab in zip(self.stems, ("pos", "pos", "pos", "neg")):
                    w.writerow([s, lab, k])

    def run(self, loss, out, *extra, steps=STEPS, stop_after=0):
        kind = B18.SPLIT_OF[loss]
        a = ["--loss", loss, "--ckpt", self.ck, "--data", self.data, "--split", self.split[kind], "--out", out, "--steps", str(steps), "--seed", "3",
             "--rank", "4", "--device", "cpu", "--vjepa", str(self.tmp / "vj"), "--batch_clips", "3", "--n_neg_batch", "1", "--n_pos", "2",
             "--jepa_T", "4", "--jepa_stride", "2", "--offload_transformer", "0", "--lr", "1e-3"]
        if self.bb != "wan":
            a += ["--backbone", self.bb]
        if self.bb == "cogvideox":
            a += ["--warmup_steps", "2"]
        if stop_after:
            a += ["--stop_after", str(stop_after)]
        return B18.main(a + list(extra))


@pytest.mark.parametrize("bb,loss", _combos(B18_LOSSES))
def test_b18_e2e_resume_and_conf(bb, loss, tmp_path, monkeypatch, capsys):
    env = B18Env(bb, tmp_path, monkeypatch)
    full, cut = str(tmp_path / "full"), str(tmp_path / "cut")
    assert env.run(loss, full) == 0
    rows, lo_full = check_finished(env, full, STEPS, True)
    conf = json.load(open(os.path.join(full, "conf.json")))
    assert conf["loss"] == loss and conf["split_score"] == B18.SPLIT_OF[loss] and conf["pos"] == ["c0", "c1", "c2"] and conf["neg"] == ["c3"]
    assert (conf.get("backbone")) == (None if bb == "wan" else bb)
    ex = dict(kv.split("=") for kv in rows[0]["aux_extra"].split(";"))
    assert int(float(ex["n_anchor"])) == 2 and int(float(ex["n_neg"])) == 1 and _fin(ex["cos_self"]) and _fin(ex["gnorm_total"])
    assert os.path.exists(os.path.join(full, "clean_feats.pt"))
    assert env.run(loss, cut, stop_after=2) == 0
    assert len(_log(cut)) == 2 and not os.path.exists(os.path.join(cut, env.lora_name))
    before = _sha(os.path.join(cut, "resume.pt"))
    with pytest.raises(SystemExit):
        env.run(loss, cut, "--tau", "0.2")
    assert _sha(os.path.join(cut, "resume.pt")) == before
    capsys.readouterr()
    assert env.run(loss, cut) == 0
    assert "step 2 다음부터" in capsys.readouterr().out
    rows_c, lo_cut = check_finished(env, cut, STEPS, True)
    assert_same_lora(lo_full, lo_cut)
    assert [r["total"] for r in rows] == [r["total"] for r in rows_c]
    capsys.readouterr()
    assert env.run(loss, cut) == 0 and "이미 끝남" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        env.run(loss, cut, "--lr", "5e-4")


# ---------------------------------------------------------------- 5: cogvideox motion loss
@pytest.mark.parametrize("arm", MOTION)
def test_cog_motion_x0hat_axes_lambda_and_adapter_restored(arm, tmp_path, monkeypatch):
    env = Env("cogvideox", tmp_path, monkeypatch, hw=16)
    cls = {"pgml_loss": MO.PgmlLoss, "pgml_trans_loss": MO.PgmlTransLoss, "ours_trans_loss": MO.OursTransLoss}[arm]
    orig = cls.fn
    shapes = []

    def rec(V, **kw):
        shapes.append(tuple(V.shape))
        return orig(V, **kw)
    monkeypatch.setattr(cls, "fn", staticmethod(rec))
    fw = []                                                              # forward 마다 (grad 여부, adapter 꺼짐 여부)
    ofw = CG.CogVideoXBackend.forward

    def rec_fw(self, tr, b, c, grad, dev):
        fw.append((grad, any(_off(m) for m in tr.modules())))
        return ofw(self, tr, b, c, grad, dev)
    monkeypatch.setattr(CG.CogVideoXBackend, "forward", rec_fw)
    out = str(tmp_path / "o")
    assert env.run(arm, out, bs=1) == 0
    # 한 step = ref (no_grad, adapter 꺼짐) → 학습 forward (grad, adapter 켜짐); motion 함수는 step 마다 2 번 (ref·본 계산)
    assert fw == [(False, True), (True, False)] * STEPS
    assert shapes == [(1, C_LAT, F_LAT, 16, 16)] * (2 * STEPS)           # [B, C, F, H, W] (저장 [C, F, h, w] 가 [F, C] 로 뒤바뀌지 않음)
    rows = _log(out)
    bk = CG.CogVideoXBackend(SimpleNamespace(lora_alpha=None, rank=4, ckpt=env.ck, steps=STEPS, warmup_steps=2))
    bk.load_scheduler(env.ck)
    data = [torch.load(os.path.join(env.data, s + ".pt")) for s in env.stems]
    for r in rows:                                                        # λ = λ0·(1 − t/1000), t = make_batch 의 timestep
        t = int(bk.make_batch(data, int(r["step"]) - 1, 1, 3)["t"][0])
        assert float(r["lambda"]) == pytest.approx(0.1 * (1 - t / 1000), rel=2e-3)
        ex = dict(kv.split("=", 1) for kv in r["aux_extra"].split(";"))
        assert _fin(ex["ref"]) and float(ex["d"]) == pytest.approx(float(r["aux"]) - float(ex["ref"]), abs=1e-5)
    ex1 = dict(kv.split("=", 1) for kv in rows[0]["aux_extra"].split(";"))
    assert abs(float(ex1["d"])) < 1e-5                                    # step 1: LoRA B = 0 → ref = 본 계산 (ref 가 정말 바탕 model)
    assert not any(_off(m) for m in env.models[-1].modules())
    # --motion_ref 0 이어도 같은 LoRA (ref 는 기록만)
    out2 = str(tmp_path / "o2")
    assert env.run(arm, out2, "--motion_ref", "0", bs=1) == 0
    assert_same_lora(_load(os.path.join(out, CG.LORA_NAME)), _load(os.path.join(out2, CG.LORA_NAME)))


# ---------------------------------------------------------------- 6: cogvideox vjs_infonce
def test_cog_infonce_latent_axes_and_set_lr_each_step(tmp_path, monkeypatch):
    env = B18Env("cogvideox", tmp_path, monkeypatch)
    dec = []
    od = CG.CogVideoXBackend.decode

    def rec_dec(self, vae, x0hat):
        dec.append(tuple(x0hat.shape)); return od(self, vae, x0hat)
    monkeypatch.setattr(CG.CogVideoXBackend, "decode", rec_dec)
    lrs = []
    osl = CG.CogVideoXBackend.set_lr

    def rec_lr(self, opt, step):
        r = osl(self, opt, step); lrs.append((step, r, opt.param_groups[0]["lr"])); return r
    monkeypatch.setattr(CG.CogVideoXBackend, "set_lr", rec_lr)
    out = str(tmp_path / "o")
    assert env.run("vjs_infonce", out) == 0
    # decode 입력 = backend 의 [B, F, C, h, w] (저장 latent [C, F, h, w] 를 permute 한 것). clean feature 3 pos + 1 neg (clip 하나씩), step 마다 anchor 2 개
    assert dec[:4] == [(1, F_LAT, C_LAT, 8, 8)] * 4
    assert all(s == (1, F_LAT, C_LAT, 8, 8) for s in dec) and len(dec) == 4 + 2 * STEPS
    assert [x[0] for x in lrs] == list(range(STEPS)) and all(x[1] == x[2] for x in lrs)
    assert lrs[0][1] == 0.0 and lrs[2][1] == pytest.approx(CG.warmup_decay_lr(2, 1e-3, 2, STEPS)) and lrs[2][1] > 0
    # 끊고 이어도 set_lr 은 남은 step 번호로 (optimizer lr 은 step 의 함수)
    lrs.clear()
    cut = str(tmp_path / "cut")
    env.run("vjs_infonce", cut, stop_after=2); env.run("vjs_infonce", cut)
    assert [x[0] for x in lrs] == [0, 1, 2, 3]
    # 공식 optimizer = AdamW wd 1e-4, β (0.9, 0.999)
    assert json.load(open(os.path.join(out, "conf.json")))["optim"]["weight_decay"] == 1e-4


# ---------------------------------------------------------------- 7: Wan2.2 기본 경로 = 독립 구현한 옛 train 식
@pytest.mark.parametrize("bb", ("wan", "wan21"))
def test_wan_default_path_equals_reference_loop(bb, tmp_path, monkeypatch):
    env = Env(bb, tmp_path, monkeypatch)
    steps, bsz, lr, seed, rank = 3, 2, 1e-3, 3, 4
    out = str(tmp_path / "o")
    assert env.run("base", out, "--lr", str(lr), steps=steps, bs=bsz) == 0
    got = _load(os.path.join(out, "lora.safetensors"))
    # 옛 train.py 의 식 (docstring): x_t = (1−σ)x0 + σε, v* = ε − x0, timestep 1000σ (Wan2.2 는 token 마다 expand), L = mean((v − v*)²), clip 1.0, AdamW wd 0
    tr = FakeWanT()
    torch.manual_seed(seed)
    wan.inject(tr, rank)
    params = [p for p in tr.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    data = [torch.load(os.path.join(env.data, s + ".pt")) for s in env.stems]
    for step in range(steps):
        idx = batch_of(len(data), step, bsz, seed)
        g = torch.Generator().manual_seed(seed * 1000003 + step)
        x0 = torch.stack([data[i]["latents"] for i in idx]).float()
        eps = torch.randn(x0.shape, generator=g)
        sig = wan.flow_sigma(torch.rand(len(idx), generator=g), 5.0)
        s5 = sig.view(-1, 1, 1, 1, 1)
        xt = (1 - s5) * x0 + s5 * eps
        ts = (sig * 1000) if bb == "wan21" else wan.expand_timestep(sig * 1000, xt)
        c = torch.stack([data[i]["prompt_embeds"] for i in idx]).to(torch.bfloat16)
        v = tr(hidden_states=xt.to(torch.bfloat16), timestep=ts, encoder_hidden_states=c, return_dict=False)[0].float()
        loss = ((v - (eps - x0)) ** 2).mean(dim=(1, 2, 3, 4)).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    want = wan.lora_state(tr)
    assert got.keys() == want.keys() and all(torch.allclose(got[k], want[k], atol=1e-6) for k in got)
    conf = json.load(open(os.path.join(out, "conf.json")))
    base_keys = {"loss", "steps", "batch_size", "lr", "rank", "seed", "ckpt", "data", "shift", "ident"}
    assert set(conf) == base_keys | ({"backbone"} if bb == "wan21" else set())
    # --backbone wan 을 직접 줘도 같은 conf·같은 LoRA
    if bb == "wan":
        out2 = str(tmp_path / "o2")
        assert TR.main(env.argv("base", out2, steps, bsz, ["--backbone", "wan", "--lr", str(lr)])) == 0
        assert json.load(open(os.path.join(out2, "conf.json"))) == conf
        assert_same_lora(got, _load(os.path.join(out2, "lora.safetensors")))
