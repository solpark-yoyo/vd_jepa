"""B3·B4 reward·학습 순서·report 시험 (CPU, 합성 data, 가중치 없음)."""
import csv, json, os, subprocess, sys

import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def run(mod, *args):
    p = subprocess.run([sys.executable, "-m", mod, *map(str, args)], env=dict(os.environ, PYTHONPATH=ROOT), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p


def write(tmp, scores, name="s.jsonl"):
    with open(tmp / name, "w") as f:
        for k, v in scores.items():
            f.write(json.dumps({"id": k, "score": v}) + "\n")
        f.write('{"id": "cut')  # 끊긴 마지막 줄은 무시돼야
    return tmp / name


def make_list(tmp):
    with open(tmp / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"])
        for p in ("p00", "p01"):
            for s in (0, 1):
                w.writerow([f"videos/{p}_s{s}.mp4", p, s, "x"])
    return tmp / "list.csv"


def test_reward_weights_within_prompt(tmp_path):
    lst = make_list(tmp_path)
    sc = write(tmp_path, {"videos/p00_s0.mp4": 10.0, "videos/p00_s1.mp4": 0.0, "videos/p01_s0.mp4": 500.0, "videos/p01_s1.mp4": 510.0})
    run("utils_local.jepa_reward.reward", "--list", lst, "--scores", sc, "--out", tmp_path / "w.csv")
    w = {r["video"]: float(r["weight"]) for r in csv.DictReader(open(tmp_path / "w.csv"))}
    assert abs(w["videos/p00_s0.mp4"] + w["videos/p00_s1.mp4"] - 2) < 1e-9          # prompt 안 평균 1
    assert w["videos/p00_s0.mp4"] > 1 > w["videos/p00_s1.mp4"]
    assert abs(w["videos/p00_s0.mp4"] - w["videos/p01_s1.mp4"]) < 1e-9               # prompt 마다 z 로 표준화 → 크기와 무관


def test_reward_contrastive_and_sign(tmp_path):
    lst = make_list(tmp_path)
    sc = write(tmp_path, {f"videos/{p}_s{s}.mp4": 5.0 for p in ("p00", "p01") for s in (0, 1)})
    sh = write(tmp_path, {"videos/p00_s0.mp4": 1.0, "videos/p00_s1.mp4": 4.0, "videos/p01_s0.mp4": 0.0, "videos/p01_s1.mp4": 0.0}, "h.jsonl")
    run("utils_local.jepa_reward.reward", "--list", lst, "--scores", sc, "--scores_shuffle", sh, "--mode", "contrastive",
        "--sign", "-1", "--out", tmp_path / "w.csv")
    r = {x["video"]: x for x in csv.DictReader(open(tmp_path / "w.csv"))}
    assert float(r["videos/p00_s0.mp4"]["reward"]) == 4.0 and float(r["videos/p00_s1.mp4"]["reward"]) == 1.0
    assert float(r["videos/p00_s0.mp4"]["weight"]) < 1                              # sign −1: 큰 reward 가 작은 가중치
    assert float(r["videos/p01_s0.mp4"]["weight"]) == 1.0                            # 같은 reward → 가중치 1


def test_train_batch_order_is_deterministic_and_covers():
    from utils_local.jepa_reward.train import batch_of
    a = [batch_of(4, s, 2, 0) for s in range(4)]
    assert a == [batch_of(4, s, 2, 0) for s in range(4)]                           # resume 뒤에도 같은 순서
    assert sorted(a[0] + a[1]) == [0, 1, 2, 3] and sorted(a[2] + a[3]) == [0, 1, 2, 3]  # epoch 마다 모두 한 번
    assert batch_of(1, 3, 2, 0) == [0, 0]


def test_lora_inject_starts_identical_and_roundtrips(tmp_path):
    from utils_local.jepa_reward import wan

    class Blk(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn1 = nn.Module(); self.attn1.to_q = nn.Linear(8, 8); self.attn1.to_k = nn.Linear(8, 8)
            self.ffn = nn.Linear(8, 8)
    m = nn.Module(); m.blocks = nn.ModuleList([Blk(), Blk()])
    x = torch.randn(3, 8)
    ref = m.blocks[0].attn1.to_q(x)
    names = wan.inject(m, rank=4)
    assert len(names) == 4 and not any("ffn" in n for n in names)
    assert torch.allclose(m.blocks[0].attn1.to_q(x), ref)                            # up=0 → 원 모델과 같음
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(0.1)
    wan.save_lora(m, str(tmp_path / "l.safetensors"), conf={"a": 1})
    out = m.blocks[1].attn1.to_k(x)
    # base 가중치를 같게 맞춘 뒤 LoRA 를 불러오면 출력이 같아야
    m2 = nn.Module(); m2.blocks = nn.ModuleList([Blk(), Blk()])
    base = {k.replace(".base.", "."): v for k, v in m.state_dict().items() if ".down." not in k and ".up." not in k}
    m2.load_state_dict(base)
    wan.load_lora(m2, str(tmp_path / "l.safetensors"), rank=4)
    assert torch.allclose(m2.blocks[1].attn1.to_k(x), out)


def test_flow_terms():
    from utils_local.jepa_reward import wan
    assert abs(wan.flow_sigma(torch.tensor(0.5), 5.0).item() - 5 / 6) < 1e-6
    z = torch.zeros(2, 48, 5, 16, 28)
    assert wan.expand_timestep(torch.tensor([1.0, 2.0]), z).shape == (2, 5 * 8 * 14)


def test_report_before_after(tmp_path):
    lst = make_list(tmp_path)
    b = write(tmp_path, {f"videos/{p}_s{s}.mp4": 1.0 for p in ("p00", "p01") for s in (0, 1)}, "b.jsonl")
    a = write(tmp_path, {"videos/p00_s0.mp4": 2.0, "videos/p00_s1.mp4": 3.0, "videos/p01_s0.mp4": 0.5, "videos/p01_s1.mp4": 4.0}, "a.jsonl")
    run("utils_local.jepa_reward.report", "--list", lst, "--before", b, "--after", a, "--before_shuffle", b, "--after_shuffle", b,
        "--out_dir", tmp_path / "r")
    r = json.load(open(tmp_path / "r" / "before_after.json"))
    assert r["score"]["n"] == 4 and r["score"]["n_up"] == 3 and r["score"]["n_down"] == 1
    assert r["contrastive_reward"]["n_up"] == 3
    assert (tmp_path / "r" / "before_after.png").exists() and (tmp_path / "r" / "before_after_reward.png").exists()


def test_plot_loss_train_and_draft(tmp_path):
    """가짜 train_log 로 loss 곡선 (png·json), 감소 판정, step 적음 = 판단 불가, copy_to 이름."""
    tr = tmp_path / "lora"; tr.mkdir()
    with open(tr / "train_log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step", "loss", "loss_unweighted", "sigma", "videos", "weights", "lr", "sec", "peak_vram_mib"])
        for s in range(1, 21):
            w.writerow([s, 1.0 / s, 1.2 / s, "0.5 0.6", "a b", "1 1", 1e-4, 1.0, 100])
    dr = tmp_path / "draft"; dr.mkdir()
    with open(dr / "train_log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step", "prompt_ids", "seeds", "S_k", "sigma", "grad_norm", "sec", "peak_vram_mib"])
        for s in (1, 2):
            w.writerow([s, "p00", 0, f"{10 + s}", 0.2, 100, 1.0, 100])
    out = tmp_path / "res"
    run("utils_local.jepa_reward.plot_loss", "--log", tr, "--arm", "rw", "--id", "B5", "--name", "x", "--copy_to", out)
    r = json.load(open(out / "loss_curve_rw.json"))
    assert r["loss_decreased"] is True and r["losses"]["loss_unweighted"]["steps"] == 20 and (out / "loss_curve_rw.png").exists()
    run("utils_local.jepa_reward.plot_loss", "--log", dr, "--id", "B3b", "--copy_to", out)
    d = json.load(open(out / "loss_curve.json"))
    k = next(iter(d["losses"]))
    assert d["kind"] == "draft" and d["loss_decreased"] is None and d["losses"][k]["last10_mean"] == -12.0   # loss = −S_k, 2 step = 판단 불가


def test_aux_frame_index_matches_measure_and_4fps():
    """B3c 학습의 JEPA frame index = measure (videos.clip_indices, stride·center) 와 같음; 97 frame·stride 6 = 4 fps 16 장."""
    from utils_local.jepa_reward.aux import frame_index
    from utils_local.jepa_score.videos import clip_indices
    for n, T, st in ((17, 8, 2), (49, 16, 3), (97, 16, 6), (10, 8, 2)):
        ref = clip_indices(n, 24.0, T, 4.0, st, "center")[0].tolist()
        assert frame_index(n, T, st) == ref
    idx = frame_index(97, 16, 6)
    assert len(idx) == 16 and all(b - a in (6, 5, 7) for a, b in zip(idx, idx[1:]))


def test_plot_loss_aux_log(tmp_path):
    d = tmp_path / "lora"; d.mkdir()
    with open(d / "train_log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step", "clips", "sigma", "base", "vjs", "S_k", "lambda", "total", "gnorm_base", "gnorm_vjs", "sec", "peak_vram_mib"])
        for s in range(1, 7):
            w.writerow([s, "c", 0.5, 1.0 / s, -10 - s, 10 + s, 0.01, 1.0 / s + 0.01 * (-10 - s), 1, 1, 1, 1])
    run("utils_local.jepa_reward.plot_loss", "--log", d, "--id", "B3c")
    r = json.load(open(d / "loss_curve.json"))
    assert r["kind"] == "aux" and set(r["losses"]) == {"total = base + λ·vjs", "base (flow matching)", "vjs = −S_k"} and r["loss_decreased"] is True


# ---------------------------------------------------------------- jepa_grad (2026-11-17 Codex r1)
def _tiny_vjepa():
    from utils_local.jepa_score import vjepa2_torch as M
    torch.manual_seed(0)
    m = M.VJEPA2(M.make_config(patch_size=16, crop_size=32, frames_per_clip=4, tubelet_size=2, hidden_size=48,
                               num_attention_heads=4, num_hidden_layers=2, mlp_ratio=2.0)).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_rsvd_topk_grad_runs_on_cpu_and_matches_autograd():
    """CPU SDPA (flash for_cpu) 의 backward 는 다시 미분이 안 됨 → math SDPA 로 강제. envelope gradient = rsvd_topk_score 의 autograd."""
    from utils_local.jepa_reward import jepa_grad as JG
    m = _tiny_vjepa()
    x = torch.randn(1, 4, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    S, g, s = JG.rsvd_topk_grad(m, x, k=2, p=1, q=1, gen=torch.Generator().manual_seed(0))
    assert torch.isfinite(g).all() and g.abs().sum() > 0
    xx = x.clone().requires_grad_(True)
    S2, _ = JG.rsvd_topk_score(m, xx, k=2, p=1, q=1, gen=torch.Generator().manual_seed(0))
    S2.sum().backward()
    assert torch.allclose(S, S2.detach(), atol=1e-5)
    assert (g - xx.grad).norm() <= 1e-3 * xx.grad.norm()


class _FakeWanVAE:
    """Wan VAE 꼴의 가짜: latent frame 0 → 1 frame, 그 뒤 latent frame 마다 4 frame. decoder 출력 = 3·tanh 없는 선형 (포화 pixel 생김)."""
    def __init__(self):
        from types import SimpleNamespace
        self.config = SimpleNamespace(patch_size=None)
        self._feat_map, self._conv_idx = None, [0]
        torch.manual_seed(0)
        self.w = torch.randn(3, 2)

    def clear_cache(self):
        pass

    def post_quant_conv(self, z):
        return z

    def decoder(self, z, feat_cache=None, feat_idx=None, first_chunk=False):
        y = torch.einsum("oc,bcfhw->bofhw", self.w, z)            # [B, 3, 1, h, w]
        n = 1 if first_chunk else 4
        return torch.cat([y * (k + 1) for k in range(n)], dim=2)  # [B, 3, n, h, w]

    def full(self, zz):
        return torch.cat([self.decoder(zz[:, :, i:i + 1], first_chunk=(i == 0)) for i in range(zz.shape[2])], dim=2)


def _vjp_ref(vae, z, gpix, mean, std, idx):
    zz = (z * std + mean).requires_grad_(True)
    fr = ((vae.full(zz).clamp(-1, 1) + 1) / 2)[:, :, idx].permute(0, 2, 1, 3, 4)
    return torch.autograd.grad((fr * gpix).sum(), zz)[0] * std


def test_wan_decode_vjp_clamp_and_repeated_frames():
    from utils_local.jepa_reward import jepa_grad as JG
    vae = _FakeWanVAE()
    z = torch.randn(1, 2, 3, 2, 2, generator=torch.Generator().manual_seed(2))
    mean, std = torch.zeros(1, 2, 1, 1, 1), torch.full((1, 2, 1, 1, 1), 0.7)
    idx = [0, 3, 3, 6]                                             # 반복 frame (짧은 영상의 끝 반복과 같은 꼴)
    gpix = torch.randn(1, len(idx), 3, 2, 2, generator=torch.Generator().manual_seed(3))
    assert (vae.full(z * std + mean).abs() > 1).any()             # 포화 pixel 이 있어야 시험이 뜻이 있음
    ref = _vjp_ref(vae, z, gpix, mean, std, idx)
    new = JG.wan_decode_vjp(vae, z, gpix, mean, std, idx, clamp_grad=True, frame_repeat="sum")
    assert torch.allclose(new, ref, atol=1e-5)
    old = JG.wan_decode_vjp(vae, z, gpix, mean, std, idx)          # 기본 = 옛 판 (B3b·B3c 재현): clamp 없음·마지막 항만
    assert not torch.allclose(old, ref, atol=1e-3)
    legacy_g = gpix.clone(); legacy_g[:, 1] = 0                    # 옛 판 = 반복의 마지막 항만, clamp 없이
    zz = (z * std + mean).requires_grad_(True)
    fr = ((vae.full(zz) + 1) / 2)[:, :, idx].permute(0, 2, 1, 3, 4)
    assert torch.allclose(old, torch.autograd.grad((fr * legacy_g).sum(), zz)[0] * std, atol=1e-5)
    uniq = [0, 3, 6]                                               # 반복이 없으면 "sum" 과 "last" 는 같음
    gu = gpix[:, [0, 1, 3]]
    assert torch.equal(JG.wan_decode_vjp(vae, z, gu, mean, std, uniq, frame_repeat="sum"), JG.wan_decode_vjp(vae, z, gu, mean, std, uniq))
