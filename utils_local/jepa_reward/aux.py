"""B3c: VJS 보조 loss LoRA — L = L_base + λ·L_vjs (주제 A 의 PGML·LPMC 학습과 같은 꼴: 보조 loss 를 같은 forward 의 x̂0 에 건다).

step 마다 (clip 하나 또는 --batch_size 개, (seed, step) 로 정해지는 clip·noise·σ):
  x0 = 실제 clip latent (aux_data), ε ~ N, σ = shift·u/(1+(shift−1)u), x_t = (1−σ)x0 + σε, target v* = ε − x0 (Wan flow matching)
  ① no_grad 로 v → x̂0 = x_t − σ v → g = ∂S_k/∂x̂0 (jepa_grad: Wan VAE decode → JEPA frame (--jepa_T, --jepa_stride, 가운데 창) → V-JEPA 2
     rSVD top-k S_k, envelope gradient; 그동안 transformer 는 CPU 로 — --offload_transformer)
  ② grad 로 v_θ → L_base = mean((v_θ − v*)²) → g_base = ∂L_base/∂θ;  L_vjs = −S_k 의 θ gradient = ∂/∂θ ⟨v_θ, σ·g⟩ → g_vjs
  ③ λ: --lambda_mode gradnorm (기본) = λ0·‖g_base‖/‖g_vjs‖ (vd_pgml motion_loss 의 보조 loss 비율 맞춤과 같은 생각), fixed = λ0
  ④ θ.grad = g_base + λ·g_vjs → clip 1.0 → AdamW.  (L_vjs 의 값은 −S_k; S_k 는 정확 VJS 의 위쪽 k 개 근사)
조건 text 는 clip caption 의 prompt_embeds (CFG 없음, 학습 표준). LoRA 형식은 jepa_reward.wan (gen.py --lora 로 바로 생성).
출력 (<out>): train_log.csv (step, clips, sigma, base, vjs, S_k, lambda, total, gnorm_base, gnorm_vjs, sec, peak_vram_mib), resume.pt (step 마다),
  lora.safetensors (+ .json), loss_curve.{png,json} (step 마다 갱신). 이어 하기: 같은 명령 → resume.pt 다음 step. --stop_after n: 시험용.
--algo (2026-11-17 Codex r1 수정의 판 구분; conf 에 "algo"·"clamp_grad"·"frame_repeat" 로 남아 옛 resume.pt·lora 와 섞이지 않음):
  2 (기본): jepa_grad.wan_decode_vjp(clamp_grad=True, frame_repeat="sum") — 공식 Wan _decode 의 clamp(−1, 1) 를 decoder 출력에서
     미분 (포화 pixel gradient 0) + frame_index 가 반복한 frame 의 gradient 합 (예전엔 dict 가 마지막 것만 남김);
     LoRA 초기화 전 torch.manual_seed(seed); clip 순서 train.batch_of_v2; conf 에 ckpt_fp·vjepa_fp·data_fp (manifest 내용).
     (B9 lora_train/losses/aprx_vjs.py 의 clamp_grad "decoder"·frame_repeat "sum" 과 같은 계산.)
  1: 2026-11-17 전 판 그대로 (끝난 B3c 재현용; conf 가 옛 것과 같음).
  두 판 모두: S_k·∂S/∂x̂0·loss·grad norm 이 유한하지 않으면 update·저장 전에 멈춤.
  (Wan decode 의 causal cache 를 통한 gradient 는 jepa_grad.wan_decode_vjp 의 stop-gradient 근사 그대로 — vd_pgml 기본과 같음.)"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from utils_local.jepa_reward import jepa_grad as JG
from utils_local.jepa_reward import wan
from utils_local.jepa_reward.train import ALGO, batch_of, batch_of_v2, check_finite

KEYS = ("ckpt", "data", "steps", "batch_size", "lr", "rank", "seed", "shift", "lambda_mode", "lambda0", "k", "p", "q", "sign", "jepa_T", "jepa_stride")


def frame_index(n, T, stride):
    """가운데 창 T·stride frame 에서 stride 마다 (vd_jepa videos.clip_indices 의 stride·center 와 같은 값; 모자라면 고르게 + 끝 반복)."""
    clip = T * stride
    if n > clip:
        s = (n - clip) // 2
        return np.clip(np.linspace(s, s + clip, num=T), s, s + clip - 1).astype(np.int64).tolist()
    k = min(T, n // stride)
    idx = np.concatenate((np.linspace(0, n, num=k), np.ones(T - k) * n))
    return np.clip(idx, 0, n - 1).astype(np.int64).tolist()


def jepa_grad_x0(vae, vj, x0hat, idx, mean, std, k, p, q, gen, algo):
    """x̂0 → (S_k [B], ∂S_k/∂x̂0). (aux·draft 공통)
    algo 1 = 옛 판: wan_decode_vjp 기본 (clamp 없이 미분, 반복 frame 은 마지막 항만).
    algo 2 = wan_decode_vjp(clamp_grad=True, frame_repeat="sum"): 공식 AutoencoderKLWan._decode 의 clamp(−1, 1) 를 decoder 출력에서
      미분 (포화 pixel 은 0; vae.decode().sample 은 이미 clamp 된 값이라 그 뒤 pixel 마스크로는 못 잡음) + 반복 frame 의 gradient 합."""
    with torch.no_grad():
        vid = vae.decode(x0hat * std + mean).sample
    fr = ((vid[:, :, idx] + 1) / 2).clamp(0, 1).permute(0, 2, 1, 3, 4).contiguous().requires_grad_(True)
    del vid
    with torch.enable_grad():
        xj = JG.preprocess_diff(fr)
    S, gx, sv = JG.rsvd_topk_grad(vj, xj.detach(), k=k, p=p, q=q, gen=gen)
    gpix = torch.autograd.grad((xj * gx).sum(), fr)[0]
    if algo >= 2:
        g = JG.wan_decode_vjp(vae, x0hat, gpix, mean, std, idx, clamp_grad=True, frame_repeat="sum")
    else:
        g = JG.wan_decode_vjp(vae, x0hat, gpix, mean, std, idx)
    return S, g, sv


def data_fp(man):
    """aux_data manifest 의 내용 지문 (stem 순서·T·H·W·model_id·prep·src = clip 별 path·크기·mtime·caption sha; 기계마다 다른 clips 경로는 뺌)."""
    import hashlib
    keep = {k: man.get(k) for k in ("stems", "T", "H", "W", "model_id", "prep", "src")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--vjepa", required=True); ap.add_argument("--data", required=True, help="aux_data 출력 폴더")
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=2); ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift", type=float, default=0.0); ap.add_argument("--lambda_mode", default="gradnorm", choices=["gradnorm", "fixed"])
    ap.add_argument("--lambda0", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--p", type=int, default=2); ap.add_argument("--q", type=int, default=1)
    ap.add_argument("--sign", type=float, default=1.0, help="+1 = VJS 를 올림")
    ap.add_argument("--jepa_T", type=int, default=8); ap.add_argument("--jepa_stride", type=int, default=2)
    ap.add_argument("--offload_transformer", type=int, default=1); ap.add_argument("--stop_after", type=int, default=0)
    ap.add_argument("--algo", type=int, default=ALGO, choices=[1, 2], help="2 = 2026-11-17 수정판 (기본), 1 = 옛 판 재현")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    man = json.load(open(os.path.join(a.data, "manifest.json")))
    stems = man["stems"]
    if not stems:
        raise SystemExit(f"[aux] {a.data} 에 clip 이 없음")
    shift = a.shift or wan.flow_shift(a.ckpt)
    conf = {k: getattr(a, k) for k in KEYS}
    conf.update(ckpt=os.path.basename(os.path.normpath(a.ckpt)), data=f"{os.path.basename(os.path.normpath(a.data))}:{','.join(stems)}", shift=shift)
    if a.algo >= 2:
        conf.update(algo=a.algo, clamp_grad="decoder", frame_repeat="sum", ckpt_fp=wan.ckpt_fp(a.ckpt, ["transformer", "vae"]),
                    vjepa_fp=wan.ckpt_fp(a.vjepa), data_fp=data_fp(man))
    lora_path, rpath = os.path.join(a.out, "lora.safetensors"), os.path.join(a.out, "resume.pt")
    if os.path.exists(lora_path + ".json") and os.path.exists(lora_path):
        if json.load(open(lora_path + ".json")).get("conf") == conf:
            print(f"[aux] 이미 끝남: {lora_path}"); return 0
        old = json.load(open(lora_path + ".json")).get("conf") or {}
        raise SystemExit(f"[aux] {a.out} 에 다른 설정의 LoRA 가 있음 ({ {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} })"
                         + (" — 2026-11-17 전 판 (algo 없음): 그 결과를 다시 쓰려면 --algo 1, 새 판은 다른 --out" if "algo" not in old else ""))
    data = [torch.load(os.path.join(a.data, s + ".pt"), map_location="cpu", weights_only=False) for s in stems]
    dev = torch.device("cuda")
    import diffusers
    vae = diffusers.AutoencoderKLWan.from_pretrained(a.ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(dev)
    tr = wan.load_transformer(a.ckpt, dev)
    for prm in list(tr.parameters()) + list(vae.parameters()):
        prm.requires_grad_(False)
    if a.algo >= 2:
        torch.manual_seed(a.seed)                        # LoRA down 의 무작위 초기화를 seed 로 고정
    names = wan.inject(tr, a.rank)
    tr.enable_gradient_checkpointing()
    params = [prm for prm in tr.parameters() if prm.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    vj = JG.load_vjepa2_keep_sdp(a.vjepa, dev)
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
    step0 = 0
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu", weights_only=False)
        if st["conf"] != conf:
            raise SystemExit(f"[aux] resume.pt 설정이 다름: { {k: (st['conf'].get(k), v) for k, v in conf.items() if st['conf'].get(k) != v} }"
                             + (" — 옛 판 (algo 없음) 의 resume.pt: 이어 가려면 --algo 1" if "algo" not in st["conf"] else ""))
        tr.load_state_dict(st["lora"], strict=False); opt.load_state_dict(st["opt"]); step0 = st["step"]
        print(f"[aux] resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    print(f"[aux] LoRA {len(names)} layer, clips {len(stems)}, steps {a.steps}, batch {a.batch_size}, λ {a.lambda_mode} λ0 {a.lambda0}, "
          f"k {a.k}, JEPA T {a.jepa_T} stride {a.jepa_stride}, shift {shift}", flush=True)
    log = os.path.join(a.out, "train_log.csv"); new = not os.path.exists(log)
    fl = open(log, "a", newline=""); lw = csv.writer(fl)
    if new:
        lw.writerow(["step", "clips", "sigma", "base", "vjs", "S_k", "lambda", "total", "gnorm_base", "gnorm_vjs", "sec", "peak_vram_mib"]); fl.flush()
    n_fr = (data[0]["latents"].shape[1] - 1) * 4 + 1
    idx = frame_index(n_fr, a.jepa_T, a.jepa_stride)
    for step in range(step0, a.steps):
        t0 = time.time(); torch.cuda.reset_peak_memory_stats(dev)
        bi = (batch_of_v2 if a.algo >= 2 else batch_of)(len(data), step, a.batch_size, a.seed)
        g = torch.Generator().manual_seed(a.seed * 1000003 + step)
        x0 = torch.stack([data[i]["latents"] for i in bi]).float()
        eps = torch.randn(x0.shape, generator=g)
        sig = wan.flow_sigma(torch.rand(len(bi), generator=g), shift); s5 = sig.view(-1, 1, 1, 1, 1)
        xt = ((1 - s5) * x0 + s5 * eps).to(dev)
        target = (eps - x0).to(dev)
        ts = wan.expand_timestep((sig * 1000).to(dev), xt)
        c = torch.stack([data[i]["prompt_embeds"] for i in bi]).to(dev, torch.bfloat16)
        sd = sig.to(dev).view(-1, 1, 1, 1, 1)

        def fwd(grad):
            with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
                return tr(hidden_states=xt.to(torch.bfloat16), timestep=ts, encoder_hidden_states=c, return_dict=False)[0].float()
        tr.eval()
        with torch.no_grad():
            x0hat = xt - sd * fwd(False)
        if a.offload_transformer:
            tr.to("cpu"); torch.cuda.empty_cache()
        try:
            S, gS, _ = jepa_grad_x0(vae, vj, x0hat, idx, mean, std, a.k, a.p, a.q,      # ∂S_k/∂x̂0
                                    torch.Generator(device=dev).manual_seed(a.seed * 100003 + step), a.algo)
        finally:
            if a.offload_transformer:
                tr.to(dev)
        tr.train()
        v = fwd(True)
        base = ((v - target) ** 2).mean()
        gb = torch.autograd.grad(base, params, retain_graph=True, allow_unused=True)
        # L_vjs = −sign·S_k(x̂0), x̂0 = x_t − σ v → ∂L_vjs/∂v = sign·σ·∂S_k/∂x̂0 (envelope: 그 gradient 를 고정한 채 θ 로)
        gv = torch.autograd.grad(v, params, grad_outputs=a.sign * sd * gS / len(bi), allow_unused=True)
        gb = [torch.zeros_like(p_) if x is None else x for x, p_ in zip(gb, params)]
        gv = [torch.zeros_like(p_) if x is None else x for x, p_ in zip(gv, params)]
        nb = float(torch.sqrt(sum((x.float() ** 2).sum() for x in gb))); nv = float(torch.sqrt(sum((x.float() ** 2).sum() for x in gv)))
        lam = a.lambda0 * nb / nv if a.lambda_mode == "gradnorm" and nv > 0 else a.lambda0
        check_finite("aux", step, S_k=float(S.sum()), dS_dx0=float(gS.abs().sum()), base=float(base), gnorm_base=nb, gnorm_vjs=nv, lam=lam)
        opt.zero_grad(set_to_none=True)
        for p_, x, y in zip(params, gb, gv):
            p_.grad = x + lam * y
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        check_finite("aux", step, grad_norm=float(gn))
        opt.step()
        vjs = float(-a.sign * S.mean()); total = float(base) + lam * vjs
        peak = torch.cuda.max_memory_allocated(dev) / 2**20
        torch.save({"conf": conf, "step": step + 1, "lora": wan.lora_state(tr), "opt": opt.state_dict()}, rpath + ".tmp")
        os.replace(rpath + ".tmp", rpath)
        lw.writerow([step + 1, " ".join(stems[i] for i in bi), " ".join(f"{x:.3f}" for x in sig.tolist()), f"{float(base):.6f}", f"{vjs:.4f}",
                     " ".join(f"{float(x):.4f}" for x in S), f"{lam:.4g}", f"{total:.6f}", f"{nb:.4g}", f"{nv:.4g}", f"{time.time() - t0:.1f}", f"{peak:.0f}"])
        fl.flush()
        try:
            from utils_local.jepa_reward.plot_loss import plot as _plot_loss
            _plot_loss(log)
        except Exception as _e:
            print(f"[plot_loss] 건너뜀: {_e}", flush=True)
        print(f"[aux] step {step + 1}/{a.steps}  base {float(base):.4f}  vjs (−S_k) {vjs:.3f}  λ {lam:.3g}  total {total:.4f}  "
              f"|g_base| {nb:.3g} |g_vjs| {nv:.3g}  {time.time() - t0:.1f} s  peak {peak:.0f} MiB", flush=True)
        del v, base, gb, gv, gS, x0hat
        if a.stop_after and step + 1 >= a.stop_after and step + 1 < a.steps:
            print(f"[aux] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True); return 0
    wan.save_lora(tr, lora_path, conf=conf, layers=len(names), rank=a.rank, method="aux_base_plus_lambda_vjs")
    print(f"[Done] aux -> {lora_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
