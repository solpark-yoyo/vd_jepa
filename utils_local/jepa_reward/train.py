"""reward-weighted LoRA 학습 (Wan2.2-TI2V-5B): 생성된 latent x0 를 JEPA reward 가중치로 다시 맞춘다.
  L = Σ_i w_i · mean((v̂_θ(x_s,i, t_i, c_i) − (ε_i − x0_i))²) / Σ_i w_i      (w: reward.py, prompt 안 평균 1)
  w 가 모두 1 이면 보통의 self-distillation (base) 과 같음 → 차이는 reward 가중치에서만 온다.

  python -m utils_local.jepa_reward.train --ckpt <Wan2.2-TI2V-5B-Diffusers> --gen_dir <before gen> --weights weights.csv \
      --out <dir> --steps 2 --batch_size 2 --lr 1e-4 --rank 16
출력 (<out>): train_log.csv (step, loss, loss_unweighted, sigma, videos, weights, lr, sec, peak_vram_mib), resume.pt (step 마다),
  lora.safetensors (+ .json; 끝났을 때만).
이어 하기: 같은 명령 → resume.pt 의 step 다음부터 (설정이 다르면 멈춤). batch·noise·σ 는 (seed, step) 으로 다시 만들어 끊김 없는 run 과 같은 순서.
  lora.safetensors 가 이미 있고 같은 설정이면 아무것도 하지 않음. --stop_after n: step n 에서 resume.pt 만 남기고 멈춤 (resume 시험용).
--algo (2026-11-17 Codex r1 수정의 판 구분; conf 에 "algo" 로 남아 옛 resume.pt·lora 와 섞이지 않음):
  2 (기본): LoRA 초기화 전 torch.manual_seed(seed); loss = mean_i(w_i·per_i) (w 는 이미 prompt 안 평균 1 → batch 1 에서도 가중치가 남음,
     Σw = 0 인 batch 에서도 0/0 없음); batch 순서 batch_of_v2 (permutation 을 이어 써서 남는 video 를 버리지 않음);
     conf 에 ckpt_fp (transformer 지문) · data_sha (gen_dir 의 latent·emb 내용) 를 넣음.
  1: 2026-11-17 전 판 그대로 (끝난 B3·B4·B5 LoRA 재현용; conf 에 algo 없음 → 옛 conf 와 같음).
  두 판 모두: loss·grad norm 이 유한하지 않으면 update·저장 전에 멈춤 (resume.pt 는 앞 step 의 것)."""
import argparse
import csv
import json
import os
import time

import torch

from utils_local.jepa_reward import wan

RESUME_KEYS = ("ckpt", "weights_sha", "steps", "batch_size", "lr", "rank", "seed", "beta_shift")
ALGO = 2


def sha(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def batch_of(n, step, bs, seed):
    """(seed, step) 로 정해지는 video 번호 bs 개 (epoch 마다 randperm, 남는 것은 다음 epoch 로)."""
    per = max(1, n // bs) if n >= bs else 1
    e, k = divmod(step, per)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 100003 + e)).tolist()
    return [perm[(k * bs + j) % n] for j in range(bs)]


def batch_of_v2(n, step, bs, seed):
    """(seed, step) 로 정해지는 video 번호 bs 개. epoch e 의 permutation (seed·e 로 정함) 들을 이어 붙인 열에서 step·bs 부터 bs 개
    → 남는 video 를 버리지 않음 (n=5, bs=2: 10 개 = 두 epoch 를 빠짐없이). batch_of (B9 lora_train 이 씀) 는 그대로 둠."""
    out = []
    for j in range(bs):
        e, k = divmod(step * bs + j, n)
        out.append(torch.randperm(n, generator=torch.Generator().manual_seed(seed * 100003 + e))[k].item())
    return out


def files_sha(paths):
    """파일 내용 sha256 (순서대로 이어서). gen_dir 의 latent·emb 가 바뀌면 resume 조건이 달라지게."""
    import hashlib
    h = hashlib.sha256()
    for q in paths:
        h.update(os.path.basename(q).encode())
        with open(q, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
    return h.hexdigest()[:16]


def check_finite(tag, step, **vals):
    """loss·grad norm 이 유한한지 (아니면 optimizer step·저장 전에 멈춤; resume.pt 는 앞 step 의 것이 남음)."""
    import math
    bad = {k: v for k, v in vals.items() if not math.isfinite(float(v))}
    if bad:
        raise SystemExit(f"[{tag}] step {step + 1}: 유한하지 않은 값 {bad} → update·저장 안 하고 멈춤 (resume.pt 는 step {step} 의 것)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--gen_dir", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=2); ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift", type=float, default=0.0, help="σ shift (0 = ckpt scheduler flow_shift)")
    ap.add_argument("--grad_ckpt", type=int, default=1); ap.add_argument("--stop_after", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--algo", type=int, default=ALGO, choices=[1, 2], help="2 = 2026-11-17 수정판 (기본), 1 = 옛 판 재현")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    shift = a.shift or wan.flow_shift(a.ckpt)
    conf = {"ckpt": os.path.basename(os.path.normpath(a.ckpt)), "weights_sha": sha(a.weights), "steps": a.steps,
            "batch_size": a.batch_size, "lr": a.lr, "rank": a.rank, "seed": a.seed, "beta_shift": shift}
    rows = list(csv.DictReader(open(a.weights)))
    vids = [os.path.splitext(os.path.basename(r["video"]))[0] for r in rows]
    zpaths = [os.path.join(a.gen_dir, "latents", f"{v}.pt") for v in vids]
    epaths = [os.path.join(a.gen_dir, "emb", f"{p}.pt") for p in sorted({r["prompt_id"] for r in rows})]
    if a.algo >= 2:
        conf.update(algo=a.algo, ckpt_fp=wan.ckpt_fp(a.ckpt, ["transformer"]), data_sha=files_sha(zpaths + epaths))
    lora_path = os.path.join(a.out, "lora.safetensors"); rpath = os.path.join(a.out, "resume.pt")
    if os.path.exists(lora_path) and os.path.exists(lora_path + ".json"):
        old = json.load(open(lora_path + ".json")).get("conf", {})
        if old == conf:
            print(f"[train] 이미 끝남: {lora_path}"); return 0
        raise SystemExit(f"[train] {a.out} 에 다른 설정의 LoRA 가 있음 ({ {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} })"
                         + (" — 2026-11-17 전 판 (algo 없음): 그 결과를 다시 쓰려면 --algo 1, 새 판은 다른 --out" if "algo" not in old else ""))
    w_all = torch.tensor([float(r["weight"]) for r in rows])
    z0 = [torch.load(q) for q in zpaths]
    emb = {r["prompt_id"]: torch.load(os.path.join(a.gen_dir, "emb", f"{r['prompt_id']}.pt")) for r in rows}
    dev = torch.device(a.device)
    model = wan.load_transformer(a.ckpt, dev)
    if a.algo >= 2:
        torch.manual_seed(a.seed)                        # LoRA down 의 무작위 초기화를 seed 로 고정
    names = wan.inject(model, a.rank)
    if a.grad_ckpt:
        model.enable_gradient_checkpointing()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    step0 = 0
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu")
        if st["conf"] != conf:
            raise SystemExit(f"[train] resume.pt 설정이 다름: { {k: (st['conf'].get(k), v) for k, v in conf.items() if st['conf'].get(k) != v} }"
                             + (" — 옛 판 (algo 없음) 의 resume.pt: 이어 가려면 --algo 1" if "algo" not in st["conf"] else ""))
        model.load_state_dict(st["lora"], strict=False); opt.load_state_dict(st["opt"]); step0 = st["step"]
        print(f"[train] resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    print(f"[train] LoRA {len(names)} layer, params {sum(p.numel() for p in params) / 1e6:.2f} M, video {len(vids)}, steps {a.steps}, "
          f"batch {a.batch_size}, shift {shift}, weights {[round(x, 3) for x in w_all.tolist()]}", flush=True)
    log = os.path.join(a.out, "train_log.csv"); new = not os.path.exists(log)
    fl = open(log, "a", newline=""); lw = csv.writer(fl)
    if new:
        lw.writerow(["step", "loss", "loss_unweighted", "sigma", "videos", "weights", "lr", "sec", "peak_vram_mib"]); fl.flush()
    model.train()
    for step in range(step0, a.steps):
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        idx = (batch_of_v2 if a.algo >= 2 else batch_of)(len(vids), step, a.batch_size, a.seed)
        g = torch.Generator().manual_seed(a.seed * 1000003 + step)
        x0 = torch.stack([z0[i] for i in idx]).float()
        eps = torch.randn(x0.shape, generator=g)
        sig = wan.flow_sigma(torch.rand(len(idx), generator=g), shift)
        s5 = sig.view(-1, 1, 1, 1, 1)
        xs = ((1 - s5) * x0 + s5 * eps).to(dev, torch.bfloat16)
        target = (eps - x0).to(dev)
        ts = wan.expand_timestep((sig * 1000).to(dev), xs)
        c = torch.stack([emb[rows[i]["prompt_id"]] for i in idx]).to(dev, torch.bfloat16)
        w = w_all[idx].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            v = model(hidden_states=xs, timestep=ts, encoder_hidden_states=c, return_dict=False)[0]
        per = ((v.float() - target) ** 2).mean(dim=(1, 2, 3, 4))
        loss = (w * per).mean() if a.algo >= 2 else (w * per).sum() / w.sum()
        check_finite("train", step, loss=loss.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        check_finite("train", step, grad_norm=gn.item())
        opt.step()
        peak = torch.cuda.max_memory_allocated(dev) / (1 << 20) if dev.type == "cuda" else 0
        torch.save({"conf": conf, "step": step + 1, "lora": wan.lora_state(model), "opt": opt.state_dict()}, rpath + ".tmp")
        os.replace(rpath + ".tmp", rpath)
        lw.writerow([step + 1, f"{loss.item():.6f}", f"{per.mean().item():.6f}", " ".join(f"{x:.3f}" for x in sig.tolist()),
                     " ".join(vids[i] for i in idx), " ".join(f"{x:.3f}" for x in w.tolist()), a.lr, f"{time.time() - t0:.1f}", f"{peak:.0f}"])
        fl.flush()
        try:                                             # loss 곡선 갱신 (loss_curve.png, CPU, 실패해도 학습과 무관)
            from utils_local.jepa_reward.plot_loss import plot as _plot_loss
            _plot_loss(log)
        except Exception as _e:
            print(f"[plot_loss] 건너뜀: {_e}", flush=True)
        print(f"[train] step {step + 1}/{a.steps}  loss {loss.item():.4f}  (unweighted {per.mean().item():.4f})  "
              f"{time.time() - t0:.1f} s  peak {peak:.0f} MiB", flush=True)
        if a.stop_after and step + 1 >= a.stop_after and step + 1 < a.steps:
            print(f"[train] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True); return 0
    wan.save_lora(model, lora_path, conf=conf, layers=len(names), rank=a.rank)
    print(f"[Done] train -> {lora_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
