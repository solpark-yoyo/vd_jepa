"""offline 그룹 상대 선호 학습 ("실영상 DB 로 GRPO", 2026-11-25): caption 하나 = 실영상 K 개 그룹, VJS advantage 로 LoRA (Wan2.2-TI2V-5B).

  python -m utils_local.physical_aware.vjs_group_train --ckpt <Wan> --data <group cache> --out <LoRA 폴더> --steps 200 --groups_per_step 1 \
      --lr 5e-5 --rank 16 --seed 0 --beta 5000 [--loss adv|pl] [--stop_after n]

식 (미리 정함; Diffusion-DPO 를 K 개로 넓힌 것, ref = 같은 transformer 의 LoRA off):
  그룹 안 K 개 latent x_i 에 같은 ε·σ (group 마다) → e_θ(x_i) = mean_{C,F,H,W} (v_θ(x_i,t) − (ε − x_i))², e_ref(x_i) 같은 식 (no grad).
  implicit reward r_i = −(β/2)·(e_θ(x_i) − e_ref(x_i))  (Diffusion-DPO 의 inside 와 같은 꼴: K=2 이면 inside = r_w − r_l).
  advantage A_i = (s_i − mean_g s) / (std_g s + 1e-4), s_i = vjs_sign·VJS_i (GRPO 의 그룹 정규화; ±5 로 자름).
  --loss adv (기본): L = −(1/K) Σ_i logσ( A_i · (r_i − mean_j r_j) )   — 각 항이 −logσ 라 bounded gradient (|∂L/∂r_i| ≤ (1/K)(|A_i| + mean_j |A_j|) ≤ 2·5/K),
      K=2 (A = ±1) 이면 −logσ((r_w − r_l)/2) 꼴 = β/2 를 쓴 Diffusion-DPO. θ = ref 에서 L = log 2.
  --loss pl: Plackett–Luce listwise (VJS 내림차순 π): L = −Σ_{j<K} [ r_{π_j} − logsumexp_{k≥j} r_{π_k} ] / (K−1)  (K=2 이면 Diffusion-DPO 그대로).
  KL·β: β 가 원 모델 (ref) 에서 멀어지는 정도를 묶음 (Diffusion-DPO 와 같음; 별도 KL 항 없음).
  무작위 대조 (grpo_random): group cache 의 vjs 를 그룹 안에서 섞은 판 (vjs_triplet_real groups --shuffle) → 같은 코드.
data: <data>/manifest.json {"groups": [id …]} + <id>.pt {"x": [K, C, F, H, W] bf16, "vjs": [K], "prompt_embeds": [L, D], "stems": [...]} (vjs_triplet_real groups).
나머지 틀 (LoRA 주입·AdamW wd 0·clip 1.0·σ = flow_sigma(rand, shift)·resume.pt·train_log.csv·conf 지문·lora.safetensors) 은 b12_train 과 같음.
batch·진행·이어 하기 (2026-11-27): --groups_per_step = step 당 그룹 수, --micro_batch = 한 번의 transformer 호출에 넣는 그룹 안 latent 수
  (기본 1 = 예전과 같은 계산; K 이하, 메모리가 되면 K), tqdm 막대 (stdout, TP_TQDM_INTERVAL 초) + 줄마다 ETA, --save_every N step 마다 resume.pt
  (LoRA·optimizer·step; ε·σ·그룹 순서는 (seed, step) 로 정해져 RNG 상태가 따로 필요 없음) — 끊기면 마지막 저장 step 다음부터, log 는 그 step 까지로 정리.
  multi-GPU (2026-11-27): --num_gpus N > 1 → torchrun N process (vjs_triplet_ddp). step 의 그룹·ε·σ 는 N = 1 과 같은 순서로 모든 rank 가 만들고,
  (그룹, 영상) 단위를 rank r 이 [r::N] 맡음; 그룹 손실은 다른 rank 의 오차를 all-reduce 로 모은 상수와 함께 계산해 자기 오차로만 backward →
  LoRA gradient SUM all-reduce = N = 1 gradient. rank 0 만 resume.pt·log·LoRA, num_gpus 는 conf 밖.
  --save_every 는 결과와 무관해 conf 밖. --micro_batch 는 수식은 같지만 bf16 연산 꼴이 달라질 수 있어 1 이 아니면 conf 에 넣음 (다른 값끼리 섞어 이어 하지 않음)."""
import argparse
import csv
import hashlib
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from utils_local.common import multi_gpu as MG
from utils_local.physical_aware import vjs_triplet_ddp as DDP
from utils_local.physical_aware.vjs_triplet_progress import bar, eta, trim_log

from utils_local.jepa_reward import wan
from utils_local.jepa_reward.train import batch_of_v2
from utils_local.lora_train.losses.vjs_dpo import flow_err, lora_off
from utils_local.lora_train.train import conf_diff

COLS = ["step", "groups", "sigma", "loss", "acc", "r_spread", "err_theta", "err_ref", "grad_norm", "sec", "peak_vram_mib"]


def advantages(s, clip=5.0):
    s = torch.as_tensor(s, dtype=torch.float32)
    return ((s - s.mean()) / (s.std(unbiased=False) + 1e-4)).clamp(-clip, clip)


def group_loss(err, ref, vjs, beta, kind="adv", sign=1.0):
    """err·ref [K] (θ·ref 오차), vjs [K] → (loss, 통계). r = −β/2 (err − ref)."""
    r = -0.5 * beta * (err - ref.detach())
    s = sign * torch.as_tensor(vjs, dtype=torch.float32, device=r.device)
    if kind == "adv":
        A = advantages(s).to(r.device)
        z = A * (r - r.mean())
        loss = -F.logsigmoid(z).mean()
        acc = float((z > 0).float()[A != 0].mean()) if bool((A != 0).any()) else float("nan")
    elif kind == "pl":
        order = torch.argsort(s, descending=True)
        rr = r[order]
        terms = [rr[j] - torch.logsumexp(rr[j:], 0) for j in range(len(rr) - 1)]
        loss = -torch.stack(terms).mean()
        acc = float((rr[0] > rr[1:].max()).float())   # 동점 (θ = ref) 은 실패로
    else:
        raise SystemExit(f"[group] 모르는 --loss {kind}")
    return loss, {"acc": acc, "r_spread": float((r.max() - r.min()).detach())}


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2); ap.add_argument("--groups_per_step", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=5000.0); ap.add_argument("--loss", default="adv", choices=["adv", "pl"])
    ap.add_argument("--vjs_sign", type=float, default=1.0); ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--stop_after", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--micro_batch", type=int, default=1, help="한 transformer 호출의 latent 수 (그룹 안; 1 = 예전 계산)")
    ap.add_argument("--save_every", type=int, default=1, help="N step 마다 resume.pt (마지막 step 은 항상)")
    MG.add_args(ap)
    return ap


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    if a.num_gpus > 1 and not DDP.under_torchrun():
        return DDP.launch("utils_local.physical_aware.vjs_group_train", argv, a.num_gpus)
    rank, world, lrank = DDP.init(a.num_gpus)
    main0 = rank == 0
    if not (math.isfinite(a.beta) and a.beta > 0):
        raise SystemExit("[group] β 는 양수")
    if a.micro_batch < 1 or a.save_every < 1 or a.groups_per_step < 1:
        raise SystemExit("[group] --micro_batch·--save_every·--groups_per_step 는 1 이상")
    man = json.load(open(os.path.join(a.data, "manifest.json")))
    gids = man.get("groups") or []
    if not gids:
        raise SystemExit(f"[group] {a.data} 에 그룹이 없음")
    if main0:
        os.makedirs(a.out, exist_ok=True)
    DDP.barrier(world)
    shift = a.shift or wan.flow_shift(a.ckpt)
    fsha = [[g, hashlib.sha256(open(os.path.join(a.data, g + ".pt"), "rb").read()).hexdigest()[:16]] for g in gids]
    conf = json.loads(json.dumps({"loss": f"group_{a.loss}", "steps": a.steps, "groups_per_step": a.groups_per_step, "lr": a.lr, "rank": a.rank, "seed": a.seed,
                                  "beta": a.beta, "vjs_sign": a.vjs_sign, "shift": shift, "ref": "lora_off", "err": "mean_CFHW((v-(eps-x0))^2)",
                                  "ident": {"ckpt": wan.ckpt_fp(a.ckpt, ["transformer", "scheduler"]), "data": fsha}}))
    if a.micro_batch != 1:                                   # 1 (기본) 이면 예전 conf 그대로; 다르면 bf16 연산 꼴이 달라 지문에 넣음 (Codex 261127 r2)
        conf["micro_batch"] = a.micro_batch
    lora_path, rpath = os.path.join(a.out, "lora.safetensors"), os.path.join(a.out, "resume.pt")
    if os.path.exists(lora_path + ".json"):
        old = json.load(open(lora_path + ".json")).get("conf") or {}
        if old != conf:
            raise SystemExit(f"[group] {a.out} 에 다른 설정의 LoRA: {conf_diff(old, conf)}")
        if os.path.exists(lora_path):
            print(f"[group] 이미 끝남: {lora_path}"); DDP.finish(world); return 0
    data = [torch.load(os.path.join(a.data, g + ".pt"), map_location="cpu", weights_only=False) for g in gids]
    bad = [g for g, d in zip(gids, data) if (man.get("src") or {}).get(g) != d.get("fp")]
    if bad:                                                # manifest 와 그룹 파일이 어긋나면 (cache 재생성 중 중단) 멈춤 (Codex r7)
        raise SystemExit(f"[group] manifest 와 그룹 파일 지문이 다름 {len(bad)} 개 (예 {bad[:3]}) → vjs_triplet_real groups 를 다시")
    K = data[0]["x"].shape[0]
    if any(d["x"].shape != data[0]["x"].shape for d in data) or K < 2:
        raise SystemExit("[group] 그룹 latent 꼴이 다르거나 K < 2")
    dev = DDP.device(lrank, a.device) if world > 1 else torch.device(a.device)
    tr = wan.load_transformer(a.ckpt, dev)
    for p in tr.parameters():
        p.requires_grad_(False)
    torch.manual_seed(a.seed)
    names = wan.inject(tr, a.rank)
    tr.enable_gradient_checkpointing()
    params = [p for p in tr.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    step0, last_row = 0, None
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu", weights_only=False)
        if st["conf"] != conf:
            raise SystemExit(f"[group] resume.pt 설정이 다름: {conf_diff(st['conf'], conf)}")
        tr.load_state_dict(st["lora"], strict=False); opt.load_state_dict(st["opt"]); step0 = st["step"]; last_row = st.get("row")
        print(f"[group] rank {rank}: resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    DDP.barrier(world)
    log = os.path.join(a.out, "train_log.csv")
    fl = lw = None
    if main0:
        with open(os.path.join(a.out, "conf.json.tmp"), "w") as f:
            json.dump(conf, f, indent=1)
        os.replace(os.path.join(a.out, "conf.json.tmp"), os.path.join(a.out, "conf.json"))
        if step0 == 0 and os.path.exists(log):
            os.replace(log, log + ".stale")
        trim_log(log, COLS, step0, last_row)             # resume.pt 의 step 까지만 (잘린 줄·저장 뒤 다시 할 step 의 행을 뺌)
        fl = open(log, "a", newline=""); lw = csv.writer(fl)

    def errs(xt, sig, c, tgt, grad):
        """K 개 latent 를 micro_batch 개씩 → 오차 [K]."""
        return torch.cat([flow_err(fwd(xt[k:k + a.micro_batch], sig[k:k + a.micro_batch], c[k:k + a.micro_batch], grad), tgt[k:k + a.micro_batch])
                          for k in range(0, xt.shape[0], a.micro_batch)])

    def fwd(xt, s, c, grad):
        ts = wan.expand_timestep((s * 1000).to(dev), xt)
        with torch.set_grad_enabled(grad), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            return tr(hidden_states=xt.to(torch.bfloat16), timestep=ts, encoder_hidden_states=c, return_dict=False)[0].float()

    if main0:
        print(f"[group] loss {a.loss} β {a.beta} | LoRA {len(names)} layer | 그룹 {len(data)} × K {K} | steps {a.steps} × {a.groups_per_step} 그룹 | GPU {world}",
              flush=True)
    tr.train()
    pb, t_run = (bar(a.steps, step0, "group train", "step") if main0 else None), time.time()
    for step in range(step0, a.steps):
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        idx = batch_of_v2(len(data), step, a.groups_per_step, a.seed)
        g = torch.Generator().manual_seed(a.seed * 1000003 + step)
        opt.zero_grad(set_to_none=True)
        tot, accs, spr, ets, ers, sigs = 0.0, [], [], [], [], []
        mine = set(DDP.shard([(p_, k_) for p_ in range(len(idx)) for k_ in range(K)], rank, world))   # (그룹 자리, 영상) 단위
        for p_, gi in enumerate(idx):
            d = data[gi]
            x0 = d["x"].float()
            eps = torch.randn(x0.shape[1:], generator=g).expand_as(x0).contiguous()      # 그룹 안 같은 ε·σ
            sig = wan.flow_sigma(torch.rand(1, generator=g), shift).expand(K).contiguous()
            x0, eps, sig = x0.to(dev), eps.to(dev), sig.to(dev)
            s5 = sig.view(-1, *([1] * (x0.dim() - 1)))
            xt = (1 - s5) * x0 + s5 * eps
            c = d["prompt_embeds"].to(dev, torch.bfloat16).unsqueeze(0).expand(K, *d["prompt_embeds"].shape)
            if world == 1:                                   # N = 1: 예전 계산 그대로
                with torch.no_grad(), lora_off(tr):
                    ref = errs(xt, sig, c, eps - x0, False)
                err = errs(xt, sig, c, eps - x0, True)
            else:                                            # 자기 영상만 forward, 나머지 오차는 다른 rank 값 (상수)
                ks = [k_ for k_ in range(K) if (p_, k_) in mine]
                if ks:
                    kk = torch.as_tensor(ks, device=dev)
                    with torch.no_grad(), lora_off(tr):
                        ref_l = errs(xt[kk], sig[kk], c[kk], (eps - x0)[kk], False)
                    err_l = errs(xt[kk], sig[kk], c[kk], (eps - x0)[kk], True)
                else:
                    ref_l = err_l = torch.zeros(0, device=dev)
                ref = DDP.gather_fill(ref_l, ks, K, world, dev).detach()
                err = DDP.gather_fill(err_l, ks, K, world, dev)
            lo, st = group_loss(err, ref, d["vjs"], a.beta, a.loss, a.vjs_sign)
            if not torch.isfinite(lo):
                raise SystemExit(f"[group] step {step + 1}: loss 가 유한하지 않음 → resume.pt 를 건드리지 않고 멈춤")
            if lo.requires_grad:
                (lo / len(idx)).backward()
            tot += float(lo) / len(idx); accs.append(st["acc"]); spr.append(st["r_spread"]); ets.append(float(err.mean())); ers.append(float(ref.mean()))
            sigs.append(float(sig[0]))
        DDP.allreduce_grads(params, world)
        try:
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        except RuntimeError as e:
            raise SystemExit(f"[group] step {step + 1}: gradient 가 유한하지 않음 ({e})")
        opt.step()
        peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0
        row = [step + 1, " ".join(gids[i] for i in idx), " ".join(f"{x:.3f}" for x in sigs), f"{tot:.6f}", f"{sum(accs) / len(accs):.3f}",
               f"{sum(spr) / len(spr):.4g}", f"{sum(ets) / len(ets):.5f}", f"{sum(ers) / len(ers):.5f}", f"{gn:.4g}", f"{time.time() - t0:.1f}", f"{peak:.0f}"]
        last = step + 1 == a.steps or (a.stop_after and step + 1 == a.stop_after)
        if not main0:
            if a.stop_after and step + 1 == a.stop_after and step + 1 < a.steps:
                DDP.finish(world); return 0
            continue
        if (step + 1) % a.save_every == 0 or last:            # 저장 뒤에 log (log 가 resume.pt 보다 앞서지 않게)
            torch.save({"conf": conf, "step": step + 1, "lora": wan.lora_state(tr), "opt": opt.state_dict(), "row": row}, rpath + ".tmp")
            os.replace(rpath + ".tmp", rpath)
        lw.writerow(row); fl.flush()
        pb.update(1)
        print(f"[group] step {step + 1}/{a.steps}  loss {tot:.4f}  acc {row[4]}  r spread {row[5]}  |g| {gn:.3g}  {row[9]} s  peak {peak:.0f} MiB  "
              f"{eta(t_run, step + 1, step0, a.steps)}", flush=True)
        if a.stop_after and step + 1 == a.stop_after and step + 1 < a.steps:
            print(f"[group] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True); pb.close(); DDP.finish(world); return 0
    if not main0:
        DDP.finish(world); return 0
    pb.close()
    wan.save_lora(tr, lora_path, conf=conf, layers=len(names), rank=a.rank, method=f"vjs_group_{a.loss}")
    print(f"[Done] vjs_group_train -> {lora_path}", flush=True)
    DDP.finish(world)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
