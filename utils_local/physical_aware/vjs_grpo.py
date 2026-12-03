"""Flow-GRPO (online RL) LoRA for Wan2.2-TI2V-5B with reward = exact VJS (2026-11-24, 준비만: 실행은 사용자 결정 뒤).

  python -m utils_local.physical_aware.vjs_grpo train --ckpt <Wan> --vjepa <V-JEPA 2> --prompts <DB>/record/prompts.csv --out <LoRA 폴더> \
      --record_dir <method>/record/train/rollouts --group 4 --nfe 10 --epochs 1 [--iters 0] --lr 1e-4 --rank 16 --kl 0.004 --clip 1e-4 --noise 0.7 \
      --H 256 --W 448 --T 17 --vjs_T 8 --vjs_stride 2 --vjs_batch 2 [--stop_after n]
  python -m utils_local.physical_aware.vjs_grpo cost --n_prompts 100 --group 4 --epochs 1 --gen_s 18 --vjs_s 60 --nfe 10 --nfe_ref 20 --train_s 0.6

출처 (식): Flow-GRPO — Liu et al., "Flow-GRPO: Training Flow Matching Models via Online RL", 2025 (arXiv 2505.05470), 공식 code yifan123/flow_grpo
  (sd3_sde_with_logprob.py: ODE → SDE, σ_t = a·sqrt(t/(1−t)) (t=1 이면 sigmas[1]), 평균 x + [v + σ_t²/(2t)(x + (1−t)v)]·dt, 표준편차 σ_t·sqrt(−dt);
   train: ratio = exp(logp_θ − logp_old), loss = max(−A·ratio, −A·clip(ratio, 1−ε, 1+ε)) + β_KL·‖μ_θ − μ_ref‖²/(2 std²), A = (r − mean_g)/(std_g + 1e-4)
   를 ±5 로 자름, denoising reduction (학습 rollout 은 적은 NFE), 기본 ε 1e-4, noise a 0.7). 여기서는 group = 같은 prompt 의 G 개 rollout (G 기본 4),
  reward = 정확 VJS (jepa_score.measure, 평가와 같은 T·stride center; 높을수록 좋음, --vjs_sign), ref = 같은 transformer 에서 LoRA 를 끈 것.
반복 (iteration) i = prompt 하나 (순서 = Random(seed) 로 섞은 prompt × epochs; --iters > 0 이면 앞 iters 개):
  ① rollout (no grad, LoRA 켬): seed = seed·1000003 + i·G + g 로 초기 noise·SDE noise, NFE --nfe Euler-SDE (CFG --guidance), 단계마다 (x_t, x_next, logp) 저장
  ② decode → mp4 (<record_dir>/it<i>/g<g>.mp4) → 정확 VJS (measure 를 subprocess 로; 같은 폴더 resume) → reward
  ③ advantage → 저장한 단계 전부 (--t_frac) 에서 PPO-clip + KL loss 를 G 개 rollout·단계로 평균해 한 번 update (grad accumulation), clip_grad 1.0
  저장: <record_dir>/it<i>/rollout.pt (①; LoRA step 지문 포함), rewards.json (②), <out>/resume.pt (③ 뒤; LoRA·optimizer·i), train_log.csv.
이어 하기: 같은 명령 → resume.pt 의 다음 iteration. 끊긴 iteration 은 rollout.pt·VJS 를 다시 씀 (같은 LoRA step 에서 만든 것일 때만; 아니면 다시 만듦).
conf (설정·입력 지문) 가 resume.pt 와 다르면 멈춤. 끝나면 lora.safetensors (+ .json; jepa_reward.gen --lora 로 바로 씀).
batch·진행 (2026-11-27): rollout 은 group G 개를 한 번에 (batch G), 학습은 --micro_batch 개 rollout 씩 (기본 1 = 예전 계산; 결과 같아 conf 밖),
  tqdm 막대 (iteration) + 줄마다 ETA.
multi-GPU (2026-11-27): --num_gpus N > 1 → torchrun N process. rollout g 는 rank g % N 이 만듦 (초기 noise·SDE noise 는 rollout 마다의 Generator
  (seed·1000003 + i·G + g) 라 N 과 무관; rollout 은 하나씩 (batch 1) 만들어 bf16 계산도 N·이어 하기와 무관), rollout 마다 파일 <it_dir>/rollout_g<g>.pt (N 과 무관 → 다른 N 으로 이어 하기). VJS 는 rank 0 이
  G 개 모두 재고 reward 를 broadcast. 학습 단위 (단계 k, rollout g) 를 rank 가 [r::N] 나눠 같은 가중 (1/(단계 수·G)) 으로 backward → LoRA gradient
  SUM all-reduce = N = 1 gradient. rank 0 만 resume.pt·log·LoRA, num_gpus 는 conf 밖."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time

import torch

from utils_local.common import multi_gpu as MG
from utils_local.physical_aware import vjs_triplet_ddp as DDP
from utils_local.physical_aware.vjs_triplet_progress import bar, eta, trim_log

LOG_COLS = ["iter", "prompt_id", "rewards", "adv", "loss", "policy", "kl", "ratio_mean", "grad_norm", "rollout_s", "vjs_s", "train_s", "peak_vram_mib"]


# ---------------------------------------------------------------- SDE step (Flow-GRPO 식; CPU 시험 가능)
def sigma_schedule(nfe, shift):
    """σ_0 = 1 … σ_nfe = 0, flow shift 적용 (Wan scheduler 와 같은 꼴)."""
    s = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64)
    s = shift * s / (1 + (shift - 1) * s)
    return s.float()


def sde_mean_std(x, v, sig, sig_next, sig_max, noise):
    """→ (평균, 전이 표준편차 std_t·sqrt(−dt), std_t). 공식 sd3_sde_with_logprob 과 같게 std_t = a·sqrt(σ / (1 − σ')),
    σ' = σ_max (σ = 1 일 때, 분모만) 아니면 σ. x·v [B,…], sig·sig_next 는 스칼라 (float)."""
    dt = sig_next - sig                                        # < 0
    den = 1 - (sig_max if sig >= 1.0 else sig)
    std_t = noise * math.sqrt(sig / den)
    mean = x * (1 + std_t ** 2 / (2 * sig) * dt) + v * (1 + std_t ** 2 * (1 - sig) / (2 * sig)) * dt
    return mean, std_t * math.sqrt(-dt), std_t


def gauss_logp(x_next, mean, std):
    """sample 마다 평균 log 밀도 [B] (Flow-GRPO 처럼 차원 평균)."""
    lp = -((x_next.detach() - mean) ** 2) / (2 * std ** 2) - math.log(std) - 0.5 * math.log(2 * math.pi)
    return lp.mean(dim=tuple(range(1, lp.dim())))


def advantages(r, clip_max=5.0):
    r = torch.as_tensor(r, dtype=torch.float32)
    a = (r - r.mean()) / (r.std(unbiased=False) + 1e-4)
    return a.clamp(-clip_max, clip_max)


def grpo_loss(logp, logp_old, adv, mean, mean_ref, std, clip, kl):
    """→ (loss, policy, kl 항, ratio 평균). logp·logp_old·adv [B]. std = KL 분모의 std_t (공식 train_sd3.py: ‖μ_θ − μ_ref‖² 평균 / (2 std_dev_t²))."""
    ratio = torch.exp(logp - logp_old)
    un = -adv * ratio
    cl = -adv * torch.clamp(ratio, 1 - clip, 1 + clip)
    pol = torch.maximum(un, cl).mean()
    klt = (((mean - mean_ref) ** 2).mean(dim=tuple(range(1, mean.dim()))) / (2 * std ** 2)).mean()
    return pol + kl * klt, float(pol), float(klt), float(ratio.mean())


# ---------------------------------------------------------------- 비용 추정
def cost(n_prompts, group, epochs, gen_s, vjs_s, nfe, nfe_ref, train_s, t_frac=1.0, load_min=15.0):
    """GPU 시간 (h). gen_s = NFE nfe_ref 의 영상 하나 생성 초 (decode 포함), vjs_s = 정확 VJS 하나 초, train_s = (rollout·단계) 하나의 학습 초
    (θ CFG 2 fwd + ref 2 fwd + bwd)."""
    it = n_prompts * epochs
    roll = group * gen_s * nfe / nfe_ref
    vjs = group * vjs_s
    tr = group * max(1, int(round(nfe * t_frac))) * train_s
    per = roll + vjs + tr
    return {"iters": it, "per_iter_s": per, "rollout_s": roll, "vjs_s": vjs, "train_s": tr,
            "total_h": (it * per + load_min * 60) / 3600, "vjs_frac": vjs / per}


def cmd_cost(a):
    c = cost(a.n_prompts, a.group, a.epochs, a.gen_s, a.vjs_s, a.nfe, a.nfe_ref, a.train_s, a.t_frac)
    print(json.dumps(c, indent=1))
    return 0


# ---------------------------------------------------------------- 학습 (GPU)
def read_prompts_csv(p):
    from utils_local.jepa_reward.gen import read_prompts
    return read_prompts(p)


def order(n, epochs, seed):
    out = []
    for e in range(epochs):
        idx = list(range(n)); random.Random(seed * 7919 + e).shuffle(idx); out += idx
    return out


def run_vjs(a, it_dir, mp4s, tag):
    """정확 VJS (measure subprocess; out = <it_dir>/vjs_<tag>, tag = rollout 지문 → 다른 rollout 의 점수를 쓰지 않음) → [score]."""
    from utils_local.physical_aware.b11_pairs import read_vjs, stem
    lst = os.path.join(it_dir, "list.csv")
    with open(lst + ".tmp", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video"]); [w.writerow([os.path.basename(m)]) for m in mp4s]
    os.replace(lst + ".tmp", lst)
    cmd = [sys.executable, "-m", "utils_local.jepa_score.measure", "--model_key", a.vjepa, "--T", str(a.vjs_T), "--stride", str(a.vjs_stride),
           "--window", "center", "--batch_size", str(a.vjs_batch), "--data_root", it_dir, "--list", lst, "--out", os.path.join(it_dir, f"vjs_{tag}"),
           "--save_sv", "0", "--save_emb", "0"]
    env = dict(os.environ, NUM_GPUS="1")                     # VJS 는 이 process 의 GPU 하나만 (학습 GPU 전부에 V-JEPA 를 더 띄우지 않게; Codex multigpu r1)
    if DDP.under_torchrun():
        devs = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
        lr = int(os.environ.get("LOCAL_RANK", "0"))
        if devs:
            env["CUDA_VISIBLE_DEVICES"] = devs[lr]
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"[grpo] VJS 측정 실패 rc={r.returncode} ({it_dir}; 같은 명령으로 이어서)")
    sc = read_vjs(os.path.join(it_dir, f"vjs_{tag}"))
    out = [sc.get(stem(m)) for m in mp4s]
    if any(x is None or not math.isfinite(x) for x in out):
        raise SystemExit(f"[grpo] VJS 가 비거나 유한하지 않음: {out}")
    return out


def lora_fp(tr):
    from utils_local.jepa_reward import wan
    h = hashlib.sha256()
    for k, v in sorted(wan.lora_state(tr).items()):
        h.update(k.encode()); h.update(v.float().cpu().numpy().tobytes()[:4096])
    return h.hexdigest()[:16]


def cmd_train(a, argv=None):
    from utils_local.jepa_reward import wan
    from utils_local.lora_train.losses.vjs_dpo import lora_off
    import diffusers
    if a.num_gpus > 1 and not DDP.under_torchrun():
        return DDP.launch("utils_local.physical_aware.vjs_grpo", list(argv), a.num_gpus)
    rank, world, lrank = DDP.init(a.num_gpus)
    main0 = rank == 0
    if main0:
        os.makedirs(a.out, exist_ok=True); os.makedirs(a.record_dir, exist_ok=True)
    DDP.barrier(world)
    prompts = read_prompts_csv(a.prompts)
    seq = order(len(prompts), a.epochs, a.seed)
    if a.iters > 0:
        seq = seq[:a.iters]
    conf = {k: getattr(a, k) for k in ("group", "nfe", "epochs", "iters", "lr", "rank", "kl", "clip", "noise", "guidance", "H", "W", "T", "vjs_T",
                                       "vjs_stride", "vjs_sign", "seed", "t_frac", "adv_clip", "fps")}
    if a.micro_batch != 1:                                   # 1 (기본) 이면 예전 conf 그대로; 다르면 bf16 누산 순서가 달라질 수 있어 지문에 넣음 (Codex 261127 r2)
        conf["micro_batch"] = a.micro_batch
    conf.update(ckpt_fp=wan.ckpt_fp(a.ckpt, ["transformer", "vae", "text_encoder", "tokenizer", "scheduler"]), vjepa_fp=wan.ckpt_fp(a.vjepa),
                prompts_sha=hashlib.sha256(open(a.prompts, "rb").read()).hexdigest()[:16], algo="flow_grpo_v1")
    lora_path, rpath = os.path.join(a.out, "lora.safetensors"), os.path.join(a.out, "resume.pt")
    if os.path.exists(lora_path) and os.path.exists(lora_path + ".json"):
        if json.load(open(lora_path + ".json")).get("conf") == conf:
            print(f"[grpo] 이미 끝남: {lora_path}"); DDP.finish(world); return 0
        raise SystemExit(f"[grpo] {a.out} 에 다른 설정의 LoRA 가 있음")
    dev = DDP.device(lrank) if world > 1 else torch.device("cuda")
    vae = diffusers.AutoencoderKLWan.from_pretrained(a.ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    pipe = diffusers.WanPipeline.from_pretrained(a.ckpt, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.text_encoder.to(dev)
    embs = {}
    with torch.no_grad():
        for pid, p in prompts:
            c, u = pipe.encode_prompt(p, negative_prompt=wan.NEG, do_classifier_free_guidance=True, max_sequence_length=512, device=dev)
            embs[pid] = (c.cpu(), u.cpu())
    pipe.text_encoder.to("cpu"); torch.cuda.empty_cache()
    tr, vae = pipe.transformer.to(dev), pipe.vae.to(dev)
    for prm in list(tr.parameters()) + list(vae.parameters()):
        prm.requires_grad_(False)
    torch.manual_seed(a.seed)
    names = wan.inject(tr, a.rank)
    tr.enable_gradient_checkpointing()
    params = [prm for prm in tr.parameters() if prm.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    it0, last_row = 0, None
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu", weights_only=False)
        if st["conf"] != conf:
            raise SystemExit(f"[grpo] resume.pt 설정이 다름: { {k: (st['conf'].get(k), v) for k, v in conf.items() if st['conf'].get(k) != v} }")
        tr.load_state_dict(st["lora"], strict=False); opt.load_state_dict(st["opt"]); it0 = st["iter"]
        last_row = st.get("row")
        print(f"[grpo] rank {rank}: resume.pt 에서 이어감: iteration {it0} 다음부터", flush=True)
    DDP.barrier(world)
    if main0:
        with open(os.path.join(a.out, "conf.json.tmp"), "w") as f:
            json.dump(conf, f, indent=1)
        os.replace(os.path.join(a.out, "conf.json.tmp"), os.path.join(a.out, "conf.json"))
    shift = wan.flow_shift(a.ckpt)
    sig = sigma_schedule(a.nfe, shift)
    sig_max = float(sig[1])
    n_train = max(1, int(round(a.nfe * a.t_frac)))
    mean_l = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
    std_l = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
    log = os.path.join(a.out, "train_log.csv")
    fl = lw = None
    if main0:
        if it0 == 0 and os.path.exists(log):
            os.replace(log, log + ".stale")
        trim_log(log, LOG_COLS, it0, last_row)             # resume.pt 의 iteration 까지만 (잘린 줄·뒤 행 제거, 마지막 행 복구; Codex 261127 r1)
        fl = open(log, "a", newline=""); lw = csv.writer(fl)

    def vel(x, s, c, u, grad):
        ts = wan.expand_timestep((torch.full((x.shape[0],), float(s) * 1000, device=dev)), x)
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            vc = tr(hidden_states=x.to(torch.bfloat16), timestep=ts, encoder_hidden_states=c, return_dict=False)[0].float()
            vu = tr(hidden_states=x.to(torch.bfloat16), timestep=ts, encoder_hidden_states=u, return_dict=False)[0].float()
        return vu + a.guidance * (vc - vu)

    if main0:
        print(f"[grpo] LoRA {len(names)} layer | iteration {len(seq)} (prompt {len(prompts)} × epoch {a.epochs}) group {a.group} nfe {a.nfe} "
              f"KL {a.kl} clip {a.clip} noise {a.noise} | GPU {world}", flush=True)
    pb, t_run = (bar(len(seq), it0, "grpo", "iter") if main0 else None), time.time()
    for i in range(it0, len(seq)):
        pid, ptxt = prompts[seq[i]]
        it_dir = os.path.join(a.record_dir, f"it{i:05d}"); os.makedirs(it_dir, exist_ok=True)
        c1, u1 = embs[pid]
        G = a.group
        c = c1.to(dev).expand(G, *c1.shape[1:]); u = u1.to(dev).expand(G, *u1.shape[1:])
        t0 = time.time(); torch.cuda.reset_peak_memory_stats(dev)
        fp = lora_fp(tr)
        if main0:
            os.makedirs(it_dir, exist_ok=True)
        DDP.barrier(world)
        rpg = lambda g: os.path.join(it_dir, f"rollout_g{g}.pt")      # rollout 마다 파일 (N 과 무관; 이어 하기)
        mp4s = [os.path.join(it_dir, f"g{g}.mp4") for g in range(G)]

        def ok_ro(g):
            if not (os.path.exists(rpg(g)) and os.path.exists(mp4s[g])):
                return None
            ro_ = torch.load(rpg(g), map_location="cpu", weights_only=False)
            good = ro_.get("lora_fp") == fp and ro_.get("conf") == conf and ro_.get("video_sha") == hashlib.sha256(open(mp4s[g], "rb").read()).hexdigest()[:16]
            return ro_ if good else None
        todo_g = [g for g in DDP.shard(list(range(G)), rank, world) if ok_ro(g) is None]
        if todo_g:
            tr.eval()
        for g in todo_g:                                       # rollout 하나씩 (batch 1 고정: GPU 수·이어 하기와 무관하게 같은 계산; Codex multigpu r2)
            gen = torch.Generator("cpu").manual_seed(a.seed * 1000003 + i * G + g)
            x = pipe.prepare_latents(1, tr.config.in_channels, a.H, a.W, a.T, torch.float32, dev, [gen])
            xs_, lps = [x.cpu()], []
            with torch.no_grad():
                for k in range(a.nfe):
                    v = vel(x, sig[k], c[:1], u[:1], False)
                    m, sd, _ = sde_mean_std(x, v, float(sig[k]), float(sig[k + 1]), sig_max, a.noise)
                    xn = m + sd * torch.randn(x.shape[1:], generator=gen).unsqueeze(0).to(dev)
                    lps.append(gauss_logp(xn, m, sd).cpu()); x = xn; xs_.append(x.cpu())
                frames = vae.decode((x / (1.0 / std_l) + mean_l).to(vae.dtype), return_dict=False)[0]
                vid = pipe.video_processor.postprocess_video(frames, output_type="np")
            wan.write_mp4(mp4s[g], vid[0], a.fps)
            vs = hashlib.sha256(open(mp4s[g], "rb").read()).hexdigest()[:16]
            torch.save({"lora_fp": fp, "conf": conf, "xs": torch.stack(xs_, 1)[0], "logp": torch.stack(lps, 1)[0], "prompt_id": pid, "mp4": mp4s[g],
                        "video_sha": vs}, rpg(g) + ".tmp")
            os.replace(rpg(g) + ".tmp", rpg(g))
        DDP.barrier(world)
        ros = [ok_ro(g) for g in range(G)]
        if any(r_ is None for r_ in ros):
            raise SystemExit(f"[grpo] {it_dir}: rollout 파일이 빠지거나 mp4 와 다름 (같은 명령으로 다시)")
        vsha = hashlib.sha256("".join(r_["video_sha"] for r_ in ros).encode()).hexdigest()[:16]   # G 개 영상 지문 = VJS 폴더 이름
        ro = {"xs": torch.stack([r_["xs"] for r_ in ros]), "logp": torch.stack([r_["logp"] for r_ in ros]), "mp4": mp4s, "video_sha": vsha}
        t_roll = time.time() - t0
        t1 = time.time()
        r = None
        if main0:                                              # VJS 는 rank 0 이 G 개 모두 (measure subprocess, 자기 GPU)
            r = run_vjs(a, it_dir, ro["mp4"], ro["video_sha"])
            with open(os.path.join(it_dir, "rewards.json.tmp"), "w") as f:
                json.dump({"vjs": r, "sign": a.vjs_sign, "video_sha": ro["video_sha"]}, f)
            os.replace(os.path.join(it_dir, "rewards.json.tmp"), os.path.join(it_dir, "rewards.json"))
        r = DDP.broadcast_obj(r, world)
        adv = advantages([a.vjs_sign * x for x in r], a.adv_clip).to(dev)
        t_vjs = time.time() - t1
        # ③ 학습
        t2 = time.time(); tr.train(); opt.zero_grad(set_to_none=True)
        xs = ro["xs"]; lpo = ro["logp"]
        steps = list(range(a.nfe))[:n_train]
        tot = {"loss": 0.0, "pol": 0.0, "kl": 0.0, "ratio": 0.0}
        nmb = len(steps) * G
        mb = max(1, min(a.micro_batch, G))
        units = DDP.shard([(k, g) for k in steps for g in range(G)], rank, world)   # 전체 (단계, rollout) 목록 [r::N] (N = 1 이면 전부, 예전 순서)
        for k in steps:
            mine_g = [g for kk, g in units if kk == k]
            for g0 in range(0, len(mine_g), mb):               # 같은 단계 안 자기 rollout mb 개씩
                sel_g = mine_g[g0:g0 + mb]
                sl = torch.as_tensor(sel_g) if world > 1 else slice(sel_g[0], sel_g[-1] + 1)
                xk = xs[sl, k].to(dev); xn = xs[sl, k + 1].to(dev); cg, ug = c[sl], u[sl]
                with torch.no_grad(), lora_off(tr):
                    m_ref, _, _ = sde_mean_std(xk, vel(xk, sig[k], cg, ug, False), float(sig[k]), float(sig[k + 1]), sig_max, a.noise)
                m, sd, std_t = sde_mean_std(xk, vel(xk, sig[k], cg, ug, True), float(sig[k]), float(sig[k + 1]), sig_max, a.noise)
                lp = gauss_logp(xn, m, sd)
                lo, pol, klt, rat = grpo_loss(lp, lpo[sl, k].to(dev), adv[sl], m, m_ref, std_t, a.clip, a.kl)
                if not torch.isfinite(lo):
                    raise SystemExit(f"[grpo] iteration {i}: loss 가 유한하지 않음 → resume.pt 를 건드리지 않고 멈춤")
                w = xk.shape[0] / nmb                           # grpo_loss 는 mb 안 평균 → rollout 수로 가중 (mb 와 무관하게 같은 합)
                (lo * w).backward()
                tot["loss"] += float(lo) * w; tot["pol"] += pol * w; tot["kl"] += klt * w; tot["ratio"] += rat * w
        DDP.allreduce_grads(params, world)
        if world > 1:
            tv = DDP.allreduce_sum([tot["loss"], tot["pol"], tot["kl"], tot["ratio"]], world, dev)
            tot = dict(zip(["loss", "pol", "kl", "ratio"], tv))
        try:
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        except RuntimeError as e:
            raise SystemExit(f"[grpo] iteration {i}: gradient 가 유한하지 않음 ({e})")
        opt.step()
        t_tr = time.time() - t2
        peak = torch.cuda.max_memory_allocated(dev) / 2**20
        row = [i + 1, pid, " ".join(f"{x:.4f}" for x in r), " ".join(f"{float(x):.3f}" for x in adv), f"{tot['loss']:.6g}", f"{tot['pol']:.6g}",
               f"{tot['kl']:.6g}", f"{tot['ratio']:.6f}", f"{gn:.4g}", f"{t_roll:.1f}", f"{t_vjs:.1f}", f"{t_tr:.1f}", f"{peak:.0f}"]
        if not main0:
            if a.stop_after and i + 1 == a.stop_after and i + 1 < len(seq):
                DDP.finish(world); return 0
            continue
        torch.save({"conf": conf, "iter": i + 1, "lora": wan.lora_state(tr), "opt": opt.state_dict(), "row": row}, rpath + ".tmp"); os.replace(rpath + ".tmp", rpath)
        lw.writerow(row); fl.flush()
        pb.update(1)
        print(f"[grpo] it {i + 1}/{len(seq)} {pid} VJS {[round(x, 3) for x in r]} loss {tot['loss']:.4g} kl {tot['kl']:.3g} |g| {gn:.3g} "
              f"rollout {t_roll:.0f}s vjs {t_vjs:.0f}s train {t_tr:.0f}s peak {peak:.0f} MiB  {eta(t_run, i + 1, it0, len(seq))}", flush=True)
        if a.stop_after and i + 1 == a.stop_after and i + 1 < len(seq):   # == : 이미 지난 중단 지점은 다시 멈추지 않음 (Codex 261127 r1)
            print(f"[grpo] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True); pb.close(); DDP.finish(world); return 0
    if not main0:
        DDP.finish(world); return 0
    pb.close()
    wan.save_lora(tr, lora_path, conf=conf, layers=len(names), rank=a.rank, method="vjs_flow_grpo")
    print(f"[Done] grpo -> {lora_path}", flush=True)
    DDP.finish(world)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("train")
    s.add_argument("--ckpt", required=True); s.add_argument("--vjepa", required=True); s.add_argument("--prompts", required=True)
    s.add_argument("--out", required=True); s.add_argument("--record_dir", required=True)
    s.add_argument("--group", type=int, default=4); s.add_argument("--nfe", type=int, default=10); s.add_argument("--epochs", type=int, default=1)
    s.add_argument("--iters", type=int, default=0); s.add_argument("--lr", type=float, default=1e-4); s.add_argument("--rank", type=int, default=16)
    s.add_argument("--kl", type=float, default=0.004); s.add_argument("--clip", type=float, default=1e-4); s.add_argument("--noise", type=float, default=0.7)
    s.add_argument("--guidance", type=float, default=5.0); s.add_argument("--H", type=int, default=480); s.add_argument("--W", type=int, default=832)
    s.add_argument("--T", type=int, default=97); s.add_argument("--fps", type=int, default=24)   # 기본 = shell 이 넘기는 480×832×97 (VJS T16 s6 창에 맞음; Codex 261127 r2)
    s.add_argument("--vjs_T", type=int, default=16); s.add_argument("--vjs_stride", type=int, default=6); s.add_argument("--vjs_batch", type=int, default=2)
    s.add_argument("--vjs_sign", type=float, default=1.0); s.add_argument("--seed", type=int, default=0); s.add_argument("--t_frac", type=float, default=1.0)
    s.add_argument("--adv_clip", type=float, default=5.0); s.add_argument("--stop_after", type=int, default=0)
    s.add_argument("--micro_batch", type=int, default=1, help="학습 때 한 번에 넣는 rollout 수 (1..group; 결과와 무관)")
    MG.add_args(s)
    s = sub.add_parser("cost")
    s.add_argument("--n_prompts", type=int, default=100); s.add_argument("--group", type=int, default=4); s.add_argument("--epochs", type=int, default=1)
    s.add_argument("--gen_s", type=float, required=True); s.add_argument("--vjs_s", type=float, required=True); s.add_argument("--nfe", type=int, default=10)
    s.add_argument("--nfe_ref", type=int, default=20); s.add_argument("--train_s", type=float, required=True); s.add_argument("--t_frac", type=float, default=1.0)
    a = ap.parse_args(argv)
    if a.cmd == "train" and a.T % 4 != 1:
        raise SystemExit("[grpo] --T 는 4k+1 (Wan2.2 VAE 시간 압축 4)")
    if a.cmd == "train" and (a.nfe < 2 or not (math.isfinite(a.noise) and a.noise > 0) or not (0 < a.t_frac <= 1) or a.clip <= 0 or a.kl < 0):
        raise SystemExit("[grpo] --nfe ≥ 2, 0 < --noise (유한), 0 < --t_frac ≤ 1, --clip > 0, --kl ≥ 0")
    if a.cmd == "train" and (a.T - 1) < (a.vjs_T - 1) * a.vjs_stride:   # VJS 창이 영상 길이 안에 들어가야 (마지막 frame 반복 방지; Codex 261127 r1)
        raise SystemExit(f"[grpo] --T {a.T} 가 VJS 창 ((vjs_T−1)·vjs_stride + 1 = {(a.vjs_T - 1) * a.vjs_stride + 1}) 보다 짧음 → --T·--vjs_T·--vjs_stride 를 맞추기")
    if a.cmd == "train" and a.group < 2:
        raise SystemExit("[grpo] --group ≥ 2 (group 안 advantage)")
    if a.cmd == "train":
        return cmd_train(a, list(sys.argv[1:] if argv is None else argv))
    return cmd_cost(a)


if __name__ == "__main__":
    raise SystemExit(main())
