"""[phyco] S2: VLM judge reward 를 미분해 Wan2.2-TI2V-5B LoRA 에 직접 역전파 (DRaFT-K, K=1; PhyCo Stage 2 의 우리 판).

step 마다 (pair = (prompt, seed), global batch --batch_size 개):
  ① LoRA 를 켠 채 nfe−1 step rollout (no_grad, CFG)
  ② 마지막 step: x̂0 = x_t − σ v_θ(x_t)  (v_θ 는 ④ 에서 grad 로 다시 계산)
  ③ g = ∂L/∂x̂0: Wan VAE decode (no_grad) → frame --n_frames 장 (처음·끝 포함 고르게, judge 학습과 같은 고르기) →
     judge (Qwen2.5-VL + LoRA, 고정) 의 r_q = ζ_yes − ζ_no, L = −Σ_q w_q log σ(r_q) (PhyCo Eq. 1) → ∂L/∂frames (autograd) →
     wan_decode_vjp (jepa_grad; latent frame 하나씩, clamp_grad·frame_repeat=sum) → ∂L/∂x̂0 의 근사: Wan VAE 의 causal cache 를 통한
     gradient (뒤 frame 이 앞 latent 에 기대는 길) 는 버림 (vd_jepa B3b·aux 와 같은 stop-gradient 근사; 정확한 VJP 가 아님 → 논문 방법에 적음)
     (transformer 는 이동안 CPU 로 — --offload_transformer)
  ④ v_θ.backward(−σ·∂L/∂x̂0 / B)  (x̂0 = x_t − σv 의 chain rule) → clip 1.0 → AdamW.
질문: pc = qwen_judge.PC_QUESTION (가중 --w_pc), sa = "Does this video show: <prompt>?" (가중 --w_sa; 0 이면 안 씀) — 정지 영상·
  내용 붕괴 같은 reward hacking 을 막는 의미 항.
--num_gpus N: torchrun N process, global batch 의 자리 j 를 rank j % N 이 맡음; 각 pair 는 따로 (micro batch 1) rollout ·
  noise = Generator(seed of pair) → 항목 값이 N 과 무관, gradient all_reduce 합 / B → 같은 update (float 합 순서 차이만).
출력: <out>/lora.safetensors (+ .json; jepa_reward.gen --lora 로 바로 씀, 끝났을 때만), <out>/resume.pt (step 마다),
  <record>/train_log.csv (step, prompt_ids, seeds, r_pc, r_sa, loss, sigma, grad_norm, sec, peak_vram_mib), <record>/conf.json.
이어 하기: 같은 명령 → resume.pt 의 다음 step (설정이 다르면 멈춤). --stop_after n: 시험용.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from utils_local.jepa_reward import jepa_grad as JG
from utils_local.jepa_reward import wan
from utils_local.jepa_reward.gen import read_prompts
from utils_local.phyco import qwen_judge as QJ
from utils_local.phyco.judge_eval import lora_fp
from utils_local.phyco.judge_train import dist_env, perm_seq

RESUME_KEYS = ("ckpt", "prompts_sha", "limit_prompts", "n_seeds", "seed0", "steps", "batch_size", "lr", "rank", "H", "W", "T", "nfe",
               "guidance", "seed", "n_frames", "rh", "rw", "gen_fps", "w_pc", "w_sa", "judge_fp", "init_lora_fp", "ckpt_fp")


def sa_question(prompt):
    return f"Does this video show the following: \"{prompt.strip()}\"? Answer Yes or No."


def frame_pick(n_dec, n):
    return np.linspace(0, n_dec - 1, num=n).round().astype(np.int64).tolist()


def relaunch(argv, n, module):
    import subprocess
    rest, skip = [], False
    for t in argv:
        if skip:
            skip = False; continue
        if t == "--num_gpus":
            skip = True; continue
        if t.startswith("--num_gpus="):
            continue
        rest.append(t)
    port = 29500 + int(hashlib.sha256(" ".join(argv).encode()).hexdigest()[:4], 16) % 1000
    return subprocess.call([sys.executable, "-m", "torch.distributed.run", f"--master_port={port}", f"--nproc_per_node={n}",
                            "-m", module, *rest, "--num_gpus", "1", "--_ddp", "1"])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--judge_ckpt", required=True); ap.add_argument("--judge_lora", default="")
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True); ap.add_argument("--record", required=True)
    ap.add_argument("--init_lora", default="", help="S1 SFT LoRA 에서 시작 (같은 rank)")
    ap.add_argument("--limit_prompts", type=int, default=0); ap.add_argument("--n_seeds", type=int, default=1); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100); ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--H", type=int, default=256); ap.add_argument("--W", type=int, default=448); ap.add_argument("--T", type=int, default=33)
    ap.add_argument("--nfe", type=int, default=20); ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--n_frames", type=int, default=16); ap.add_argument("--rh", type=int, default=252); ap.add_argument("--rw", type=int, default=448)
    ap.add_argument("--gen_fps", type=float, default=24.0, help="생성 영상 fps (Wan2.2 = 24): judge 시간 간격 spg 계산"); ap.add_argument("--w_pc", type=float, default=1.0); ap.add_argument("--w_sa", type=float, default=0.5)
    ap.add_argument("--offload_transformer", type=int, default=0); ap.add_argument("--stop_after", type=int, default=0)
    ap.add_argument("--num_gpus", type=int, default=int(os.environ.get("NUM_GPUS", "1")))
    ap.add_argument("--_ddp", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    from utils_local.phyco.qwen_judge import check_out
    check_out(a.out, "out")
    check_out(a.record, "record")
    if a.num_gpus > 1 and not a._ddp:
        return relaunch(argv, a.num_gpus, "utils_local.phyco.draft_vlm")
    if a.T % 4 != 1:
        raise SystemExit(f"[draft_vlm] --T {a.T}: Wan2.2 는 T = 4k+1")
    ws, rk = dist_env(); main0 = rk == 0
    if ws > 1:
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0"))); dist.init_process_group("nccl")
    conf = {k: getattr(a, k) for k in RESUME_KEYS if hasattr(a, k)}
    conf.update(ckpt=os.path.basename(os.path.normpath(a.ckpt)), prompts_sha=hashlib.sha256(open(a.prompts, "rb").read()).hexdigest()[:16],
                judge_fp=lora_fp(a.judge_lora), judge_ckpt_fp=wan.ckpt_fp(a.judge_ckpt),
                init_lora_fp=(wan.file_fp(a.init_lora) if a.init_lora else "none"),
                ckpt_fp=wan.ckpt_fp(a.ckpt, ["transformer", "vae", "text_encoder", "tokenizer", "scheduler"]), loss="-sum w log sigmoid(r)",
                draft_k=1, decode_vjp="per_latent_frame_stopgrad_cache")
    lora_path = os.path.join(a.out, "lora.safetensors"); rpath = os.path.join(a.out, "resume.pt")
    if os.path.exists(lora_path + ".json") and os.path.exists(lora_path):
        old = json.load(open(lora_path + ".json")).get("conf") or {}
        if old == conf:
            if main0:
                print(f"[draft_vlm] 이미 끝남: {lora_path}")
            return 0
        raise SystemExit(f"[draft_vlm] {a.out} 에 다른 설정의 LoRA: { {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} }")
    if main0:
        os.makedirs(a.out, exist_ok=True); os.makedirs(a.record, exist_ok=True)
    prompts = read_prompts(a.prompts)
    if a.limit_prompts:
        prompts = prompts[:a.limit_prompts]
    pairs = [(pid, p, a.seed0 + s) for pid, p in prompts for s in range(a.n_seeds)]
    ptext = dict(prompts)
    dev = torch.device("cuda")
    import diffusers
    vae = diffusers.AutoencoderKLWan.from_pretrained(a.ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    pipe = diffusers.WanPipeline.from_pretrained(a.ckpt, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.text_encoder.to(dev)
    embs = {}
    with torch.no_grad():
        for pid, p in prompts:
            c, u = pipe.encode_prompt(p, negative_prompt=wan.NEG, do_classifier_free_guidance=True, max_sequence_length=512, device=dev)
            embs[pid] = (c.cpu(), u.cpu())
    pipe.text_encoder.to("cpu"); pipe.text_encoder = None; torch.cuda.empty_cache()
    tr, vae = pipe.transformer.to(dev), pipe.vae.to(dev)
    for prm in list(tr.parameters()) + list(vae.parameters()):
        prm.requires_grad_(False)
    torch.manual_seed(a.seed)
    if a.init_lora:
        names = wan.load_lora(tr, a.init_lora, a.rank)
    else:
        names = wan.inject(tr, a.rank)
    tr.enable_gradient_checkpointing()
    params = [prm for prm in tr.parameters() if prm.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    jd = QJ.Judge(a.judge_ckpt, lora=a.judge_lora or None, device=str(dev), rh=a.rh, rw=a.rw)
    jmodel = jd.model
    try:
        jmodel.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        jmodel.train()                                       # checkpointing 은 train 모드에서만 → dropout 은 모두 끔 (judge 고정)
        for m in jmodel.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
    except Exception as e:                                   # noqa: BLE001
        print(f"[draft_vlm] judge gradient checkpointing 못 켬: {e}", flush=True)
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
    step0, resume_row = 0, None
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu", weights_only=False)
        if st["conf"] != conf:
            raise SystemExit(f"[draft_vlm] resume.pt 설정이 다름: { {k: (st['conf'].get(k), v) for k, v in conf.items() if st['conf'].get(k) != v} }")
        tr.load_state_dict(st["lora"], strict=False); opt.load_state_dict(st["opt"]); step0 = st["step"]
        resume_row = st.get("log_row")
        if main0:
            print(f"[draft_vlm] resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    log = os.path.join(a.record, "train_log.csv")
    if main0:
        with open(os.path.join(a.record, "conf.json"), "w") as f:
            json.dump({"conf": conf, "num_gpus": ws, "pairs": len(pairs), "lora_layers": len(names)}, f, indent=1)
        if os.path.exists(log):                               # resume: step0 뒤 줄은 버림
            rows = list(csv.reader(open(log)))
            keep = [rows[0]] + [r for r in rows[1:] if r and r[0].isdigit() and int(r[0]) <= step0]
            with open(log + ".tmp", "w", newline="") as f:
                csv.writer(f).writerows(keep)
            os.replace(log + ".tmp", log)
        new = not os.path.exists(log)
        fl = open(log, "a", newline=""); lw = csv.writer(fl)
        if new:
            lw.writerow(["step", "prompt_ids", "seeds", "r_pc", "r_sa", "loss", "sigma", "grad_norm", "sec", "peak_vram_mib"]); fl.flush()
        if resume_row and not any(r and r[0] == str(step0) for r in csv.reader(open(log))):
            lw.writerow(resume_row); fl.flush()                 # resume.pt 저장 뒤 log 쓰기 전에 끊긴 step 의 줄을 되살림
    from utils_local.common.progress import pbar
    bar = pbar(total=a.steps, desc="[draft_vlm]", unit="step") if main0 else None
    if bar is not None:
        bar.update(step0)

    def vel(x, ts, c, u, grad):
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            vc = tr(hidden_states=x.to(torch.bfloat16), timestep=ts, encoder_hidden_states=c, return_dict=False)[0].float()
            vu = tr(hidden_states=x.to(torch.bfloat16), timestep=ts, encoder_hidden_states=u, return_dict=False)[0].float()
        return vu + a.guidance * (vc - vu)

    qs_w = [(QJ.PC_QUESTION, a.w_pc, "pc")] + ([(None, a.w_sa, "sa")] if a.w_sa > 0 else [])
    for step in range(step0, a.steps):
        t0 = time.time(); torch.cuda.reset_peak_memory_stats(dev)
        gb = [pairs[i] for i in perm_seq(len(pairs), step * a.batch_size, a.batch_size, a.seed, 3)]
        mine = [b for j, b in enumerate(gb) if j % ws == rk]
        opt.zero_grad(set_to_none=True)
        stat = torch.zeros(3, device=dev)                     # r_pc 합, r_sa 합, loss 합
        logs = []
        for pid, ptxt, sd in mine:                            # micro batch 1 (항목 값이 N·batch 모양과 무관)
            c, u = embs[pid][0].to(dev), embs[pid][1].to(dev)
            pipe.scheduler.set_timesteps(a.nfe, device=dev)
            tsteps = pipe.scheduler.timesteps
            x = pipe.prepare_latents(1, tr.config.in_channels, a.H, a.W, a.T, torch.float32, dev, [torch.Generator("cpu").manual_seed(sd)])
            seq = x.shape[2] * (x.shape[3] // 2) * (x.shape[4] // 2)
            for i in range(a.nfe - 1):
                ts = tsteps[i].float().expand(1, seq)
                x = pipe.scheduler.step(vel(x, ts, c, u, False), tsteps[i], x, return_dict=False)[0]
            sigma = float(pipe.scheduler.sigmas[a.nfe - 1])
            ts = tsteps[a.nfe - 1].float().expand(1, seq)
            with torch.no_grad():
                x0 = x - sigma * vel(x, ts, c, u, False)
            if a.offload_transformer:
                tr.to("cpu"); torch.cuda.empty_cache()
            try:
                with torch.no_grad():
                    vid = vae.decode(x0 * std + mean).sample            # [1, 3, Tdec, H, W] in [-1,1] (clamp 됨)
                n_dec = vid.shape[2]
                idx = frame_pick(n_dec, a.n_frames)
                fr = ((vid[:, :, idx] + 1) / 2).clamp(0, 1).permute(0, 2, 1, 3, 4).contiguous().requires_grad_(True)
                del vid
                questions = [[q if q is not None else sa_question(ptext[pid]) for q, _, _ in qs_w]]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zy, zn = jd.logits_pair(jmodel, fr, questions, spg=[QJ.spg_of(n_dec, a.gen_fps, a.n_frames)])
                r = (zy - zn)[0]                                        # [Q]
                w = torch.tensor([wq for _, wq, _ in qs_w], device=dev)
                L = -(w * F.logsigmoid(r)).sum()
                gpix = torch.autograd.grad(L, fr)[0]                    # ∂L/∂frames ([0,1])
                del fr, zy, zn
                g = JG.wan_decode_vjp(vae, x0, gpix, mean, std, idx, clamp_grad=True, frame_repeat="sum")   # ∂L/∂x̂0
            finally:
                if a.offload_transformer:
                    tr.to(dev)
            v = vel(x, ts, c, u, True)
            if not (torch.isfinite(g).all() and math.isfinite(float(L))):
                raise SystemExit(f"[draft_vlm] step {step + 1}: 유한하지 않은 L/g → 멈춤 (resume.pt 는 step {step})")
            v.backward(-sigma * g / a.batch_size)                       # ∂L/∂v = −σ ∂L/∂x̂0
            del v, g
            rp = float(r[0]); rs = float(r[1]) if len(qs_w) > 1 else float("nan")
            stat += torch.tensor([rp, 0.0 if math.isnan(rs) else rs, float(L)], device=dev)
            logs.append((pid, sd, rp, rs))
        if ws > 1:
            import torch.distributed as dist
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
            dist.all_reduce(stat)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(gn):
            raise SystemExit(f"[draft_vlm] step {step + 1}: grad norm {gn} → 멈춤")
        opt.step()
        if main0:
            peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20
            B = a.batch_size
            row = [step + 1, " ".join(b[0] for b in gb), " ".join(str(b[2]) for b in gb), f"{float(stat[0]) / B:.4f}",
                   f"{float(stat[1]) / B:.4f}" if len(qs_w) > 1 else "", f"{float(stat[2]) / B:.4f}", f"{sigma:.4f}", f"{gn:.4g}",
                   f"{time.time() - t0:.1f}", f"{peak:.0f}"]
            torch.save({"conf": conf, "step": step + 1, "lora": wan.lora_state(tr), "opt": opt.state_dict(), "log_row": row}, rpath + ".tmp")
            os.replace(rpath + ".tmp", rpath)
            lw.writerow(row); fl.flush()
            bar.update(1); bar.set_postfix(r_pc=f"{float(stat[0]) / B:.2f}", loss=f"{float(stat[2]) / B:.3f}")
        if ws > 1:
            import torch.distributed as dist
            dist.barrier()
        if a.stop_after and step + 1 >= a.stop_after and step + 1 < a.steps:
            if main0:
                print(f"[draft_vlm] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True)
            if ws > 1:
                import torch.distributed as dist
                dist.destroy_process_group()
            return 0
    if main0:
        bar.close()
        wan.save_lora(tr, lora_path, conf=conf, layers=len(names), rank=a.rank, method="phyco_draft_vlm")
        print(f"[Done] draft_vlm -> {lora_path}", flush=True)
    if ws > 1:
        import torch.distributed as dist
        dist.barrier(); dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
