"""B3b: JEPA-SCORE (js_gd 근사) 를 미분 가능한 loss 로 LoRA 에 직접 역전파 (DRaFT-K 꼴, K=1). B3 (reward-weighted, 미분 없음) 와 비교용.

step 마다:
  ① prompt·seed (step 으로 정해짐) 로 LoRA 를 켠 채 nfe−1 step 까지 생성 (no_grad, CFG)
  ② 마지막 step t 에서 v_θ = CFG(transformer(x_t)) 를 grad 로, x̂0 = x_t − σ v_θ
  ③ g = ∂S_k/∂x̂0 (jepa_grad: Wan VAE decode → frame 0,2,…,14 → V-JEPA 2 → rSVD top-k S_k, envelope gradient;
     transformer 는 이동안 CPU 로 — --offload_transformer)
  ④ loss = −sign·S_k → v_θ.backward(sign·σ·g) (x̂0 = x_t − σ v 의 chain rule; ③ 과 ④ 를 나눠 메모리 peak 는 둘 중 큰 쪽)
  ⑤ clip → AdamW step.  S_k 는 정확 JEPA-SCORE (1024 개 합) 가 아니라 위쪽 k 개 singular value 의 근사.
출력 (<out>): train_log.csv (step, prompt_id, seed, S_k, sigma, grad_norm, sec, peak_vram_mib), resume.pt (step 마다), lora.safetensors (+ .json;
  jepa_reward.gen --lora 로 바로 씀, 같은 LoRA 형식). 이어 하기: 같은 명령 → resume.pt 의 다음 step (설정이 다르면 멈춤). --stop_after n: 시험용.
batch: --batch_size n 개 (prompt, seed) 를 한 rollout 으로.
--algo (2026-11-17 Codex r1 수정의 판 구분; conf 에 "algo" 등으로 남아 옛 resume.pt·lora 와 섞이지 않음):
  2 (기본): JEPA frame = aux.frame_index(실제 decode 길이, --jepa_T, --jepa_stride) (평가 measure 의 center·stride 와 같은 frame;
     예전엔 0,2,…,2(T−1) 고정이라 평가와 다른 구간이고 짧은 영상에서 범위를 넘음); wan_decode_vjp(clamp_grad=True, frame_repeat="sum") (공식 decode clamp 미분·반복 frame gradient 합; aux 와 같음);
     σ = scheduler.sigmas[nfe−1] (정수 timestep/1000 이 아님); LoRA 초기화 전 torch.manual_seed(seed); conf 에 ckpt_fp·vjepa_fp.
  1: 2026-11-17 전 판 그대로 (끝난 B3b·B5 vjs_draft 재현용; conf 가 옛 것과 같음).
  두 판 모두: S_k·gradient·grad norm 이 유한하지 않으면 update·저장 전에 멈춤. train_conf.json (sign 등; plot_loss 가 loss = −sign·S_k 로 그림)."""
import argparse
import csv
import json
import os
import time

import torch

from utils_local.jepa_reward import jepa_grad as JG
from utils_local.jepa_reward import wan
from utils_local.jepa_reward.aux import frame_index, jepa_grad_x0
from utils_local.jepa_reward.gen import read_prompts
from utils_local.jepa_reward.train import ALGO, check_finite

RESUME_KEYS = ("ckpt", "prompts_sha", "limit_prompts", "n_seeds", "seed0", "steps", "batch_size", "lr", "rank", "H", "W", "T", "nfe",
               "guidance", "k", "p", "q", "sign", "jepa_T", "seed")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--vjepa", required=True); ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--limit_prompts", type=int, default=0)
    ap.add_argument("--n_seeds", type=int, default=2); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2); ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--H", type=int, default=256); ap.add_argument("--W", type=int, default=448); ap.add_argument("--T", type=int, default=17)
    ap.add_argument("--nfe", type=int, default=20); ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--p", type=int, default=2); ap.add_argument("--q", type=int, default=1)
    ap.add_argument("--sign", type=float, default=1.0, help="+1 = JEPA-SCORE 를 올리도록 학습"); ap.add_argument("--jepa_T", type=int, default=8)
    ap.add_argument("--offload_transformer", type=int, default=1); ap.add_argument("--stop_after", type=int, default=0)
    ap.add_argument("--jepa_stride", type=int, default=2, help="algo 2: 평가 (measure --stride) 와 같은 값")
    ap.add_argument("--algo", type=int, default=ALGO, choices=[1, 2], help="2 = 2026-11-17 수정판 (기본), 1 = 옛 판 재현")
    a = ap.parse_args(argv)
    import hashlib
    os.makedirs(a.out, exist_ok=True)
    conf = {k: getattr(a, k) for k in RESUME_KEYS if hasattr(a, k)}
    conf.update(ckpt=os.path.basename(os.path.normpath(a.ckpt)), prompts_sha=hashlib.sha256(open(a.prompts, "rb").read()).hexdigest()[:16])
    if a.algo >= 2:
        conf.update(algo=a.algo, jepa_stride=a.jepa_stride, frame_pick="center_stride", clamp_grad="decoder", frame_repeat="sum",
                    sigma_src="scheduler.sigmas", ckpt_fp=wan.ckpt_fp(a.ckpt, ["transformer", "vae", "text_encoder", "tokenizer", "scheduler"]),
                    vjepa_fp=wan.ckpt_fp(a.vjepa))
    lora_path = os.path.join(a.out, "lora.safetensors"); rpath = os.path.join(a.out, "resume.pt")
    if a.T % 4 != 1:
        raise SystemExit(f"[draft] --T {a.T}: Wan2.2 는 T = 4k+1 (VAE 시간 압축 4) 이어야 생성 (gen.py) 과 같은 길이")
    if os.path.exists(lora_path + ".json") and os.path.exists(lora_path):
        if json.load(open(lora_path + ".json")).get("conf") == conf:
            print(f"[draft] 이미 끝남: {lora_path}"); return 0
        old = json.load(open(lora_path + ".json")).get("conf") or {}
        raise SystemExit(f"[draft] {a.out} 에 다른 설정의 LoRA 가 있음 ({ {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} })"
                         + (" — 2026-11-17 전 판 (algo 없음): 그 결과를 다시 쓰려면 --algo 1, 새 판은 다른 --out" if "algo" not in old else ""))

    prompts = read_prompts(a.prompts)
    if a.limit_prompts:
        prompts = prompts[:a.limit_prompts]
    pairs = [(pid, p, a.seed0 + s) for pid, p in prompts for s in range(a.n_seeds)]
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
    pipe.text_encoder.to("cpu"); torch.cuda.empty_cache()
    tr, vae = pipe.transformer.to(dev), pipe.vae.to(dev)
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
            raise SystemExit(f"[draft] resume.pt 설정이 다름: { {k: (st['conf'].get(k), v) for k, v in conf.items() if st['conf'].get(k) != v} }"
                             + (" — 옛 판 (algo 없음) 의 resume.pt: 이어 가려면 --algo 1" if "algo" not in st["conf"] else ""))
        tr.load_state_dict(st["lora"], strict=False); opt.load_state_dict(st["opt"]); step0 = st["step"]
        print(f"[draft] resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    with open(os.path.join(a.out, "train_conf.json.tmp"), "w") as f:     # resume 조건을 통과한 뒤에만 (plot_loss 의 sign)
        json.dump({"kind": "draft", "sign": a.sign, "conf": conf}, f, indent=1)
    os.replace(os.path.join(a.out, "train_conf.json.tmp"), os.path.join(a.out, "train_conf.json"))
    print(f"[draft] LoRA {len(names)} layer, params {sum(x.numel() for x in params) / 1e6:.2f} M, pairs {len(pairs)}, steps {a.steps}, "
          f"k {a.k} sign {a.sign}", flush=True)
    log = os.path.join(a.out, "train_log.csv"); new = not os.path.exists(log)
    fl = open(log, "a", newline=""); lw = csv.writer(fl)
    if new:
        lw.writerow(["step", "prompt_ids", "seeds", "S_k", "sigma", "grad_norm", "sec", "peak_vram_mib"]); fl.flush()
    idx_fr = list(range(0, 2 * a.jepa_T, 2))

    def vel(x, ts, c, u, grad):
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            vc = tr(hidden_states=x.to(torch.bfloat16), timestep=ts, encoder_hidden_states=c, return_dict=False)[0].float()
            vu = tr(hidden_states=x.to(torch.bfloat16), timestep=ts, encoder_hidden_states=u, return_dict=False)[0].float()
        return vu + a.guidance * (vc - vu)

    for step in range(step0, a.steps):
        t0 = time.time(); torch.cuda.reset_peak_memory_stats(dev)
        batch = [pairs[(step * a.batch_size + j) % len(pairs)] for j in range(a.batch_size)]
        c = torch.cat([embs[b[0]][0] for b in batch]).to(dev); u = torch.cat([embs[b[0]][1] for b in batch]).to(dev)
        pipe.scheduler.set_timesteps(a.nfe, device=dev)
        tsteps = pipe.scheduler.timesteps
        x = pipe.prepare_latents(len(batch), tr.config.in_channels, a.H, a.W, a.T, torch.float32, dev,
                                 [torch.Generator("cpu").manual_seed(b[2]) for b in batch])
        seq = x.shape[2] * (x.shape[3] // 2) * (x.shape[4] // 2)
        tr.eval()
        for i in range(a.nfe - 1):                                    # ① rollout (no grad)
            ts = tsteps[i].float().expand(len(batch), seq)
            x = pipe.scheduler.step(vel(x, ts, c, u, False), tsteps[i], x, return_dict=False)[0]
        tr.train()
        t_last = tsteps[a.nfe - 1]
        sigma = float(pipe.scheduler.sigmas[a.nfe - 1]) if a.algo >= 2 else float(t_last) / 1000.0
        ts = t_last.float().expand(len(batch), seq)
        with torch.no_grad():
            x0_val = x - sigma * vel(x, ts, c, u, False)
        if a.offload_transformer:                                     # ③ g = ∂S_k/∂x̂0 (transformer 없이)
            tr.to("cpu"); torch.cuda.empty_cache()
        if a.algo >= 2:                                               # 평가와 같은 center·stride frame (실제 decode 길이)
            idx_fr = frame_index((x.shape[2] - 1) * 4 + 1, a.jepa_T, a.jepa_stride)
        try:
            S, g, sv = jepa_grad_x0(vae, vj, x0_val, idx_fr, mean, std, a.k, a.p, a.q,
                                    torch.Generator(device=dev).manual_seed(a.seed * 100003 + step), a.algo)
        finally:
            if a.offload_transformer:
                tr.to(dev)
        v = vel(x, ts, c, u, True)                                    # ② ④ v_θ 로 역전파: ∂(−sign·S)/∂v = sign·σ·g
        opt.zero_grad(set_to_none=True)
        check_finite("draft", step, S_k=float(S.sum()), dS_dx0=float(g.abs().sum()))
        v.backward(a.sign * sigma * g / len(batch))
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        check_finite("draft", step, grad_norm=gn)
        opt.step()
        peak = torch.cuda.max_memory_allocated(dev) / 2**20
        torch.save({"conf": conf, "step": step + 1, "lora": wan.lora_state(tr), "opt": opt.state_dict()}, rpath + ".tmp")
        os.replace(rpath + ".tmp", rpath)
        lw.writerow([step + 1, " ".join(b[0] for b in batch), " ".join(str(b[2]) for b in batch), " ".join(f"{float(s):.4f}" for s in S),
                     f"{sigma:.4f}", f"{gn:.4g}", f"{time.time() - t0:.1f}", f"{peak:.0f}"]); fl.flush()
        try:                                             # loss 곡선 갱신 (loss_curve.png, CPU, 실패해도 학습과 무관)
            from utils_local.jepa_reward.plot_loss import plot as _plot_loss
            _plot_loss(log)
        except Exception as _e:
            print(f"[plot_loss] 건너뜀: {_e}", flush=True)
        print(f"[draft] step {step + 1}/{a.steps}  S_k {[round(float(s), 3) for s in S]}  grad_norm {gn:.3g}  {time.time() - t0:.1f} s  "
              f"peak {peak:.0f} MiB", flush=True)
        del v, g
        if a.stop_after and step + 1 >= a.stop_after and step + 1 < a.steps:
            print(f"[draft] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True); return 0
    wan.save_lora(tr, lora_path, conf=conf, layers=len(names), rank=a.rank, method="draft_k1_jepa_rsvd")
    print(f"[Done] draft -> {lora_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
