"""x_t (video latent) 까지 흘린 VJS loss gradient: 근사 방법 대 정확 (방향·VRAM·시간). 2026-11-24 사용자 지시
("x_t → x_{0|t} → loss = aprx_VJS, loss 의 grad 를 x_t 까지").

  python -m utils_local.physical_aware.vjs_latent_grad_bench run --ckpt <Wan2.2-TI2V-5B-Diffusers> --vjepa <vjepa2 dir> --prompts <txt>
      --prompt_ids 0,3,6,9 --seed 0 --H 256 --W 448 --T 17 --nfe 20 --sigmas 0.8,0.5,0.2 --methods exact,mfree,rsvd_k128
      --record_dir <record>
  python -m utils_local.physical_aware.vjs_latent_grad_bench table --rows <record>/rows.jsonl --out_dir <eval> --keys <record>/keys.json --methods …

사슬 (Wan2.2 flow matching, cond 만 = CFG 없이 미분; 생성 x0 는 CFG --guidance 로 만듦):
  x0 = Wan 생성 latent (no_grad, nfe 단계) → σ 마다 scheduler 의 (t_i, σ_i) 를 고르고 x_t = (1 − σ_i) x0 + σ_i ε (ε = seed)
  → v = transformer(x_t, t_i) → x̂0 = x_t − σ_i v → VAE decode → 가운데 창 frame (jepa_T, jepa_stride) → V-JEPA 2 → loss = VJS (방법마다)
  → ∂loss/∂x̂0 (vjs_guidance_gen.vjs_grad 와 같은 VJP: clamp 마스크·반복 frame 합·wan_decode_vjp) → ∂loss/∂x_t = autograd(x̂0, x_t, ∂loss/∂x̂0).
  계산 순서 (메모리): ① x̂0 를 no_grad 로 → ② ∂loss/∂x̂0 (방법) → ③ transformer forward 를 grad 로 다시 → backward. 같은 값 (재계산).
  peak VRAM 은 방법마다 ①–③ 전체 (transformer·VAE 가중치가 GPU 에 있는 채로). exact 는 --exact_offload 1 이면 ② 동안 transformer 를 CPU 로
  (정확값 계산용; 그 VRAM 은 표에 '(offload)' 로 따로) — 끄면 A6000 48 GB 에서 OOM 이 날 수 있음 (그 자체가 결과: 실패 행).
방법 (vjs_grad_bench 와 같은 정의, LayerNorm 영방향 제거): exact · mfree · eig_n<n> · rsvd_k<k>.
표: (영상, σ) 마다 exact 대비 cos(∂/∂x_t), cos(∂/∂x̂0), 크기 비, peak VRAM (전체·② 단계), 시간. 방법·σ 별 평균.
이어 하기: rows.jsonl 의 (key, method) 중 ok 인 것은 건너뜀; 정확값은 record/ref/<key>.pt. 조건 (condition.json: 인자·code·가중치 지문) 이 다르면 멈춤.
batch = (영상, σ) 하나씩 (방법마다 전체 사슬을 따로 재야 peak 가 섞이지 않음).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

from tqdm import tqdm

from utils_local.physical_aware import vjs_grad_bench as GB

EPS = GB.EPS


def vjs_grad_x(method, vj, xj, a, dev, nv, gen):
    """V-JEPA 입력 xj [1, T, 3, 256, 256] (detach) → (loss 값, ∂loss/∂xj)."""
    from utils_local.jepa_reward import jepa_grad as JG
    from utils_local.jepa_score import vjepa2_score as V
    with JG.math_sdpa():
        if method == "exact":
            J = V.batched_jacobian(vj, xj, chunk=a.jac_chunk)[0]
            S, g, _ = GB.exact_grad_from_J(vj, JG.embed, xj, J, ref_chunk=a.ref_chunk, n=nv)
            del J
            return S, g
        if method == "mfree" or method.startswith("eig_n"):
            A = GB.gram_cpu_J(vj, xj, a.jac_chunk, dev)
            if method == "mfree":
                S, g, _ = GB.eig_terms_grad(vj, JG.embed, xj, A, None, 1.0, ref_chunk=a.ref_chunk, n=nv)
            else:
                lam = GB.eig_without_null(A, nv)[0].clamp_min(0.0)
                kk = int((lam.sqrt() > EPS).sum()); n = min(int(method[5:]), kk)
                pick = torch.randperm(kk, generator=torch.Generator().manual_seed(a.seed))[:n].to(dev)
                S, g, _ = GB.eig_terms_grad(vj, JG.embed, xj, A, pick, kk / n, ref_chunk=a.ref_chunk, n=nv)
            del A
            return S, g
        if method.startswith("rsvd_k"):
            S, g, _ = JG.rsvd_topk_grad(vj, xj, k=int(method[6:]), p=a.p, q=a.q, gen=gen, eps_fd=a.eps_fd)
            return float(S[0]), g
    raise SystemExit(f"[latent_bench] 모르는 방법 {method}")


def grad_x0(method, vae, vj, x0hat, idx, mean, std, a, dev, nv, gen, vae_vjp=None):
    """x̂0 [1, C, F, h, w] → (loss, ∂loss/∂x̂0, VJS 단계 peak MiB).
    --vae_vjp full (기본; Codex r1 CRITICAL): ⓐ decode (no_grad) → V-JEPA 입력 gradient (방법) → ⓑ decode 를 grad 로 다시 해서 VAE 전체를 거슬러
      (causal cache 경로 포함; decoder 안의 clamp 미분 = 포화 pixel 0). frame: vjs_guidance_gen.vjs_grad 와 같은 latent frame 별 VJP (cache 경로 끊김)."""
    from utils_local.jepa_reward import jepa_grad as JG
    from utils_local.lora_train.losses.aprx_vjs import clamp_frames
    if (vae_vjp or a.vae_vjp) == "full":
        x0hat = x0hat.detach()
        with torch.no_grad():
            vid = vae.decode(x0hat * std + mean).sample
            xj = JG.preprocess_diff(clamp_frames(vid, idx)[0])
        del vid
        torch.cuda.synchronize(); pk0 = torch.cuda.max_memory_allocated() / 2**20; torch.cuda.reset_peak_memory_stats()   # decode peak 보존 (Codex r2)
        S, gx = vjs_grad_x(method, vj, xj.float(), a, dev, nv, gen)
        torch.cuda.synchronize(); pk = max(pk0, torch.cuda.max_memory_allocated() / 2**20)
        del xj
        zr = x0hat.clone().requires_grad_(True)
        with torch.enable_grad():
            vid = vae.decode(zr * std + mean).sample
            xj = JG.preprocess_diff(clamp_frames(vid, idx)[0])
            g = torch.autograd.grad((xj * gx.to(xj.dtype)).sum(), zr)[0]
        del vid, xj, zr
        return S, g, pk
    return _grad_x0_frame(method, vae, vj, x0hat, idx, mean, std, a, dev, nv, gen)


def _grad_x0_frame(method, vae, vj, x0hat, idx, mean, std, a, dev, nv, gen):
    """옛 경로 (latent frame 별 VJP, causal cache 를 통한 gradient 는 버림 = vjs_guidance_gen 의 근사)."""
    from utils_local.jepa_reward import jepa_grad as JG
    from utils_local.lora_train.losses.aprx_vjs import clamp_frames, merge_repeated
    x0hat = x0hat.detach()
    with torch.no_grad():
        vid = vae.decode(x0hat * std + mean).sample
    fr, cmask = clamp_frames(vid, idx)
    fr.requires_grad_(True)
    del vid
    with torch.enable_grad():
        xj = JG.preprocess_diff(fr)
    torch.cuda.synchronize(); pk0 = torch.cuda.max_memory_allocated() / 2**20; torch.cuda.reset_peak_memory_stats()
    S, gx = vjs_grad_x(method, vj, xj.detach().float(), a, dev, nv, gen)
    torch.cuda.synchronize(); pk = max(pk0, torch.cuda.max_memory_allocated() / 2**20)
    with torch.enable_grad():
        gpix = torch.autograd.grad((xj * gx.to(xj.dtype)).sum(), fr)[0] * cmask
    gu, iu = merge_repeated(gpix, idx)
    g = JG.wan_decode_vjp(vae, x0hat, gu, mean, std, iu, clamp_grad=True, frame_repeat="sum")
    return S, g, pk


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_inside_workdir(path):
    """결과는 ROOT/workdir 안에만 (Codex r1)."""
    wd = os.path.realpath(os.path.join(ROOT, "workdir"))
    rp = os.path.realpath(path)
    if not (rp == wd or rp.startswith(wd + os.sep)):
        raise SystemExit(f"[latent_bench] {path} 가 workdir 밖 ({rp})")


def stride_index(n, T, stride):
    """가운데 창에서 정확히 stride 간격의 frame T 개 (Codex r2: aux.frame_index 는 n ≤ T·stride 일 때 고르게 펴서 간격이 섞임). 모자라면 멈춤."""
    span = (T - 1) * stride + 1
    if n < span:
        raise SystemExit(f"[latent_bench] frame {n} 개로 T {T} × stride {stride} 를 못 고름")
    s0 = (n - span) // 2
    return [s0 + i * stride for i in range(T)]


def wan_fingerprint(ckpt):
    """config 들 (scheduler·tokenizer 포함) 의 sha + 가중치 파일의 이름·크기 (전체 sha 는 느린 디스크에서 수십 분이라 크기로; Codex r1)."""
    out = {}
    for root, _, files in os.walk(ckpt):
        for f in sorted(files):
            pth = os.path.join(root, f); rel = os.path.relpath(pth, ckpt)
            if f.endswith((".json", ".txt", ".model")):
                out[rel] = GB.file_sha(pth)[:16]
            elif f.endswith((".safetensors", ".bin", ".pt", ".pth")):
                out[rel] = os.path.getsize(pth)
    return out


def _dep_modules():
    """결과에 영향을 주는 code (Codex r2): 이 파일·bench·V-JEPA·Wan·VAE VJP·frame·전처리."""
    from utils_local.jepa_reward import jepa_grad as JG, wan
    from utils_local.jepa_score import vjepa2_score as V, vjepa2_torch as VT
    from utils_local.lora_train.losses import aprx_vjs
    from utils_local.physical_aware import vjs_guidance_gen as VG
    from utils_local.jepa_reward import aux
    return (sys.modules[__name__], GB, JG, wan, V, VT, aprx_vjs, VG, aux)


def _lib_versions():
    out = {"torch": torch.__version__}
    for name in ("diffusers", "transformers"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out


def check_no_symlink(*paths):
    for p in paths:
        if os.path.islink(p):
            raise SystemExit(f"[latent_bench] {p} 가 symlink (workdir 밖으로 쓸 수 있음; Codex r2)")


def split_method(m):
    """'<방법>@frame' = 그 방법을 latent frame 별 VAE VJP (aprx_vjs_loss·vjs_guidance 와 같은 cache 끊긴 근사) 로 → (방법, vae_vjp 또는 None)."""
    return (m[:-6], "frame") if m.endswith("@frame") else (m, None)


def check_methods(s):
    ms = [m.strip() for m in s.split(",") if m.strip()]
    if not ms:
        raise SystemExit("[latent_bench] 방법이 비었음")
    for m0 in ms:
        m = split_method(m0)[0]
        if m0 == "exact@frame":
            raise SystemExit("[latent_bench] exact 는 기준이라 @frame 없이")
        if m in ("exact", "mfree"):
            continue
        p = next((p for p in ("rsvd_k", "eig_n") if m.startswith(p)), None)
        if p is None or not m[len(p):].isdigit() or int(m[len(p):]) <= 0:
            raise SystemExit(f"[latent_bench] 모르는 방법 {m!r} (exact, mfree, eig_n<n>, rsvd_k<k>)")
    if len(set(ms)) != len(ms) or (ms and ms[0] != "exact"):
        raise SystemExit("[latent_bench] 방법은 겹치지 않게, exact 가 맨 앞")
    return ms


def gen_latent(tr, sched, z, pe, ne, nfe, cfg, expand, tdtype):
    """vjs_guidance_gen.denoise 의 guidance 없는 판 (같은 timestep·CFG·scheduler 순서), 입력 dtype 만 tdtype 로."""
    dev = z.device
    sched.set_timesteps(nfe, device=dev)
    mask = torch.ones(z.shape, dtype=torch.float32, device=dev)
    for t in tqdm(sched.timesteps, desc="생성", unit="step", leave=False, **GB.TQ):
        x_in = z.to(tdtype)
        ts = (mask[0][0][:, ::2, ::2] * t).flatten().unsqueeze(0) if expand else t.expand(1)
        with torch.no_grad():
            v = tr(hidden_states=x_in, timestep=ts, encoder_hidden_states=pe, attention_kwargs=None, return_dict=False)[0]
            if cfg > 1.0:
                vu = tr(hidden_states=x_in, timestep=ts, encoder_hidden_states=ne, attention_kwargs=None, return_dict=False)[0]
                v = vu + cfg * (v - vu)
        z = sched.step(v.float(), t, z, return_dict=False)[0]
    return z.detach()


def cmd_run(a):
    import fcntl
    from utils_local.jepa_reward import gen as G, wan
    from utils_local.jepa_reward import jepa_grad as JG
    from utils_local.jepa_score.measure import model_fingerprint
    from utils_local.lora_train.losses.aprx_vjs import _sdp_flags, _set_sdp
    from utils_local.physical_aware import vjs_guidance_gen as VG

    methods = check_methods(a.methods)
    check_inside_workdir(a.record_dir)
    if not torch.cuda.is_available():
        raise SystemExit("[latent_bench] GPU 가 없음")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.record_dir, exist_ok=True)
    from utils_local.common import multi_gpu as MG, shard as SH
    parent = a.num_gpus > 1
    if parent:
        MG.check_num_gpus(a.num_gpus); sid, ns = 0, 1
    else:
        sid, ns = a.shard_id, a.num_shards; SH.check_shard(sid, ns)
    lockf = GB.take_lock(a.record_dir, sid, ns, "latent_bench")
    if lockf is None:
        return 2
    held = GB.gpu_locks(a.gpu_lock_dir, MG.check_num_gpus(a.num_gpus), "latent_bench") if ns == 1 else []
    ref_dir = os.path.join(a.record_dir, "ref")
    check_no_symlink(ref_dir, os.path.join(a.record_dir, "rows.jsonl"), os.path.join(a.record_dir, "condition.json"), os.path.join(a.record_dir, "keys.json"))
    os.makedirs(ref_dir, exist_ok=True)
    prompts = G.read_prompts(a.prompts)
    pids = [int(x) for x in a.prompt_ids.split(",")]
    if any(i < 0 or i >= len(prompts) for i in pids) or len(set(pids)) != len(pids):
        raise SystemExit(f"[latent_bench] --prompt_ids 범위 (0–{len(prompts) - 1}), 겹침 없음")
    sigmas = [float(s) for s in a.sigmas.split(",")]
    if any(not 0 < s < 1 for s in sigmas):
        raise SystemExit("[latent_bench] σ 는 (0, 1)")
    cond = {k: getattr(a, k) for k in ("H", "W", "T", "nfe", "guidance", "seed", "jepa_T", "jepa_stride", "jac_chunk", "ref_chunk",
                                       "p", "q", "eps_fd", "exact_offload", "prompt_ids", "sigmas")}
    cond.update({"prompts_sha": GB.file_sha(a.prompts)[:16], "vjepa_fp": model_fingerprint(a.vjepa),
                 "wan_fp": wan_fingerprint(a.ckpt), "vae_vjp": a.vae_vjp,
                 "code": {os.path.basename(m.__file__): GB.file_sha(m.__file__)[:16] for m in _dep_modules()},
                 "libs": _lib_versions(), "frame_idx": "aux.frame_index",
                 "gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__, "tf32": False, "null_proj": True, "cfg_in_grad": False})
    cpath = os.path.join(a.record_dir, "condition.json")
    if os.path.exists(cpath):
        old = json.load(open(cpath))
        if old != cond:
            diff = sorted(k for k in set(old) | set(cond) if old.get(k) != cond.get(k))
            print(f"[latent_bench] {cpath} 의 설정이 지금과 다름 ({diff}) → 섞지 않고 멈춤", file=sys.stderr)
            return 2
    elif ns > 1:
        print(f"[latent_bench] worker 인데 {cpath} 가 없음 → 멈춤", file=sys.stderr); return 2
    else:
        GB.write_json(cpath, cond)
    all_keys = [f"p{i:02d}_s{a.seed}_sig{s:.6f}" for i in pids for s in sigmas]
    if len(set(all_keys)) != len(all_keys):
        raise SystemExit("[latent_bench] σ 가 겹침")
    if ns == 1:
        GB.write_json(os.path.join(a.record_dir, "keys.json"), all_keys)
    rows_path = os.path.join(a.record_dir, "rows.jsonl")
    if ns == 1:
        k = GB.merge_parts(rows_path)
        if k:
            print(f"[latent_bench] 남은 shard 조각 {k} 개를 rows.jsonl 에 합침", flush=True)
    out_rows = SH.part_path(rows_path, sid, ns)
    check_no_symlink(out_rows)
    GB.repair_tail(out_rows)

    def done_set():
        d = {(r["key"], r["method"]) for r in GB.all_rows(rows_path) if r.get("ok")}
        return {(k, m) for k, m in d if m != "exact" or os.path.exists(os.path.join(ref_dir, f"{k}.pt"))}
    done = done_set()
    pids = SH.shard_items(pids, sid, ns)                                      # prompt k → GPU k % N (x0·ε seed 는 prompt·σ 에만 달림)
    keys = [f"p{i:02d}_s{a.seed}_sig{s:.6f}" for i in pids for s in sigmas]   # prompt 번호를 그대로 (100 이상도; Codex r3)
    todo = [(k, m) for k in keys for m in methods if (k, m) not in done]
    print(f"[latent_bench] (영상, σ) {len(keys)}{f' (shard {sid}/{ns})' if ns > 1 else ''} × 방법 {len(methods)} → {len(todo)} 남음", flush=True)
    if not todo:
        return 0
    if parent:
        GB.check_shard_paths(rows_path, os.path.join(a.record_dir, "log"), "latent_bench")
        tot = len(all_keys) * len(methods)
        rc = MG.run_on_gpus("utils_local.physical_aware.vjs_latent_grad_bench", a.argv, a.num_gpus, os.path.join(a.record_dir, "log"),
                            done_fn=lambda: len({x for x in done_set() if x[0] in set(all_keys) and x[1] in set(methods)}), total=tot,
                            desc=f"latent_bench ×{a.num_gpus}gpu")
        k = GB.merge_parts(rows_path)
        print(f"[latent_bench] worker rc {rc}, 조각 {k} 개 합침", flush=True)
        return rc

    pipe = wan.load_pipeline(a.ckpt, None, None, cpu_offload=False, device="cpu")
    tr, vae, sched = pipe.transformer, pipe.vae, pipe.scheduler
    tr.requires_grad_(False); vae.requires_grad_(False)                         # 입력 x_t 의 gradient 만 (가중치 grad 없음)
    sdp = _sdp_flags(); vj = JG.load_vjepa2(a.vjepa, dev); _set_sdp(sdp)
    nv = GB.null_vec(vj).to(dev)
    from utils_local.jepa_reward.aux import frame_index
    idx = frame_index(a.T, a.jepa_T, a.jepa_stride)                            # aprx_vjs_loss·vjs_guidance 와 같은 frame (Codex r3; r2 의 고정 stride 대신)
    tdtype = tr.patch_embedding.weight.dtype                                   # 입력 dtype (첫 parameter 는 fp32 로 남은 것일 수 있음; GPU3 시험 11-27)
    if pipe.text_encoder is not None:
        pipe.text_encoder.to(dev)
    embs = {}
    with torch.no_grad():
        for i in pids:
            pe, ne = pipe.encode_prompt(prompt=[prompts[i][1]], negative_prompt=[wan.NEG], do_classifier_free_guidance=a.guidance > 1.0,
                                        num_videos_per_prompt=1, max_sequence_length=512, device=dev)
            embs[i] = (pe.to(tdtype).cpu(), ne.to(tdtype).cpu() if ne is not None else None)
    if pipe.text_encoder is not None:
        pipe.text_encoder.to("cpu"); torch.cuda.empty_cache()
    tr.to(dev); vae.to(dev)
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
    expand = pipe.config.expand_timesteps
    n_fail = 0
    pbar = tqdm(total=len(todo), desc="latent_bench (영상σ, 방법)", unit="item", **GB.TQ)
    with open(out_rows, "a") as fr:
        def put(row):
            fr.write(json.dumps(row) + "\n"); fr.flush(); os.fsync(fr.fileno()); pbar.update(1)

        for i in pids:
            mine_k = [k for k in keys if k.startswith(f"p{i:02d}_") and any((k, m) not in done for m in methods)]
            if not mine_k:
                continue
            pe = embs[i][0].to(dev); ne = embs[i][1].to(dev) if embs[i][1] is not None else None
            z = pipe.prepare_latents(1, tr.config.in_channels, a.H, a.W, a.T, torch.float32, dev, [torch.Generator("cpu").manual_seed(a.seed)])
            x0 = gen_latent(tr, sched, z, pe, ne, a.nfe, a.guidance, expand, tdtype)   # 생성 latent (no_grad)
            x0 = x0.detach()
            sched.set_timesteps(a.nfe, device=dev)
            steps = [int(np.argmin([abs(float(x) - s) for x in sched.sigmas[:-1]])) for s in sigmas]
            if len(set(steps)) != len(steps):
                raise SystemExit(f"[latent_bench] σ {sigmas} 가 같은 scheduler 단계 {steps} 로 겹침 (Codex r2)")
            for s in sigmas:
                key = f"p{i:02d}_s{a.seed}_sig{s:.6f}"
                if key not in mine_k:
                    continue
                j = int(np.argmin([abs(float(x) - s) for x in sched.sigmas[:-1]]))
                sig, t = float(sched.sigmas[j]), sched.timesteps[j]
                eps = torch.randn(x0.shape, generator=torch.Generator("cpu").manual_seed(a.seed * 1000 + j), dtype=torch.float32).to(dev)
                xt = ((1 - sig) * x0 + sig * eps).detach()
                mask = torch.ones(xt.shape, dtype=torch.float32, device=dev)
                ts = (mask[0][0][:, ::2, ::2] * t).flatten().unsqueeze(0) if expand else t.expand(1)
                rpath = os.path.join(ref_dir, f"{key}.pt")
                ref = torch.load(rpath, map_location=dev) if os.path.exists(rpath) else None
                for m in methods:
                    if (key, m) in done:
                        continue
                    if m != "exact" and ref is None:
                        print(f"[latent_bench] {key}: 정확값 없음 → 이 (영상, σ) 의 나머지는 다음 실행", file=sys.stderr); break
                    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter(); peaks = {}
                    def mark(name):                                                   # 단계 peak 를 남기고 다음 단계로 (Codex r1: 전체 = 단계 최댓값)
                        torch.cuda.synchronize()
                        peaks[name] = torch.cuda.max_memory_allocated() / 2**20
                        peaks[name + "_reserved"] = torch.cuda.max_memory_reserved() / 2**20
                        torch.cuda.reset_peak_memory_stats()
                    gen = torch.Generator(device=dev).manual_seed(a.seed * 100003 + j)
                    off = False
                    try:
                        with torch.no_grad():                                         # ① x̂0
                            v = tr(hidden_states=xt.to(tdtype), timestep=ts, encoder_hidden_states=pe, attention_kwargs=None, return_dict=False)[0]
                            x0hat = xt - sig * v.float()
                        del v
                        mark("stage1")
                        off = (m == "exact" and a.exact_offload)
                        t2s = time.perf_counter()
                        with VG.offloaded(tr, dev, off):                               # ② ∂loss/∂x̂0
                            mm, vv = split_method(m)
                            if mm == "exact":
                                vv = "full"                                           # 기준은 늘 VAE 전체 미분 (Codex 11-27 r1)
                            S, gx0, pk_vjs = grad_x0(mm, vae, vj, x0hat, idx, mean, std, a, dev, nv, gen, vae_vjp=vv)
                            mark("stage2")
                        peaks["stage2"] = max(peaks["stage2"], pk_vjs)
                        t2 = time.perf_counter() - t2s
                        x = xt.clone().requires_grad_(True)                            # ③ 재계산 + backward
                        with torch.enable_grad():
                            v = tr(hidden_states=x.to(tdtype), timestep=ts, encoder_hidden_states=pe, attention_kwargs=None, return_dict=False)[0]
                            x0g = x - sig * v.float()
                            gxt = torch.autograd.grad(x0g, x, grad_outputs=gx0.to(x0g.dtype))[0]
                        del v, x0g, x
                        mark("stage3")
                    except torch.cuda.OutOfMemoryError as e:
                        peak = torch.cuda.max_memory_allocated() / 2**20
                        v = x0hat = gx0 = gxt = x = x0g = None                            # 참조를 놓고 cache 비움 (Codex r3)
                        import gc; gc.collect(); torch.cuda.empty_cache()
                        put({"key": key, "method": m, "ok": False, "error": f"OOM: {str(e)[:120]}", "peak_vram_mib": round(peak, 1), "utc": GB.utc()})
                        print(f"[latent_bench] {key} {m}: OOM (peak {peak:.0f} MiB)", flush=True); n_fail += 1
                        if m == "exact":
                            break
                        continue
                    dt = time.perf_counter() - t0
                    peak = max(peaks["stage1"], peaks["stage2"], peaks["stage3"])
                    peak2 = peaks["stage2"]
                    if m == "exact":
                        ok_ref = bool(torch.isfinite(gxt).all() and torch.isfinite(gx0).all()) and np.isfinite(S)
                        if ok_ref:
                            ref = {"gxt": gxt.detach(), "gx0": gx0.detach(), "S": float(S), "sigma": sig, "t": float(t)}
                            tmp = f"{rpath}.tmp.{os.getpid()}"
                            torch.save({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in ref.items()}, tmp); os.replace(tmp, rpath)
                    def cmp(g, r):
                        gg, rr = g.flatten().double(), r.flatten().double()
                        gn, rn = float(gg.norm()), float(rr.norm())
                        return float((gg @ rr) / (gn * rn + 1e-300)), gn / (rn + 1e-300), gn, rn
                    if ref is None:
                        cxt = cx0 = rxt = float("nan"); gn = rn = 0.0
                    else:
                        cxt, rxt, gn, rn = cmp(gxt, ref["gxt"]); cx0 = cmp(gx0, ref["gx0"])[0]
                    ok = bool(torch.isfinite(gxt).all()) and all(np.isfinite(v) for v in (cxt, cx0, rxt, float(S))) and gn > 1e-30 and rn > 1e-30
                    row = {"key": key, "method": m, "ok": ok, "sigma": sig, "t": float(t), "loss": float(S), "cos_xt": cxt, "cos_x0": cx0,
                           "norm_ratio_xt": rxt, "peak_vram_mib": round(peak, 1), "peak_vram_stage2_mib": round(peak2, 1),
                           "offload_stage2": bool(off), "time_s": round(dt, 3), "time_stage2_s": round(t2, 3),
                           "peaks_mib": {k: round(v, 1) for k, v in peaks.items()}, "vae_vjp": vv or a.vae_vjp, "utc": GB.utc()}
                    if not ok:
                        row["error"] = "non-finite or zero-norm"; n_fail += 1
                        if m == "exact":
                            ref = None
                    put(row)
                    print(f"[latent_bench] {key} {m}: ok {ok} cos_xt {cxt:.4f} cos_x0 {cx0:.4f} peak {peak:.0f} MiB (② {peak2:.0f}{' offload' if off else ''}) {dt:.1f} s", flush=True)
                    del gx0, gxt
                    if m == "exact" and ref is None:
                        break
    pbar.close()
    return 3 if n_fail else 0


def cmd_table(a):
    check_inside_workdir(a.out_dir)
    keys = json.load(open(a.keys))
    methods = check_methods(a.methods)
    rows = [r for r in GB.read_rows(a.rows) if r.get("ok") and r["key"] in set(keys) and r["method"] in set(methods)]
    last = {}
    for r in rows:
        last[(r["key"], r["method"])] = r
    missing = [f"{k}:{m}" for k in keys for m in methods if (k, m) not in last]
    ex = {k: r for (k, m), r in last.items() if m == "exact"}
    out = []
    for m in methods:
        for sig in sorted({r["sigma"] for r in last.values()}, reverse=True) + [None]:
            rs = [r for (k, mm), r in last.items() if mm == m and k in ex and (sig is None or r["sigma"] == sig)]
            if not rs:
                continue
            f = lambda c: float(np.mean([r[c] for r in rs]))
            out.append({"method": m, "sigma": "all" if sig is None else f"{sig:.3f}", "n": len(rs), "cos_xt_mean": f("cos_xt"),
                        "cos_xt_min": float(min(r["cos_xt"] for r in rs)), "cos_x0_mean": f("cos_x0"), "norm_ratio_xt_mean": f("norm_ratio_xt"),
                        "peak_vram_mib_max": float(max(r["peak_vram_mib"] for r in rs)),
                        "peak_stage2_mib_max": float(max(r["peak_vram_stage2_mib"] for r in rs)),
                        "peak_reserved_mib_max": float(max(max(v for k2, v in r.get("peaks_mib", {}).items() if k2.endswith("_reserved")) for r in rs)),
                        "offload_stage2": any(r["offload_stage2"] for r in rs), "time_s_mean": f("time_s")})
    oom = [r for r in GB.read_rows(a.rows) if not r.get("ok") and str(r.get("error", "")).startswith("OOM")]
    os.makedirs(a.out_dir, exist_ok=True)
    cols = ["method", "sigma", "n", "cos_xt_mean", "cos_xt_min", "cos_x0_mean", "norm_ratio_xt_mean", "peak_vram_mib_max", "peak_reserved_mib_max", "peak_stage2_mib_max",
            "offload_stage2", "time_s_mean"]
    tmp = os.path.join(a.out_dir, f"latent_grad_bench.csv.tmp.{os.getpid()}")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
    os.replace(tmp, os.path.join(a.out_dir, "latent_grad_bench.csv"))
    GB.write_json(os.path.join(a.out_dir, "latent_grad_bench.json"),
                  {"rows": out, "complete": not missing, "missing": missing, "oom": [{k: r.get(k) for k in ("key", "method", "peak_vram_mib")} for r in oom],
                   "note": "cos = 같은 (영상, σ) 의 exact 대비. exact 의 ② 는 offload (transformer CPU) 일 수 있음 — offload_stage2 열."})
    for r in out:
        print(f"[latent_bench] {r['method']} σ {r['sigma']}: n {r['n']} cos_xt {r['cos_xt_mean']:.4f} (min {r['cos_xt_min']:.4f}) "
              f"cos_x0 {r['cos_x0_mean']:.4f} peak {r['peak_vram_mib_max']:.0f} MiB{' (offload)' if r['offload_stage2'] else ''} {r['time_s_mean']:.1f} s")
    if missing:
        print(f"[latent_bench] 빠진 (영상σ, 방법) {len(missing)} 개 → 미완료", file=sys.stderr)
    return 4 if missing else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    from utils_local.common import multi_gpu as MG, shard as SH
    MG.add_args(s); SH.add_shard_args(s)
    s.add_argument("--gpu_lock_dir", default="", help="GPU 마다 공용 lock 폴더 (workdir 안; 비면 lock 없음)")
    s.add_argument("--ckpt", required=True); s.add_argument("--vjepa", required=True); s.add_argument("--prompts", required=True)
    s.add_argument("--prompt_ids", default="0,3,6,9"); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--H", type=int, default=256); s.add_argument("--W", type=int, default=448); s.add_argument("--T", type=int, default=17)
    s.add_argument("--nfe", type=int, default=20); s.add_argument("--guidance", type=float, default=5.0)
    s.add_argument("--sigmas", default="0.8,0.5,0.2"); s.add_argument("--methods", required=True)
    s.add_argument("--jepa_T", type=int, default=8); s.add_argument("--jepa_stride", type=int, default=2)
    s.add_argument("--jac_chunk", type=int, default=8); s.add_argument("--ref_chunk", type=int, default=1)
    s.add_argument("--p", type=int, default=2); s.add_argument("--q", type=int, default=1); s.add_argument("--eps_fd", type=float, default=1e-3)
    s.add_argument("--exact_offload", type=int, default=1, choices=[0, 1]); s.add_argument("--record_dir", required=True)
    s.add_argument("--vae_vjp", default="full", choices=["full", "frame"], help="full = VAE 전체 미분 (기준), frame = latent frame 별 (cache 경로 끊김)")
    s = sub.add_parser("table"); s.add_argument("--rows", required=True); s.add_argument("--out_dir", required=True)
    s.add_argument("--keys", required=True); s.add_argument("--methods", required=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    a.argv = argv
    if a.cmd == "run":
        if a.jac_chunk < 1 or a.ref_chunk < 1 or a.p < 0 or a.q < 0 or not a.eps_fd > 0:
            raise SystemExit("[latent_bench] chunk ≥ 1, p·q ≥ 0, eps_fd > 0")
        if (a.T - 1) % 4 != 0 or a.jepa_T * 1 > a.T:                                 # Wan VAE: frame 수 = 4k+1 (Codex 11-27 r2)
            raise SystemExit("[latent_bench] T 는 4k+1, jepa_T ≤ T")
        for m in check_methods(a.methods):
            mm = split_method(m)[0]
            if mm.startswith("rsvd_k") and int(mm[6:]) + a.p > 1024:
                raise SystemExit(f"[latent_bench] {m}: k + p > 1024")
        return cmd_run(a)
    return cmd_table(a)


if __name__ == "__main__":
    sys.exit(main())
