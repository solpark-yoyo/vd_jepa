"""vjs_guidance: Wan2.2-TI2V-5B 원본 모델 (LoRA 없음) 의 추론 중에 근사 VJS (S_k) 를 높이는 방향으로 gradient guidance 를 거는 생성기.

  python -m utils_local.physical_aware.vjs_guidance_gen --ckpt <Wan2.2-TI2V-5B-Diffusers> --vjepa <vjepa2-vitl-fpc64-256> --prompts <txt|csv> --out <gen 폴더> \
      --H 256 --W 448 --T 17 --nfe 20 --seed0 42 --n_seeds 1 --guide_scale 0.1 --guide_start 0.2 --guide_end 0.8 --guide_every 1 [--batch_size 1]

step i (σ = scheduler.sigmas[i], v = CFG 적용한 속도):
  x̂0 = x_t − σ·v → VAE decode → 가운데 창 frame (--jepa_T, --jepa_stride) → S_k (jepa_grad.rsvd_topk_grad, --k --p --q) → g = ∂S_k/∂x̂0 (wan_decode_vjp)
  v_g = v − s·(‖v‖/‖g‖)·g  (s = --guide_scale, norm 은 영상마다).  ∂x̂0/∂v = −σ 이므로 v 를 −g 쪽으로 옮기면 x̂0 는 +g 쪽 = S_k 가 커지는 쪽.
guidance 를 거는 step = 진행률 i/nfe 가 [--guide_start, --guide_end) 안인 step 을 앞에서부터 --guide_every 개마다. 밖의 step 은 v 를 그대로 쓴다.
--guide_scale 0 이면 V-JEPA 를 불러오지 않고 gradient 도 계산하지 않음 (gen.py 의 Wan2.2 경로와 같은 noise·timestep·CFG·scheduler).
S_k·VJP 계산 순서는 lora_train/losses/aprx_vjs.py 와 같음 (clamp_frames 마스크, merge_repeated, wan_decode_vjp(clamp_grad=True, frame_repeat="sum")).
S_k·g 는 영상 하나씩 계산 (rSVD 난수 = 그 영상의 seed·step) → 결과가 --batch_size 와 이어 하기 시점에 따라 달라지지 않음. batch 는 transformer forward 를 묶음.

출력 (<out>; gen.py 와 같은 규약, latent·emb 는 저장하지 않음):
  videos/<pid>_s<seed>.mp4   list.csv (video, prompt_id, seed, prompt)   gen_conf.json   prompt_log.json   gen_log.csv
  --videos_dir <dir> 이면 mp4 는 <dir>/v<sha256(prompt 글) 앞 12>_s<seed>.mp4 (results/<prompt_name>/; list.csv 의 video 열 = --out 기준 상대 경로, 나머지 기록은 <out>; common/video_out.py)
  guide_log.csv              video, step, timestep, sigma, progress, guided, S_k, v_norm, g_norm, coef (step 별; guidance 없는 step 은 S_k 이하 빈 값)
이어 하기: 같은 명령 → 끝난 video (mp4) 는 건너뜀. video 하나 끝날 때마다 tmp → rename. gen_conf.json 의 조건이 다르면 섞지 않고 멈춤.
NaN·Inf (latent·frame·S_k·g) 가 나오면 그 video 를 저장하지 않고 멈춤 (exit 1). SIGTERM·Ctrl-C = "중단" (exit 130)."""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import signal
import time

import numpy as np
import torch

from utils_local.common import video_out as VO
from utils_local.jepa_reward import gen as G
from utils_local.jepa_reward import wan

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPATIAL_MULT = 32          # Wan2.2-TI2V: VAE 공간 압축 16 × transformer patch 2
LOG_COLS = ["video", "step", "timestep", "sigma", "progress", "guided", "S_k", "v_norm", "g_norm", "coef"]
SUBS = ["transformer", "vae", "text_encoder", "tokenizer", "scheduler"]


class NonFinite(RuntimeError):
    """latent·frame·S_k·gradient 가 유한하지 않음 (그 video 를 저장하지 않고 멈춤)."""


def guide_steps(nfe, start, end, every):
    """guidance 를 거는 step 번호 집합: 진행률 i/nfe ∈ [start, end) 인 step 을 앞에서부터 every 개마다."""
    return set([i for i in range(nfe) if start <= i / nfe < end][::every])


def apply_guidance(v, g, s, eps=1e-12):
    """v_g = v − s·(‖v‖/‖g‖)·g (영상마다 norm). ‖g‖ ≤ eps 인 영상은 v 그대로. → (v_g, ‖v‖ [B], ‖g‖ [B], coef [B])."""
    if not torch.isfinite(g).all():
        raise NonFinite("gradient g 가 유한하지 않음")
    B = v.shape[0]
    vn, gn = v.reshape(B, -1).double().norm(dim=1), g.reshape(B, -1).double().norm(dim=1)   # float64: 1e20 급 값도 제곱합이 넘치지 않음
    if not (torch.isfinite(vn).all() and torch.isfinite(gn).all()):
        raise NonFinite("‖v‖·‖g‖ 가 유한하지 않음")
    coef = torch.where(gn > eps, s * vn / gn.clamp(min=eps), torch.zeros_like(gn))
    coef, vn, gn = coef.to(v.dtype), vn.to(v.dtype), gn.to(v.dtype)
    out = v - coef.reshape((B,) + (1,) * (v.ndim - 1)) * g
    if not (torch.isfinite(coef).all() and torch.isfinite(out).all()):
        raise NonFinite("guidance coef·v_g 가 유한하지 않음")
    return out, vn, gn, coef


def vjs_grad(vae, vj, x0hat, idx, mean, std, k, p, q, gen):
    """x̂0 [B, C, F, h, w] → (S_k [B], g = ∂S_k/∂x̂0). aprx_vjs.AprxVjsLoss.pre 와 같은 순서."""
    from utils_local.jepa_reward import jepa_grad as JG
    from utils_local.lora_train.losses.aprx_vjs import _math_sdp, clamp_frames, merge_repeated
    x0hat = x0hat.detach()
    with torch.no_grad():
        vid = vae.decode(x0hat * std + mean).sample
    fr, cmask = clamp_frames(vid, idx)
    fr.requires_grad_(True)
    del vid
    with torch.enable_grad():
        xj = JG.preprocess_diff(fr)
    with _math_sdp():
        S, gx, _ = JG.rsvd_topk_grad(vj, xj.detach(), k=k, p=p, q=q, gen=gen)
        with torch.enable_grad():
            gpix = torch.autograd.grad((xj * gx).sum(), fr)[0] * cmask           # clamp 미분 (포화 pixel 은 0)
    gu, iu = merge_repeated(gpix, idx)                                           # 반복 frame 의 gradient 를 합침
    return S.detach(), JG.wan_decode_vjp(vae, x0hat, gu, mean, std, iu, clamp_grad=True, frame_repeat="sum")


@contextlib.contextmanager
def offloaded(tr, dev, enabled):
    """gradient·decode 동안 transformer 를 CPU 로 (끝나면 되돌림)."""
    if not enabled:
        yield
        return
    tr.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        yield
    finally:
        tr.to(dev)


def denoise(tr, sched, z, pe, ne, nfe, cfg, s, active, grad_fn, expand_timesteps=True, offload=False):
    """sampling loop (WanPipeline.__call__ 의 6 번과 같은 순서). z [B, C, F, h, w] float32, pe·ne = prompt embedding (ne 는 cfg ≤ 1 이면 안 씀).
    grad_fn(x̂0 [1, …], 영상 번호, step) → (S_k [1], g [1, …]). → (마지막 latent, 영상마다 step 기록 list)."""
    dev, B = z.device, z.shape[0]
    tdtype = next(tr.parameters()).dtype
    sched.set_timesteps(nfe, device=dev)
    mask = torch.ones(z.shape, dtype=torch.float32, device=dev)
    rows = [[] for _ in range(B)]
    for i, t in enumerate(sched.timesteps):
        x_in = z.to(tdtype)
        ts = (mask[0][0][:, ::2, ::2] * t).flatten().unsqueeze(0).expand(B, -1) if expand_timesteps else t.expand(B)
        with torch.no_grad():
            v = tr(hidden_states=x_in, timestep=ts, encoder_hidden_states=pe, attention_kwargs=None, return_dict=False)[0]
            if cfg > 1.0:
                vu = tr(hidden_states=x_in, timestep=ts, encoder_hidden_states=ne, attention_kwargs=None, return_dict=False)[0]
                v = vu + cfg * (v - vu)
        sigma = float(sched.sigmas[i])
        base = [float(t), f"{sigma:.6f}", f"{i / nfe:.4f}"]
        if i in active:
            vf = v.detach().float()
            x0 = z - sigma * vf
            with offloaded(tr, dev, offload):
                out = [grad_fn(x0[k:k + 1], k, i) for k in range(B)]
            S = torch.cat([o[0].reshape(1) for o in out])
            if not torch.isfinite(S).all():
                raise NonFinite(f"step {i}: S_k 가 유한하지 않음")
            v, vn, gn, coef = apply_guidance(vf, torch.cat([o[1] for o in out]).to(vf.device), s)
            for k in range(B):
                rows[k].append([i] + base + [1, f"{float(S[k]):.6f}", f"{float(vn[k]):.6f}", f"{float(gn[k]):.6f}", f"{float(coef[k]):.6f}"])
        else:
            for k in range(B):
                rows[k].append([i] + base + [0, "", "", "", ""])
        z = sched.step(v, t, z, return_dict=False)[0]
    return z, rows


def decode_video(pipe, z):
    """z [1, C, F, h, w] → frame [T, H, W, 3] in [0, 1] (WanPipeline.__call__ 끝부분과 같은 식)."""
    vae = pipe.vae
    z = z.to(vae.dtype)
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(z.device, z.dtype)
    bad = []                                            # VAE 가 clamp 하기 전의 decoder 출력을 확인 (±Inf 가 유한값으로 바뀌어 저장되지 않게)
    hook = vae.decoder.register_forward_hook(lambda m, i, o: bad.append(not torch.isfinite(o).all())) if hasattr(vae, "decoder") else None
    try:
        with torch.no_grad():
            video = vae.decode(z / std + mean, return_dict=False)[0]
    finally:
        if hook is not None:
            hook.remove()
    if any(bad):
        raise NonFinite("decoder 출력에 NaN·Inf 가 있음")
    return pipe.video_processor.postprocess_video(video, output_type="np")[0]


def file_sha(path):
    """파일 sha256 앞 16자 (없으면 None). pipeline 구성 (scheduler 클래스 등) 이 바뀌면 조건이 달라지게."""
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def check_out(out, workdir_root):
    """--out 의 실제 경로 (심볼릭 링크 풀어서) 가 workdir_root 안이 아니면 멈춤."""
    root, real = os.path.realpath(workdir_root), os.path.realpath(out)
    if os.path.commonpath([root, real]) != root:
        raise SystemExit(f"[vjs_guidance] --out 이 {root} 밖임: {real}")
    for cur, dirs, files in os.walk(out):               # 출력 폴더 안의 log·임시 파일이 다른 곳을 가리키지 않게
        for n in dirs + files:
            if os.path.islink(os.path.join(cur, n)):
                raise SystemExit(f"[vjs_guidance] 출력 폴더 안에 symlink 가 있음: {os.path.join(cur, n)}")


def gen_conf(a):
    """이 폴더의 영상을 만드는 조건 (batch_size·offload 는 뺌): gen.py 의 Wan2.2 key + guidance 설정."""
    return {"ckpt_fp": wan.ckpt_fp(a.ckpt, SUBS), "lora_sha": None, "rank": None, "H": a.H, "W": a.W, "T": a.T, "nfe": a.nfe, "guidance": a.guidance, "fps": a.fps,
            "negative_sha": hashlib.sha256(wan.NEG.encode()).hexdigest()[:16], "max_sequence_length": 512, "model_index_sha": file_sha(os.path.join(a.ckpt, "model_index.json")),
            "method": "vjs_guidance", "guide_scale": a.guide_scale, "guide_start": a.guide_start, "guide_end": a.guide_end, "guide_every": a.guide_every,
            "k": a.k, "p": a.p, "q": a.q, "jepa_T": a.jepa_T, "jepa_stride": a.jepa_stride, "vjepa_fp": wan.ckpt_fp(a.vjepa) if a.guide_scale > 0 else None,
            "clamp_grad": "decoder", "frame_repeat": "sum", "grad_norm": "per_video"}


def check_conf(path, conf, list_path):
    """조건이 다르거나 출처를 모르는 옛 폴더면 멈춤. 같으면 기록 (tmp → rename)."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        if old != conf:
            raise SystemExit(f"[vjs_guidance] {path} 의 생성 조건이 다름: { {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} } → 다른 --out 을 쓰거나 옛 결과를 옮긴 뒤 다시")
    elif os.path.exists(list_path) or any(f.endswith(".mp4") for f in (os.listdir(os.path.join(os.path.dirname(path), "videos")) if os.path.isdir(os.path.join(os.path.dirname(path), "videos")) else [])):
        raise SystemExit(f"[vjs_guidance] {os.path.dirname(path)} 에 gen_conf.json 없이 list.csv·영상이 있음 → 옛 결과를 채택하지 않음 (다른 --out)")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(conf, f, indent=1)
    os.replace(path + ".tmp", path)


def clean_log(path, done):
    """guide_log.csv 에서 끝나지 않은 video 의 줄·쓰다 끊긴 줄을 지움 (다시 만들 때 겹치지 않게). 없으면 머리줄만 만듦.
    done = 폴더에 mp4 가 있는 모든 video (--limit_prompts 로 목록이 줄어도 끝난 video 의 기록은 보존)."""
    rows = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            text = f.read()
        lines = text[:text.rfind("\n") + 1].splitlines(True)
        rows = [r for r in csv.reader(lines[1:]) if len(r) == len(LOG_COLS) and r[0] in done]
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(LOG_COLS); w.writerows(rows)
    os.replace(path + ".tmp", path)


def append_log(path, vid, rows):
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([vid] + r for r in rows)
        f.flush(); os.fsync(f.fileno())


def load_models(a, dev):
    """WanPipeline 을 CPU 에 불러옴 (LoRA 없음). 구성요소를 필요할 때만 GPU 로 옮긴다."""
    return wan.load_pipeline(a.ckpt, None, None, cpu_offload=False, device="cpu")


def load_guidance_model(a, dev):
    """V-JEPA 2. load_vjepa2 가 전역으로 끄는 flash·mem-efficient SDPA 를 되돌림 (Wan attention 이 gen.py 와 같은 backend 로 돌게; 미분 구간만 _math_sdp)."""
    from utils_local.jepa_reward import jepa_grad as JG
    from utils_local.lora_train.losses.aprx_vjs import _sdp_flags, _set_sdp
    sdp = _sdp_flags()
    vj = JG.load_vjepa2(a.vjepa, dev)
    _set_sdp(sdp)
    return vj


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--vjepa", default="ckpt/original_ckpt/vjepa2-vitl-fpc64-256")
    ap.add_argument("--prompts", required=True, help="txt (한 줄 하나) 또는 csv (id, prompt)"); ap.add_argument("--out", required=True)
    ap.add_argument("--H", type=int, default=256); ap.add_argument("--W", type=int, default=448); ap.add_argument("--T", type=int, default=17)
    ap.add_argument("--nfe", type=int, default=20); ap.add_argument("--guidance", type=float, default=5.0); ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=0); ap.add_argument("--n_seeds", type=int, default=2); ap.add_argument("--limit_prompts", type=int, default=0, help="앞 n prompt 만 (0 = 전부)")
    ap.add_argument("--batch_size", type=int, default=1, help="transformer forward 를 묶는 video 수")
    ap.add_argument("--guide_scale", type=float, default=0.1, help="s (0 = guidance 없음)"); ap.add_argument("--guide_start", type=float, default=0.2); ap.add_argument("--guide_end", type=float, default=0.8)
    ap.add_argument("--guide_every", type=int, default=1, help="N step 마다")
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--p", type=int, default=2); ap.add_argument("--q", type=int, default=1)
    ap.add_argument("--jepa_T", type=int, default=8); ap.add_argument("--jepa_stride", type=int, default=2)
    ap.add_argument("--workdir_root", default=os.path.join(ROOT, "workdir"), help="--out 이 이 폴더 안이어야 함 (실제 경로 기준)")
    ap.add_argument("--videos_dir", default="", help="mp4 를 여기에 바로 씀 (이름 = prompt 글의 hash; 없으면 <out>/videos). list·log 는 --out")
    ap.add_argument("--offload_transformer", type=int, default=1, help="1 = gradient·decode 동안 transformer 를 CPU 로")
    return ap


def check_args(a):
    if a.batch_size < 1 or a.guide_every < 1 or a.nfe < 1 or a.n_seeds < 1:
        raise SystemExit("[vjs_guidance] --batch_size·--guide_every·--nfe·--n_seeds 는 1 이상")
    if not all(math.isfinite(x) for x in (a.guide_scale, a.guidance, a.guide_start, a.guide_end)):
        raise SystemExit("[vjs_guidance] --guide_scale·--guidance·--guide_start·--guide_end 는 유한한 수")
    if a.guide_scale < 0 or not 0 <= a.guide_start <= a.guide_end <= 1:
        raise SystemExit("[vjs_guidance] --guide_scale ≥ 0, 0 ≤ --guide_start ≤ --guide_end ≤ 1")
    if a.T % 4 != 1 or a.H % SPATIAL_MULT or a.W % SPATIAL_MULT or a.H < 1 or a.W < 1:
        raise SystemExit(f"[vjs_guidance] T = 4k+1, H·W = {SPATIAL_MULT} 의 배수 (VAE 16 × patch 2; 지금 {a.T}, {a.H}, {a.W})")


def main(argv=None, load=load_models, load_vj=load_guidance_model):
    a = parser().parse_args(argv)
    check_args(a)
    prompts = G.read_prompts(a.prompts)
    if a.limit_prompts:
        prompts = prompts[:a.limit_prompts]
    check_out(a.out, a.workdir_root)
    vdir = a.videos_dir or os.path.join(a.out, "videos")
    os.makedirs(a.out, exist_ok=True); os.makedirs(vdir, exist_ok=True)
    check_out(vdir, a.workdir_root)                                   # videos 가 밖을 가리키는 링크인 경우
    todo_all = VO.named(G.items(prompts, a.n_seeds, a.seed0), a.videos_dir)
    G.check_ids([x[3] for x in todo_all], "video id")
    lp, glog = os.path.join(a.out, "list.csv"), os.path.join(a.out, "guide_log.csv")
    conf = gen_conf(a)
    VO.check_shared(a.out, a.videos_dir, [x[3] for x in todo_all], conf, "vjs_guidance")
    check_conf(os.path.join(a.out, "gen_conf.json"), conf, lp)
    G.check_list(lp, todo_all)
    G.check_prompt_log(os.path.join(a.out, "prompt_log.json"), prompts)
    with open(lp + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"])
        w.writerows([VO.list_entry(a.out, a.videos_dir, vid), pid, s, p] for pid, p, s, vid in todo_all)
    os.replace(lp + ".tmp", lp)
    mp4 = lambda vid: VO.video_path(a.out, a.videos_dir, vid)
    clean_log(glog, {f[:-4] for f in os.listdir(vdir) if f.endswith(".mp4")})
    todo = [x for x in todo_all if not os.path.exists(mp4(x[3]))]
    print(f"[vjs_guidance] {len(todo_all) - len(todo)} done, {len(todo)} to do -> {a.out} (s={a.guide_scale})", flush=True)
    if not todo:
        return 0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = load(a, dev)
    tr, vae = pipe.transformer, pipe.vae
    active = guide_steps(a.nfe, a.guide_start, a.guide_end, a.guide_every) if a.guide_scale > 0 else set()
    vj, idx, mean, std = None, None, None, None
    if active:
        from utils_local.jepa_reward.aux import frame_index
        vj = load_vj(a, dev)
        idx = frame_index(a.T, a.jepa_T, a.jepa_stride)
    if pipe.text_encoder is not None:
        pipe.text_encoder.to(dev)
    tdtype = next(tr.parameters()).dtype
    embs = {}
    with torch.no_grad():
        for pid, p in dict.fromkeys((x[0], x[1]) for x in todo):
            pe, ne = pipe.encode_prompt(prompt=[p], negative_prompt=[wan.NEG], do_classifier_free_guidance=a.guidance > 1.0, num_videos_per_prompt=1, max_sequence_length=512, device=dev)
            embs[pid] = (pe.to(tdtype).cpu(), ne.to(tdtype).cpu() if ne is not None else None)
    if pipe.text_encoder is not None:
        pipe.text_encoder.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    tr.to(dev); vae.to(dev)
    if active:
        mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
    offload = bool(a.offload_transformer)
    log = os.path.join(a.out, "gen_log.csv"); new = not os.path.exists(log)
    with open(log, "a", newline="", encoding="utf-8") as fl:
        lw = csv.writer(fl)
        if new:
            lw.writerow(["id", "sec", "peak_vram_mib", "batch"])
        for s in range(0, len(todo), a.batch_size):
            chunk = todo[s:s + a.batch_size]
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            z = pipe.prepare_latents(len(chunk), tr.config.in_channels, a.H, a.W, a.T, torch.float32, dev, [torch.Generator("cpu").manual_seed(x[2]) for x in chunk])
            pe = torch.cat([embs[x[0]][0] for x in chunk]).to(dev)
            ne = torch.cat([embs[x[0]][1] for x in chunk]).to(dev) if a.guidance > 1.0 else None

            def grad_fn(x0, k, i):
                return vjs_grad(vae, vj, x0, idx, mean, std, a.k, a.p, a.q, torch.Generator(device=dev).manual_seed(chunk[k][2] * 100003 + i))
            try:
                z, rows = denoise(tr, pipe.scheduler, z, pe, ne, a.nfe, a.guidance, a.guide_scale, active, grad_fn, pipe.config.expand_timesteps, offload)
            except NonFinite as e:
                print(f"[vjs_guidance] 멈춤: {[x[3] for x in chunk]}: {e} → 저장하지 않음", flush=True)
                return 1
            with offloaded(tr, dev, offload):
                for k, (pid, p, seed, vid) in enumerate(chunk):
                    frames = decode_video(pipe, z[k:k + 1]) if torch.isfinite(z[k]).all() else None
                    if frames is None or not np.isfinite(frames).all():
                        print(f"[vjs_guidance] 멈춤: {vid}: latent·frame 이 유한하지 않음 → 저장하지 않음", flush=True)
                        return 1
                    append_log(glog, vid, rows[k])                           # 기록 먼저, mp4 나중 (끊기면 다음 실행의 clean_log 가 그 video 의 줄을 지움)
                    wan.write_mp4(mp4(vid), frames, a.fps)
                    sec = (time.time() - t0) / len(chunk)
                    peak = torch.cuda.max_memory_allocated() / (1 << 20) if torch.cuda.is_available() else 0
                    lw.writerow([vid, f"{sec:.1f}", f"{peak:.0f}", len(chunk)]); fl.flush()
                    print(f"[vjs_guidance] {vid}  {sec:.1f} s  peak {peak:.0f} MiB", flush=True)
    print(f"[Done] vjs_guidance -> {a.out}", flush=True)
    return 0


def cli(argv=None, load=load_models, load_vj=load_guidance_model):
    """직접 실행: SIGTERM·Ctrl-C = "중단" (exit 130; 끝난 video 는 남아 같은 명령으로 이어 함)."""
    def stop(*_):
        raise KeyboardInterrupt()
    old = signal.signal(signal.SIGTERM, stop)
    try:
        return main(argv, load, load_vj)
    except KeyboardInterrupt:
        print("[vjs_guidance] 중단 (신호; 같은 명령으로 이어서)", flush=True)
        return 130
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == "__main__":
    raise SystemExit(cli())
