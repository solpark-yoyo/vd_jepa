"""MOTIVE clip 별 motion-weighted gradient → block Fastfood 512 차원 투영 → L2 정규화 (<grad_dir>/<id>.npy + <id>.json).

  python -m utils_local.motive.grads --ckpt <Wan2.2-TI2V-5B-Diffusers> --list <csv: id> --lat_dir <lat_dir> --flow_dir <flow_dir> --out <grad_dir> \
      --mask motion|none --mot_reduce mean|max --t 751|mid [--t_steps 50] --eps_seed 0 --proj_dim 512 --proj_seed 0 --proj_block 4194304 \
      --batch_size B --num_gpus N --grad_ckpt 1 --device cuda [--limit n] [--proj_S 1] [--proj_cache_gb 0]
  python -m utils_local.motive.grads merge --list <csv: id> --grad_dir <grad_dir> --out <G.npz>      # → {ids, G [N, d] f32, hp_fp}
    merge: 목록의 모든 id 에 gradient 가 있고, 그 json 의 conf_fp 가 지금 입력 (json 에 적힌 lat_dir·flow_dir 의 latent·mask 지문) 과 같고,
    hp_fp 가 모두 같아야 함 — 아니면 (빠짐·skip·옛 입력) rc 3. zero_grad clip 은 영 행 그대로 (정규화 안 함) 넣고 npz 의 zero_ids 에 적음
    (select 는 norm 0 행 = influence 0). skip 을 조용히 빼지 않음: 목록은 `latents valid` 로 만든 것을 씀.

clip 하나 (논문 Eq.11–16; DESIGN.md §0):
  x0 = latents.pt 의 정규화 latent [48, F_lat, h, w], c = prompt_embeds; σ = t/1000 (고정 t_fix; 기본 751 = 지시서 값), ε = 고정 ε_fix
    (torch.Generator().manual_seed(eps_seed) 로 CPU 에서 latent 모양 하나; 모든 clip 공유 — clip 마다 모양이 다르면 멈춤).
  t_fix 에 대하여: 논문 Appendix F.1 은 "scheduler denoising trajectory 의 중간점" 을 쓴다고 함. --t mid 면 ckpt 의 scheduler
    (Wan2.2 TI2V-5B = UniPCMultistep, flow_shift 5) 를 --t_steps (기본 50) step 으로 set_timesteps 한 뒤 가운데 step (index steps//2) 의
    σ = scheduler.sigmas[mid] 를 씀 (이 ckpt: index 25, timestep 833, σ ≈ 0.8331). 실제 값은 json 의 hp.t_value·hp.sigma 에 기록.
    기본값 결정 (2026-11-29, coordinator): 751 유지 (지시서·요약본 값; Codex r3 은 mid 를 기본으로 권함 → mid 는 선택지).
    transformer 에 주는 timestep 은 WanBackend 그대로 1000σ (pipeline 은 int timestep 833 을 줌; 차이 0.1 이하).
  x_t = (1−σ)x0 + σε, v* = ε − x0, timestep = expand_timestep(1000σ) — lora_train.backbone.WanBackend.prepare/forward 를 그대로 씀
    (weights bf16, 입력 bf16, cuda 면 bf16 autocast; 출력 float).
  e = mean_c (v̂ − v*)² → [F_lat, h, w];  W = motion mask (flow.py npz; --mask none 이면 W = 1)
  L = (1/F_v)·mean_{f,h,w}(W·e)  (--mot_reduce mean, 논문 식)  또는  (1/F_v)·mean_f max_{h,w}(W·e)  (max);  F_v = 원 frame 수 T.
  L.backward() (DiT 의 모든 parameter requires_grad; --grad_ckpt 1 이면 tr.enable_gradient_checkpointing())
  → named_parameters 순서로 .grad (bf16) 를 fp32 로 FastfoodProjector 에 흘려 넣음 (grad 가 None 인 parameter = 0) → y [d]
  → 저장 g̃ = y/‖y‖ (‖y‖ = 0 — 예: motion mask 가 전부 0 — 이면 멈추지 않고 영 벡터를 저장하고 json 에 zero_grad: true). json = {loss, grad_norm_proj = ‖y‖, grad_norm_full = ‖∇L‖ (fp64 누적), sec, peak_vram_gb, conf_fp, hp, hp_fp, …}.
per-sample gradient 라 backward 는 clip 하나씩: --batch_size = 한 번에 읽어 두는 (latent·mask, thread) clip 수. 결과는 batch_size·shard·GPU 수와 무관.
이어 하기: <id>.json 이 있고 conf_fp (hp_fp + latent .pt 전체 sha256 + mask npz 전체 sha256) 가 같고 <id>.npy 가 있으면 건너뜀.
  (sha 는 common.content_sha 의 cache json 에 (realpath, size, mtime_ns) 로 기억; transformer 지문도 파일 전체 sha256.)
latents 에서 frame 부족으로 빠진 clip (<lat_dir>/_skipped.jsonl) → 옛 <id>.npy·json 을 지우고 <grad_dir>/_skipped.jsonl 에 적고 건너뜀, 끝에 rc 3
  (목록은 `latents valid` 의 것을 써야 함). latent·mask 가 없는 clip 도 계산하지 않고 끝에 rc 3.
latent 모양: shard 나누기·이어 하기 판정 전에 목록 전체 (skip 아닌 것) 의 모양이 모두 같은지 확인 (latents _meta 의 shape, 없으면 .pt 를 mmap 으로)
  → hp 에 latent_shape 를 넣음 (pool·query 를 따로 돌려도 hp.latent_shape·eps_seed 가 같으면 ε_fix 가 같음).
투영: --proj_S 1 (기본) = 논문 Eq.8 의 S 대각 (fastfood.py), 0 = S 없는 판.
--device cuda:k → torch.cuda.set_device(k). 출력 (--out, merge 의 --out) 은 motive.outpath.check_out 으로 ROOT/workdir 아래만.
latent·mask 의 공통 출처 (Codex r4): --video_root 를 주고 --list 에 video·caption 열이 있으면 (latents valid 의 목록), clip 마다
  latents.conf_of (영상 sha·caption·T·fps·H·W·전처리·VAE/T5 지문; T·fps·H·W 는 .pt 에 적힌 값) 와 flow.conf_of (같은 영상 sha·T·fps·H·W·
  flow_mode (npz 의 값)·tracker sha) 를 다시 계산해 _meta·npz 의 conf_fp 와 대조 → 둘 다 같아야 같은 원본·같은 frame 전처리에서 나온 것.
  다르면 그 clip 은 계산하지 않고 (옛 gradient 도 지움) 끝에 rc 3. --video_root 가 없으면 대조를 건너뛰고 경고만 (모양 확인만 함).
  (latents·flow 의 출력 형식·conf_fp 식은 그대로 — 저장된 conf_fp 를 같은 식으로 다시 만들어 비교.)
--num_gpus N > 1: multi_gpu.run_on_gpus (worker = shard_items(block=batch_size)) → 모두 있는지 확인 (rc 3).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH
from utils_local.jepa_reward import wan
from utils_local.motive import common as C
from utils_local.motive.fastfood import FastfoodProjector

VERSION = "motive.grads v3"


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--list", required=True)
    ap.add_argument("--lat_dir", required=True); ap.add_argument("--flow_dir", default="", help="--mask motion 이면 필요")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask", default="motion", choices=["motion", "none"])
    ap.add_argument("--mot_reduce", default="mean", choices=["mean", "max"])
    ap.add_argument("--t", default="751", help="고정 timestep: 정수 (σ = t/1000; 기본 751) 또는 mid (scheduler trajectory 가운데 step)")
    ap.add_argument("--t_steps", type=int, default=50, help="--t mid 의 scheduler step 수")
    ap.add_argument("--eps_seed", type=int, default=0)
    ap.add_argument("--proj_dim", type=int, default=512); ap.add_argument("--proj_seed", type=int, default=0)
    ap.add_argument("--proj_block", type=int, default=2 ** 22)
    ap.add_argument("--proj_S", type=int, default=1, choices=[0, 1], help="1 = 논문 Eq.8 의 S (Le et al. 2013: s_i ~ chi(n), /‖G‖_F), 0 = S 없음")
    ap.add_argument("--proj_cache_gb", type=float, default=0.0,
                    help="Fastfood block 난수 (B·G, block 당 5n byte) 를 GPU 에 남겨 둘 한도 GB (결과는 같음, 속도만; 5B 전부 ≈ 25 GB → H100 에서만)")
    ap.add_argument("--batch_size", type=int, default=1, help="한 번에 읽어 두는 clip 수 (backward 는 clip 하나씩)")
    ap.add_argument("--grad_ckpt", type=int, default=1, choices=[0, 1])
    ap.add_argument("--device", default="cuda"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--read_workers", type=int, default=4)
    ap.add_argument("--video_root", default="", help="주면 latent·mask 의 공통 출처를 대조 (--list 에 video·caption 열 필요)")
    ap.add_argument("--tracker_ckpt", default=os.path.join("ckpt", "original_ckpt", "flow", "alltracker", "alltracker.pth"),
                    help="출처 대조용 (flow 와 같은 AllTracker 가중치; 상대 경로는 ROOT 기준)")
    MG.add_args(ap); SH.add_shard_args(ap)
    a = ap.parse_args(argv)
    SH.check_shard(a.shard_id, a.num_shards)
    if a.t != "mid":
        try:
            a.t = int(a.t)
        except ValueError:
            raise SystemExit(f"[grads] --t {a.t!r}: 정수 또는 mid")
        if not 0 < a.t < 1000:
            raise SystemExit(f"[grads] --t {a.t}: 0 < t < 1000")
    if a.t_steps < 2:
        raise SystemExit("[grads] --t_steps 는 2 이상")
    if a.mask == "motion" and not a.flow_dir:
        raise SystemExit("[grads] --mask motion 에는 --flow_dir 필요")
    if a.batch_size < 1:
        raise SystemExit("[grads] --batch_size 는 1 이상")
    C.check_device(a, "grads")
    return a


def resolve_t(a):
    """→ (σ, 기록용 dict). 정수 t → σ = t/1000. mid → ckpt scheduler 의 --t_steps step trajectory 가운데 step 의 σ."""
    if a.t != "mid":
        return a.t / 1000.0, {"t": a.t, "t_value": float(a.t), "sigma": a.t / 1000.0}
    import diffusers
    cfg = json.load(open(os.path.join(a.ckpt, "scheduler", "scheduler_config.json")))
    sch = getattr(diffusers, cfg["_class_name"]).from_pretrained(a.ckpt, subfolder="scheduler", local_files_only=True)
    sch.set_timesteps(a.t_steps, device="cpu")
    mid = len(sch.timesteps) // 2
    sig = float(sch.sigmas[mid])
    return sig, {"t": "mid", "t_steps": a.t_steps, "mid_index": mid, "t_value": float(sch.timesteps[mid]), "sigma": sig,
                 "scheduler": cfg["_class_name"], "flow_shift": cfg.get("flow_shift")}


def hparams(a, ckpt_fp, shape, tinfo):
    """clip 과 무관한 설정 (merge 때 모든 clip 이 같은지 확인)."""
    P = FastfoodProjector(a.proj_dim, a.proj_seed, a.proj_block, "cpu", use_S=bool(a.proj_S))
    return {"v": VERSION, "ckpt_fp": ckpt_fp, "mask": a.mask, "mot_reduce": a.mot_reduce, **tinfo, "eps_seed": a.eps_seed,
            "proj": P.fingerprint(), "param_dtype": "bf16", "target": "v=eps-x0", "loss_scale": "1/F_v",
            "latent_shape": list(shape) if shape else None}


def lat_shape(a, id_):
    m = C.read_json(os.path.join(a.lat_dir, "_meta", id_ + ".json"))
    if m and m.get("shape"):
        return tuple(m["shape"])
    d = torch.load(os.path.join(a.lat_dir, id_ + ".pt"), map_location="cpu", weights_only=False, mmap=True)
    return tuple(d["latents"].shape)


def common_shape(a, ids):
    """목록 전체 (latent 가 있는 것) 의 latent 모양이 하나인지 (shard·이어 하기 판정 전에)."""
    by = {}
    for i in ids:
        if os.path.exists(os.path.join(a.lat_dir, i + ".pt")):
            by.setdefault(lat_shape(a, i), []).append(i)
    if len(by) > 1:
        raise SystemExit(f"[grads] latent 모양이 clip 마다 다름 (ε_fix 를 공유할 수 없음): " + "; ".join(f"{k}: {v[:3]}" for k, v in by.items()))
    return next(iter(by)) if by else None


def origin_mismatch(a, rows, ids):
    """→ {id: 이유} (출처가 맞지 않는 clip). --video_root 가 없으면 {} (대조 안 함)."""
    if not a.video_root:
        return {}
    from utils_local.motive import flow as FL, latents as LT
    by = {r["id"]: r for r in rows}
    if not all("video" in r and "caption" in r for r in rows):
        raise SystemExit("[grads] --video_root 로 출처를 대조하려면 --list 에 video·caption 열이 있어야 함 (latents valid 의 목록)")
    mid = LT.model_fp(a.ckpt)
    ck = a.tracker_ckpt if os.path.isabs(a.tracker_ckpt) else os.path.join(C.ROOT, a.tracker_ckpt)
    tsha = C.file_sha(ck) if a.mask == "motion" else None
    bad = {}
    for i in ids:
        pt = os.path.join(a.lat_dir, i + ".pt")
        if not os.path.exists(pt):
            continue                                                     # 입력 없음·skip 은 status 가 다룸
        m = C.read_json(os.path.join(a.lat_dir, "_meta", i + ".json")) or {}
        d = torch.load(pt, map_location="cpu", weights_only=False, mmap=True)
        ns = argparse.Namespace(T=int(d["T"]), fps=int(d["fps"]), H=int(d["H"]), W=int(d["W"]), video_root=a.video_root)
        lc = LT.conf_of(ns, by[i], mid)
        if lc != d.get("conf_fp") or (m and m.get("conf_fp") != lc):
            bad[i] = "latent conf_fp ≠ 지금 영상·caption·설정"; continue
        if a.mask == "motion":
            npz = os.path.join(a.flow_dir, i + ".npz")
            if not os.path.exists(npz):
                continue
            with np.load(npz) as z:
                fc, mode = str(z["conf_fp"]), str(z["flow_mode"])
            ns.flow_mode = mode
            if FL.conf_of(ns, by[i], tsha) != fc:
                bad[i] = f"mask conf_fp ≠ latent 과 같은 영상·T·fps·H·W (flow_mode {mode}) 로 다시 만든 값"
    return bad


def lat_fp(a, id_):
    """latent .pt 전체 sha256 (없으면 None)."""
    sha = C.file_sha(os.path.join(a.lat_dir, id_ + ".pt"))
    return None if sha is None else {"sha256": sha}


def mask_fp(a, id_):
    if a.mask == "none":
        return "none"
    return C.file_sha(os.path.join(a.flow_dir, id_ + ".npz"))


def conf_of(a, id_, hp_fp):
    lf, mf = lat_fp(a, id_), mask_fp(a, id_)
    if lf is None or mf is None:
        return None
    return C.fp({"hp": hp_fp, "lat": lf, "mask": mf})


def is_done(a, id_, cf):
    if cf is None:
        return False
    j = C.read_json(os.path.join(a.out, id_ + ".json"))
    return bool(j) and j.get("conf_fp") == cf and os.path.exists(os.path.join(a.out, id_ + ".npy"))


def status(a, ids, hp_fp):
    """→ (done, skipped (latent 단계에서 빠짐), missing input) id 집합."""
    lsk = C.read_skipped(a.lat_dir)
    done, skip, miss = set(), set(), set()
    for i in ids:
        cf = conf_of(a, i, hp_fp)
        if is_done(a, i, cf):
            done.add(i)
        elif i in lsk and not os.path.exists(os.path.join(a.lat_dir, i + ".pt")):
            skip.add(i)
        elif cf is None:
            miss.add(i)
    return done, skip, miss


def load_item(a, id_):
    d = torch.load(os.path.join(a.lat_dir, id_ + ".pt"), map_location="cpu", weights_only=False)
    x0 = d["latents"].float()
    if a.mask == "motion":
        with np.load(os.path.join(a.flow_dir, id_ + ".npz")) as z:
            W = torch.from_numpy(z["mask"].astype(np.float32))
        if tuple(W.shape) != tuple(x0.shape[1:]):
            raise SystemExit(f"[grads] {id_}: mask 모양 {tuple(W.shape)} ≠ latent grid {tuple(x0.shape[1:])}")
    else:
        W = torch.ones(x0.shape[1:], dtype=torch.float32)
    return {"id": id_, "x0": x0, "emb": d["prompt_embeds"], "W": W, "T": int(d["T"])}


def clip_loss(v, target, W, F_v, reduce):
    """v, target [1, C, F, h, w] float, W [F, h, w] → L (스칼라). 위치별 오차 e = mean_c (v − v*)²."""
    e = ((v - target) ** 2).mean(dim=1)[0]
    we = W * e
    if reduce == "mean":
        return we.mean() / F_v
    return we.flatten(1).amax(dim=1).mean() / F_v


def project_grads(tr, P):
    """named_parameters 순서로 grad 를 흘려 넣음 (None = 0). → (y [d], ‖∇‖)."""
    P.begin()
    for _, p in tr.named_parameters():
        if p.grad is None:
            P.skip(p.numel())
        else:
            P.add(p.grad)
    y = P.finish()
    return y, float(P.last_sq_norm) ** 0.5


def grad_one(tr, be, it, eps, sigma, reduce, dev):
    """clip 하나의 (loss, ‖∇‖·투영 전 단계) — backward 까지 (grad 는 tr 의 .grad 에 남김)."""
    b = {"x0": it["x0"][None], "eps": eps[None], "sig": torch.tensor([sigma], dtype=torch.float32)}
    be.prepare(b, dev)
    c = it["emb"][None].to(dev, torch.bfloat16)
    v = be.forward(tr, b, c, True, dev)
    L = clip_loss(v, b["target"].float(), it["W"].to(dev), it["T"], reduce)
    L.backward()
    return L


def default_loader(ckpt, device):
    return wan.load_transformer(ckpt, device)


def run(a, argv, tr_loader=None):
    rows = C.read_rows(a.list, ["id"], a.limit)
    ids = [r["id"] for r in rows]
    ckfp = C.dir_fp(a.ckpt, ["transformer"])
    shape = common_shape(a, ids)
    sigma, tinfo = resolve_t(a)
    hp = hparams(a, ckfp, shape, tinfo); hp_fp = C.fp(hp)
    from utils_local.motive.outpath import check_out
    check_out(a.out, "grads")                                           # 결과는 ROOT/workdir 아래만
    os.makedirs(a.out, exist_ok=True)
    if a.num_gpus > 1:
        rc = MG.run_on_gpus("utils_local.motive.grads", argv, a.num_gpus, os.path.join(a.out, "_log"),
                            done_fn=lambda: sum(os.path.exists(os.path.join(a.out, i + ".json")) for i in ids), total=len(ids),
                            desc=f"[grads] ×{a.num_gpus}gpu")
        if rc:
            return rc
        d, s, m = status(a, ids, hp_fp)
        miss = [i for i in ids if i not in d and i not in s]
        if miss:
            print(f"[grads] 없는 gradient {len(miss)}/{len(ids)} (예 {miss[:3]}) → 입력 확인 후 같은 명령으로 다시", file=sys.stderr, flush=True); return 3
        print(f"[Done] grads: {len(d)} clip, latent 단계에서 빠짐 {len(s)} -> {a.out}", flush=True); return 0
    mine = SH.shard_items(ids, a.shard_id, a.num_shards, block=a.batch_size)
    d, s, m = status(a, mine, hp_fp)
    gsk = C.read_skipped(a.out)
    for i in sorted(s):                                                      # 옛 gradient 가 남아 merge 에 들어가지 않게 지움
        C.remove_quiet(os.path.join(a.out, i + ".npy"), os.path.join(a.out, i + ".json"))
        if i not in gsk:
            C.add_skipped(a.out, i, hp_fp, "latent skipped (frame < T)")
    bad = origin_mismatch(a, rows, [i for i in mine if i not in s and i not in m])
    for i, why in sorted(bad.items()):                                       # 출처가 맞지 않음: 옛 gradient 도 지우고 계산하지 않음
        C.remove_quiet(os.path.join(a.out, i + ".npy"), os.path.join(a.out, i + ".json"))
        d.discard(i)
        print(f"[grads] {i}: 출처 불일치 — {why} → 계산하지 않음 (끝에 rc 3)", file=sys.stderr, flush=True)
    if not a.video_root:
        print("[grads] --video_root 없음: latent·mask 의 공통 출처 대조를 건너뜀 (모양만 확인)", file=sys.stderr, flush=True)
    todo = [i for i in mine if i not in d and i not in s and i not in m and i not in bad]
    print(f"[grads] {len(d)} done, {len(s)} skipped, {len(m)} 입력 없음, {len(todo)} to do (shard {a.shard_id}/{a.num_shards}, "
          f"mask {a.mask}, reduce {a.mot_reduce}, t {a.t}) -> {a.out}", flush=True)
    if s:
        print(f"[grads] latent 단계에서 빠진 clip {len(s)} (예 {sorted(s)[:3]}) — `latents valid` 목록을 쓸 것, 끝에 rc 3", file=sys.stderr, flush=True)
    if m:
        print(f"[grads] latent·mask 가 없는 clip (예 {sorted(m)[:3]}) — 끝에 rc 3", file=sys.stderr, flush=True)
    if todo:
        from utils_local.lora_train.backbone import WanBackend
        dev = C.setup_device(a.device)
        tr = (tr_loader or C.factory("MOTIVE_TR_FACTORY", default_loader))(a.ckpt, dev)
        tr.to(dev).eval()                                                   # dtype 은 loader 가 정함 (wan.load_transformer = bf16; diffusers 가 fp32 로 두는 작은 module 은 그대로)
        tr.requires_grad_(True)
        if a.grad_ckpt and hasattr(tr, "enable_gradient_checkpointing"):
            tr.enable_gradient_checkpointing()
        be = WanBackend(a)
        P = FastfoodProjector(a.proj_dim, a.proj_seed, a.proj_block, dev, cache_gb=a.proj_cache_gb, use_S=bool(a.proj_S))
        eps = torch.randn(shape, generator=torch.Generator().manual_seed(a.eps_seed), dtype=torch.float32)
        bar = SH.progress(len(mine), len(mine) - len(todo), f"[grads] s{a.shard_id}", "clip")
        for bt in C.batches(todo, a.batch_size):
            items = C.parallel_map(lambda i: load_item(a, i), bt, a.read_workers)
            for it in items:
                if tuple(it["x0"].shape) != shape:
                    raise SystemExit(f"[grads] {it['id']}: latent 모양 {tuple(it['x0'].shape)} ≠ 첫 clip {shape} (ε_fix 를 공유할 수 없음)")
                t0 = time.time()
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                L = grad_one(tr, be, it, eps, sigma, a.mot_reduce, dev)
                y, gfull = project_grads(tr, P)
                tr.zero_grad(set_to_none=True)
                yn = float(y.norm())
                if not (np.isfinite(float(L)) and np.isfinite(yn)):
                    raise SystemExit(f"[grads] {it['id']}: loss {float(L)} · ‖y‖ {yn} 가 유한하지 않음")
                zero = yn == 0.0                                                 # 예: mask 가 전부 0 → 영 벡터를 그대로 (influence 0)
                g = np.zeros(a.proj_dim, np.float32) if zero else (y / yn).float().cpu().numpy().astype(np.float32)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                sec = time.time() - t0
                peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None
                i = it["id"]
                jp = os.path.join(a.out, i + ".json")
                if os.path.exists(jp):                                       # 덮어쓰다 끊겨도 옛 json 으로 승인되지 않게
                    os.remove(jp)
                C.atomic_write(os.path.join(a.out, i + ".npy"), lambda f: np.save(f, g))
                C.write_json(jp, {"id": i, "loss": float(L), "grad_norm_proj": yn, "zero_grad": zero, "grad_norm_full": gfull, "sec": sec,
                                  "peak_vram_gb": peak, "conf_fp": conf_of(a, i, hp_fp), "hp_fp": hp_fp, "hp": hp,
                                  "lat": lat_fp(a, i), "mask_fp": mask_fp(a, i), "latent_shape": list(shape), "F_v": it["T"],
                                  "n_params": P.last_len, "device": str(dev),
                                  "inputs": {"lat_dir": os.path.abspath(a.lat_dir), "flow_dir": os.path.abspath(a.flow_dir) if a.flow_dir else "",
                                             "mask": a.mask}})
                bar.update(1); bar.set_postfix_str(f"{sec:.1f}s/clip L={float(L):.3g}")
        bar.close()
    if m or s or bad:
        return 3
    print(f"[Done] grads shard {a.shard_id}/{a.num_shards}: {len(mine)} clip -> {a.out}", flush=True)
    return 0


def merge(argv):
    ap = argparse.ArgumentParser(prog="grads merge")
    ap.add_argument("--list", required=True); ap.add_argument("--grad_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from utils_local.motive.outpath import check_out
    check_out(a.out, "grads merge")
    ids = [r["id"] for r in C.read_rows(a.list, ["id"])]
    sk = C.read_skipped(a.grad_dir)
    G, hps, miss, skip, stale, zero = [], set(), [], [], [], []
    for i in ids:
        j = C.read_json(os.path.join(a.grad_dir, i + ".json")); p = os.path.join(a.grad_dir, i + ".npy")
        if not (j and os.path.exists(p)):
            (skip if i in sk else miss).append(i); continue
        inp = j.get("inputs") or {}
        ns = argparse.Namespace(lat_dir=inp.get("lat_dir", ""), flow_dir=inp.get("flow_dir", ""), mask=inp.get("mask", "none"))
        if not inp or conf_of(ns, i, j.get("hp_fp")) != j.get("conf_fp"):
            stale.append(i); continue
        G.append(np.load(p).astype(np.float32)); hps.add(j.get("hp_fp"))
        if j.get("zero_grad"):
            zero.append(i)
    bad = False
    for name, xs in (("gradient 없음", miss), ("latent 단계에서 빠짐 (목록을 `latents valid` 로)", skip), ("입력 지문이 바뀜 (다시 계산)", stale)):
        if xs:
            print(f"[grads merge] {name}: {len(xs)}/{len(ids)} (예 {xs[:3]})", file=sys.stderr, flush=True); bad = True
    if bad:
        return 3
    if len(hps) != 1:
        print(f"[grads merge] clip 마다 설정 (hp_fp) 이 다름: {sorted(map(str, hps))[:5]} → 같은 설정으로 다시", file=sys.stderr, flush=True); return 3
    G = np.stack(G)
    C.atomic_write(a.out, lambda f: np.savez(f, ids=np.array(ids), G=G, hp_fp=np.array(hps.pop()),
                                             zero_ids=np.array(zero, dtype=str)))
    print(f"[Done] grads merge: {len(ids)} clip G {G.shape} (영 gradient {len(zero)}: {zero[:5]}) -> {a.out}", flush=True)
    return 0


def main(argv=None, tr_loader=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["merge"]:
        return merge(argv[1:])
    return run(parse(argv), argv, tr_loader)


if __name__ == "__main__":
    raise SystemExit(main())
