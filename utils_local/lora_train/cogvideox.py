"""CogVideoX-5B backend (lora_train.train --backbone cogvideox) + 학습 data 준비 (prep) + 생성 pipeline (jepa_reward.gen --backbone cogvideox).

기준 = VideoREPA 공식 finetune code (고치지 않고 계산만 옮김): utils_local/third_party/VideoREPA @ 8d581dc (github aHapBean/VideoREPA, Apache-2.0)
  F = finetune/, M = finetune/models/cogvideox_t2v_align/lora_trainer.py
  - transformer: diffusers CogVideoXTransformer3DModel (M:92 은 정렬 head 를 붙인 subclass; head 는 repa loss 가 따로 가짐 = losses/repa.py RepaHead)
  - LoRA (F/trainer.py:246–253, F/schemas/args.py:87–89): peft LoraConfig(r, lora_alpha, init_lora_weights=True, target_modules
      to_q·to_k·to_v·to_out.0) 를 transformer.add_adapter; 학습 param fp32 (F/trainer.py:274 cast_training_params). 기본 r 128 · alpha 64
      (F/scripts/multigpu_VideoREPA_5B_lora.sh). 저장 = CogVideoXPipeline.save_lora_weights(transformer_lora_layers=get_peft_model_state_dict)
      (F/trainer.py:785–796) → <out>/pytorch_lora_weights.safetensors ("transformer." 접두 key) → 공개 VideoREPA_5B LoRA 와 같은 loader
      (physbench/vrepa_gen.py: load_lora_weights + fuse_lora(lora_scale = alpha/r) = inference/generate.py:116–117·163–170) 로 읽힘.
  - 학습 목표 (M:249–424): t ~ randint(0, 1000) (M:256), x_t = scheduler.add_noise(x0, ε, t) = √ᾱ_t x0 + √(1−ᾱ_t) ε (M:264),
      latent 순서 [B, F, C, H, W] (M:262), RoPE = get_3d_rotary_pos_embed(grid_type "slice", max_size = grid) (M:266–281·462–488),
      v = transformer(x_t, text, t) (M:283), x̂0 = get_velocity(v, x_t, t) = √ᾱ_t x_t − √(1−ᾱ_t) v (M:416),
      L = mean_B mean((1/(1−ᾱ_t))·(x̂0 − x0)²) (M:418–424). scheduler = CogVideoXDPMScheduler.from_pretrained (M:96) 의 alphas_cumprod.
  - data (F/datasets/t2v_dataset.py:186–230, F/datasets/utils.py:155–224, F/datasets/data_transform.py:28–84):
      frame = 영상 전체 [0, n) 에서 간격 n // T 로 앞 T 장 (n < T 면 마지막 frame 반복), 짧은 변 기준 가운데 crop (center_crop_th_tw)
      → bilinear (align_corners True, antialias) 로 H×W → x/255·2−1. latent = VAE encode latent_dist.sample() · scaling_factor (M:118–119).
      text = T5 (tokenizer max_length 226 padding, truncation, add_special_tokens) 의 [0] (M:130–141). 공식 해상도 49×480×720 (8N+1 frame).
여기서 다르게 한 것 (공식은 8 GPU deepspeed): sample() 의 noise 를 clip 마다 고정 seed (stem 의 sha256) 로 (공식은 precompute 한 번의 무작위),
  VAE fp32 (공식 bf16), transformer bf16 + autocast (공식 deepspeed bf16 engine), noise·t 는 Generator(seed·1000003+step) (Wan arm 과 같은 틀),
  latent 를 [C, F, H, W] 로 저장해 학습 때 [B, F, C, H, W] 로 돌림.
  optimizer (owner 2026-11-17): 기본 --cog_optim videorepa = 공식 AdamW (wd 1e-4, β (0.9, 0.999) = 실제 DeepSpeed 동작 (아래 주의), eps 1e-8)
  + WarmupDecayLR (warmup 100, 끝에 0; DeepSpeed 의미상 처음 두 update 의 lr 은 0)
  을 torch.optim.AdamW + step 함수 lr 로 (아래 warmup_decay_lr; conf "optim" 에 들어가 resume 조건). --cog_optim same_as_wan = Wan arm 과 같은 것.

  python -m utils_local.lora_train.cogvideox prep --ckpt ckpt/original_ckpt/ours/CogVideoX-5b --clips <csv path,caption> --root . \
      --out datasets/physical_aware/aux_latents/cogvideox_480x720_T=49 --H 480 --W 720 --T 49 [--limit n] [--batch_size 1] [--vae_tiling 1]
  prep 출력 = jepa_reward/aux_data.py 와 같은 꼴 (<stem>.pt {latents [16, F, H/8, W/8] fp32, prompt_embeds [226, 4096] bf16, caption, stem, T, H, W},
  manifest.json + "backbone": "cogvideox"). 이어 하기: aux_data 와 같은 규칙 (T·H·W·caption·model_id·prep·src 가 같은 .pt 만 건너뜀, tmp → rename).
  GPU 여러 장 (2026-11-18): prep --num_shards n --shard_id i (행 번호 % n == i 만, manifest 안 씀) → 다 끝나면 prep --merge_only 1 (전체 확인 후 manifest; 없는 clip 이 있으면 멈춤).
  이어 하기 판정은 <out>/_meta/<stem>.json 을 먼저 봄 (aux_data 와 같은 기록)."""
import argparse
import csv
import hashlib
import json
import os
import signal

import numpy as np
import torch
import torch.nn.functional as F

from utils_local.lora_train.lazy_data import pick_batch

TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0"]       # F/schemas/args.py:89
LORA_NAME = "pytorch_lora_weights.safetensors"              # inference/generate.py:164 (vrepa_gen.LORA_NAME)
MAX_TEXT = 226                                              # transformer config max_text_seq_length (M:134)
PREP = ("VideoREPA t2v_dataset: range(0,n,n//T)[:T] (pad last); center_crop_th_tw + bilinear align_corners antialias; x/255*2-1; "
        "VAE fp32 latent_dist mean+std*randn(seed=sha256(stem)) * scaling_factor; T5 226 tok; v1")
TEACHER_PREP = "cogvideox.read_clip(T,H,W) (VideoREPA frame rule) → teacher_frames (첫 frame 빼고 bicubic, ImageNet 정규화) v1"
OBJECTIVE = "v_pred DDPM: t~U{0..999}, x_t=add_noise, x0hat=get_velocity, w=1/(1-acp) (VideoREPA lora_trainer.compute_loss) v1"


# ---------------------------------------------------------------- data (공식 frame·resize 규칙)
def frame_indices(n, T):
    """F/datasets/utils.py:194–224 (frame_idxs [None, None] → 0..n): n < T 면 전부 + 마지막 반복, 아니면 range(0, n, n // T) 의 앞 T."""
    if n < T:
        return list(range(n)) + [n - 1] * (T - n)
    return list(range(0, n, n // T))[:T]


def center_crop_resize(x, H, W):
    """F/datasets/data_transform.py:28–52·73–84 (CenterCropResizeVideo, top_crop False): x [T, 3, h, w] float."""
    h, w = x.shape[-2:]
    tr = H / W
    if h / w > tr:
        nh, nw = int(w * tr), w
    else:
        nh, nw = h, int(h / tr)
    i, j = int(round((h - nh) / 2.0)), int(round((w - nw) / 2.0))
    x = x[..., i:i + nh, j:j + nw]
    return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=True, antialias=True)


def read_clip(path, T, H, W):
    """→ [T, 3, H, W] float 0–255 (공식 dataset 의 frame; repa teacher 도 같은 frame 을 씀). 읽을 frame 이 없으면 None."""
    import av
    fr = []
    with av.open(path) as c:
        for f in c.decode(video=0):
            fr.append(f.to_ndarray(format="rgb24"))
    if not fr:
        return None
    idx = frame_indices(len(fr), T)
    x = torch.from_numpy(np.stack([fr[i] for i in idx])).permute(0, 3, 1, 2).float()
    return center_crop_resize(x, H, W).clamp(0, 255)


def check_size(H, W, T):
    if H % 16 or W % 16:
        raise SystemExit(f"[cogvideox] H {H}, W {W} 는 16 의 배수여야 함 (VAE 8 × patch 2)")
    if T < 1 or (T - 1) % 8:
        raise SystemExit(f"[cogvideox] T {T}: 공식 규칙 8N+1 (latent frame 홀수 → VAE decode 가 T frame 을 돌려줌)")


def stem_seed(stem):
    return int(hashlib.sha256(stem.encode()).hexdigest()[:8], 16)


def encode_text(tok, te, prompts, dev):
    """M:130–141 (batch): tokenizer max_length 226 padding·truncation·special token → text_encoder(...)[0]."""
    ids = tok(prompts, padding="max_length", max_length=MAX_TEXT, truncation=True, add_special_tokens=True, return_tensors="pt").input_ids
    with torch.no_grad():
        return te(ids.to(dev))[0]


def encode_video(vae, x, stems):
    """x [B, 3, T, H, W] (−1..1) → latent [B, 16, F, H/8, W/8] = (mean + std·ε_stem)·scaling_factor (M:118–119 의 sample(), clip 마다 고정 ε)."""
    with torch.no_grad():
        d = vae.encode(x.to(vae.device, vae.dtype)).latent_dist
        z = []
        for k, s in enumerate(stems):
            e = torch.randn(d.mean[k].shape, generator=torch.Generator().manual_seed(stem_seed(s)), dtype=torch.float32)
            z.append((d.mean[k].float() + d.std[k].float() * e.to(d.mean.device)) * vae.config.scaling_factor)
    return torch.stack(z).cpu()


def make_encoder(a):
    """→ enc(xs [T, 3, H, W] 0–255 목록, captions, stems) = (latent [B, 16, F, h, w], prompt_embeds [B, 226, D] bf16 CPU). 모델을 올리는 부분 (시험에서 바꿔 끼움)."""
    from diffusers import AutoencoderKLCogVideoX
    from transformers import T5EncoderModel, T5Tokenizer
    dev = torch.device(a.device)
    # 공식 M:87 은 AutoTokenizer; 이 env 는 protobuf 가 없어 fast 변환이 안 됨 → model_index 의 T5Tokenizer (pipeline 이 쓰는 것) 로 읽음
    tok = T5Tokenizer.from_pretrained(a.ckpt, subfolder="tokenizer", local_files_only=True)
    te = T5EncoderModel.from_pretrained(a.ckpt, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True)
    vae = AutoencoderKLCogVideoX.from_pretrained(a.ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    vae.enable_slicing()
    if a.vae_tiling:
        vae.enable_tiling()                                          # F/trainer.py:155–158 (enable_slicing·tiling 기본 True)

    def enc(xs, captions, stems):
        te.to(dev)
        emb = encode_text(tok, te, captions, dev).to(torch.bfloat16).cpu()
        te.to("cpu"); vae.to(dev)
        x = torch.stack([(xx / 255.0 * 2.0 - 1.0).permute(1, 0, 2, 3) for xx in xs])          # [B, 3, T, H, W]
        lat = encode_video(vae, x, stems)
        vae.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return lat, emb
    return enc


def cmd_prep(a):
    from utils_local.jepa_reward.aux_data import check_shard_args, clip_fp, dup_stems, has_meta, meta_done, meta_path, write_meta
    from utils_local.jepa_reward.wan import ckpt_fp
    check_shard_args(a, "cogvideox prep")
    check_size(a.H, a.W, a.T)
    rows = list(csv.DictReader(open(a.clips)))
    if a.limit:
        rows = rows[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    stem = lambda r: os.path.splitext(os.path.basename(r["path"]))[0]
    dup = dup_stems([r["path"] for r in rows])
    if dup:
        raise SystemExit(f"[cogvideox prep] 서로 다른 clip 이 같은 stem 을 씀: {dup[:5]}")
    mpath = os.path.join(a.out, "manifest.json")
    old = json.load(open(mpath)) if os.path.exists(mpath) else {}
    if old and old.get("backbone") != "cogvideox":
        raise SystemExit(f"[cogvideox prep] {a.out} 는 다른 backbone ({old.get('backbone', 'wan')}) 의 data 폴더")
    mid = ckpt_fp(a.ckpt, ["vae", "text_encoder", "tokenizer"])       # 내용 지문 (앞·뒤 1 MiB sha256 + 크기 + HF etag; Codex r1)
    prep = f"{PREP}; vae_tiling={int(a.vae_tiling)}; root={os.path.abspath(a.root)}"   # tiling·영상 root 가 다르면 다시 계산 (Codex r1·optim r2)
    same = old.get("model_id") == mid and old.get("prep") == prep
    src = dict(old.get("src") or {}) if same else {}
    fp = {stem(r): clip_fp(a.root, r) for r in rows}

    def want(r):
        return {"T": a.T, "H": a.H, "W": a.W, "src": fp[stem(r)], "model_id": mid, "prep": prep}

    def done(r):
        p = os.path.join(a.out, stem(r) + ".pt")
        if meta_done(a.out, stem(r), want(r)):                 # 끝난 .pt 를 매번 torch.load 하지 않음 (64,000 clip)
            src[stem(r)] = fp[stem(r)]
            return True
        if has_meta(a.out, stem(r)):                           # 기록이 있는데 조건이 다름 = 다른 조건의 결과 (옛 판 확인으로 승인하지 않음)
            return False
        if not os.path.exists(p) or src.get(stem(r)) != fp[stem(r)]:
            return False
        d = torch.load(p, map_location="cpu", weights_only=False)
        ok = (d["T"], d["H"], d["W"], d["caption"]) == (a.T, a.H, a.W, r["caption"])
        if ok:                                                 # 옛 판이 만든 .pt: 다음부터는 기록으로 판정
            write_meta(a.out, stem(r), dict(want(r), size=os.path.getsize(p)))
        return ok

    def write_manifest(order):
        m = {"stems": order, "T": a.T, "H": a.H, "W": a.W, "clips": os.path.abspath(a.clips), "root": os.path.abspath(a.root),
             "model_id": mid, "prep": prep, "src": src, "backbone": "cogvideox"}       # clip csv·영상 root 는 절대 경로 (학습 repa teacher 가 그대로 읽음)
        tmp = f"{mpath}.tmp.{os.getpid()}"       # GPU 여러 장에서 method 를 동시에 돌려도 임시 파일이 겹치지 않게
        with open(tmp, "w") as f:
            json.dump(m, f, indent=1)
        os.replace(tmp, mpath)
    if a.merge_only:                                           # 계산 없이 전체 확인 → manifest
        miss = [stem(r) for r in rows if not done(r)]
        if miss:
            raise SystemExit(f"[cogvideox prep] merge: 없는 clip {len(miss)} 개 → manifest 를 쓰지 않고 멈춤: {miss[:5]}")
        write_manifest([stem(r) for r in rows])
        print(f"[Done] cogvideox prep merge: {len(rows)} clip -> {a.out}", flush=True)
        return 0
    shard = a.num_shards > 1
    mine = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard_id]
    todo = [r for r in mine if not done(r)]
    print(f"[cogvideox prep] {len(mine) - len(todo)} done, {len(todo)} to do (batch {a.batch_size})"
          + (f" (shard {a.shard_id}/{a.num_shards})" if shard else "") + f" -> {a.out}", flush=True)
    todo_s = {stem(r) for r in todo}
    kept = {stem(r) for r in mine if stem(r) not in todo_s}
    if todo:
        enc = make_encoder(a)
        for k in range(0, len(todo), a.batch_size):
            chunk = todo[k:k + a.batch_size]
            xs = [read_clip(os.path.join(a.root, r["path"]), a.T, a.H, a.W) for r in chunk]
            bad = [stem(r) for r, x in zip(chunk, xs) if x is None]
            if bad:
                raise SystemExit(f"[cogvideox prep] frame 을 읽을 수 없는 clip: {bad}")
            lat, emb = enc(xs, [r["caption"] for r in chunk], [stem(r) for r in chunk])
            for j, r in enumerate(chunk):
                if not (torch.isfinite(lat[j]).all() and torch.isfinite(emb[j].float()).all()):
                    raise SystemExit(f"[cogvideox prep] {stem(r)}: latent·embedding 이 유한하지 않음")
                p = os.path.join(a.out, stem(r) + ".pt")
                if has_meta(a.out, stem(r)):                   # 덮어쓰는 도중 끊겨도 옛 조건의 기록으로 승인되지 않게
                    os.remove(meta_path(a.out, stem(r)))
                torch.save({"latents": lat[j].float(), "prompt_embeds": emb[j], "caption": r["caption"], "stem": stem(r),
                            "T": a.T, "H": a.H, "W": a.W}, f"{p}.tmp.{os.getpid()}")
                os.replace(f"{p}.tmp.{os.getpid()}", p)
                write_meta(a.out, stem(r), dict(want(r), size=os.path.getsize(p)))
                kept.add(stem(r)); src[stem(r)] = fp[stem(r)]
                if not shard:
                    write_manifest([stem(x_) for x_ in rows if stem(x_) in kept])
                print(f"[cogvideox prep] {stem(r)} latent {tuple(lat[j].shape)}", flush=True)
    if shard:
        print(f"[Done] cogvideox prep shard {a.shard_id}/{a.num_shards}: {len(mine)} clip 확인 (manifest 는 --merge_only 1 이 씀) -> {a.out}", flush=True)
        return 0
    write_manifest([stem(r) for r in rows if stem(r) in kept])
    print(f"[Done] cogvideox prep: {len(kept)} clip -> {a.out}", flush=True)
    return 0


# ---------------------------------------------------------------- optimizer (공식 VideoREPA, owner 2026-11-17)
# F/scripts/multigpu_VideoREPA_5B_lora.sh → accelerate DeepSpeed (F/accelerate_config.yaml → F/configs/zero2.yaml):
#   optimizer AdamW (torch_adam, adam_w_mode), lr·weight_decay = "auto" ← args (F/schemas/args.py:64–74: lr 는 script 의 1e-4, weight_decay 1e-4,
#   beta1 0.9, beta2 0.95, epsilon 1e-8; F/trainer.py:296–306 get_optimizer → DummyOptim(betas=(beta1, beta2), eps, wd)).
#   scheduler WarmupDecayLR, warmup_min_lr 0 · warmup_max_lr lr · warmup_num_steps lr_warmup_steps (100) · total_num_steps train_steps
#   (F/trainer.py:322–331; accelerate 가 "auto" 를 채움: accelerate/accelerator.py 의 deepspeed scheduler 값). clip 1.0 (F/trainer.py:489–491).
#   주의 (2026-11-17 확인, Codex optim r1): DummyOptim 이 넘긴 betas 는 실제로 쓰이지 않음 — accelerate/utils/deepspeed.py:37 가 optimizer
#   defaults 중 lr·weight_decay 만 남기고, accelerator.py:2331 도 그 둘만 zero2.yaml 의 "auto" 에 채움; zero2.yaml 의 AdamW params 에는 betas·eps
#   가 없음 → 실제 공식 실행의 β = DeepSpeed AdamW 기본 (0.9, 0.999), eps 1e-8. 그래서 기본 β2 = 0.999 (실제 공식 동작);
#   args.py 에 적힌 값 (0.95) 은 --cog_beta2 0.95 로 고를 수 있음 (conf "optim" 에 들어가 resume 조건).
OPT_BETA1, OPT_EPS, OPT_WD = 0.9, 1e-8, 1e-4
SCHED_IMPL = "deepspeed WarmupDecayLR: lr(k) = max_lr·g(k−1), g(−1)=0, g(i<W)=log(i+1)/log(W), g(i≥W)=max(0,(N−i)/max(1,N−W)), W=max(2,warmup) v1"


def warmup_decay_lr(step, max_lr, warmup, total, min_lr=0.0):
    """DeepSpeed WarmupDecayLR (warmup_type "log") 를 optimizer step k (0 부터) 의 lr 로. DeepSpeed 는 생성 때 last_batch_iteration −1 의
    lr (= min_lr) 을 넣고 optimizer.step 뒤에 scheduler.step 을 부르므로 k 번째 update 의 lr = 식(k − 1)."""
    import math
    W = max(2, warmup)
    i = step - 1
    if i < 0:
        return min_lr
    if i < W:
        g = math.log(i + 1) / math.log(W)
    else:
        g = max(0.0, (total - i) / max(1.0, total - W))
    return min_lr + (max_lr - min_lr) * g


# ---------------------------------------------------------------- 학습 backend
def rotary(tr_cfg, F_lat, H_lat, W_lat, device):
    """M:462–488 prepare_rotary_positional_embeddings (height = H_lat·8 → grid = H_lat / patch; 5B 는 patch_size_t 없음)."""
    from diffusers.models.embeddings import get_3d_rotary_pos_embed
    gh, gw = H_lat // tr_cfg.patch_size, W_lat // tr_cfg.patch_size
    pt = getattr(tr_cfg, "patch_size_t", None)
    base = F_lat if pt is None else (F_lat + pt - 1) // pt
    return get_3d_rotary_pos_embed(embed_dim=tr_cfg.attention_head_dim, crops_coords=None, grid_size=(gh, gw), temporal_size=base,
                                   grid_type="slice", max_size=(gh, gw), device=device)


def _detach(x):
    if torch.is_tensor(x):
        return x.detach()
    if isinstance(x, dict):
        return {k: _detach(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_detach(v) for v in x)
    return x


def decode_frames(vae, z):
    """AutoencoderKLCogVideoX._decode 의 비-tiling 경로 그대로 (frame batch 마다 decoder + conv_cache) → [B, 3, T, H, W].
    aprx_vjs 의 no-grad decode 와 decode_vjp 가 같은 연산이 되도록 tiling 을 쓰지 않음 (Codex r1: tiled forward ≠ 비-tiled VJP)."""
    Fz = z.shape[2]
    fb = vae.num_latent_frames_batch_size
    nb, rem = max(Fz // fb, 1), Fz % fb
    cache, dec = None, []
    for i in range(nb):
        zi = z[:, :, fb * i + (0 if i == 0 else rem):fb * (i + 1) + rem]
        if vae.post_quant_conv is not None:
            zi = vae.post_quant_conv(zi)
        out, cache = vae.decoder(zi, conv_cache=cache)
        dec.append(out)
    return torch.cat(dec, dim=2)


def decode_vjp(vae, z, gpix, frame_idx):
    """CogVideoX VAE decode 의 VJP (frame batch 하나씩; AutoencoderKLCogVideoX._decode 와 같은 frame batch 나눔·conv_cache 순서).
    z: 정규화 전 latent [B, 16, F, h, w] (= x̂0 / scaling_factor 의 입력, 여기선 이미 나눈 값), gpix: ∂S/∂(frame in [0,1]) [B, U, 3, H, W]
    (frame_idx 의 겹치지 않는 frame 순서). batch k 만 grad, 앞 batch 의 conv_cache 는 detach (cache 를 통한 gradient 는 버림:
    jepa_grad.wan_decode_vjp 의 causal cache stop-gradient 와 같은 근사). → ∂S/∂z."""
    pos = {int(t): n for n, t in enumerate(frame_idx)}
    if len(pos) != len(frame_idx):
        raise ValueError("decode_vjp: frame_idx 는 겹치지 않아야 함 (aprx_vjs.merge_repeated 뒤)")
    Fz = z.shape[2]
    fb = vae.num_latent_frames_batch_size
    nb = max(Fz // fb, 1)
    rem = Fz % fb
    gz = torch.zeros_like(z)
    cache, off = None, 0
    for i in range(nb):
        s0 = fb * i + (0 if i == 0 else rem)
        s1 = fb * (i + 1) + rem
        zi = z[:, :, s0:s1].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            h = vae.post_quant_conv(zi) if vae.post_quant_conv is not None else zi
            out, cache_new = vae.decoder(h, conv_cache=cache)
            n = out.shape[2]
            span = [t for t in range(off, off + n) if t in pos]
            if span:
                sel = torch.stack([out[:, :, t - off] for t in span], dim=1) * 0.5        # frame = (out + 1)/2 의 미분 0.5
                g = torch.stack([gpix[:, pos[t]] for t in span], dim=1).to(sel.dtype)
                gz[:, :, s0:s1] = torch.autograd.grad((sel * g).sum(), zi)[0].to(gz.dtype)
        cache = _detach(cache_new)
        off += n
        del out, cache_new
    return gz


def load_tr(ckpt, dev):
    from diffusers import CogVideoXTransformer3DModel
    return CogVideoXTransformer3DModel.from_pretrained(ckpt, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True).to(dev)


class CogVideoXBackend:
    name = "cogvideox"
    lora_name = LORA_NAME
    token_px = 16                     # VAE 8 × patch 2
    LOSSES = ("base", "repa", "aprx_vjs_loss", "vjs_draft", "vjs_rw", "vjs_rw_contrastive", "pgml_loss", "pgml_trans_loss", "ours_trans_loss",
              "vjs_infonce", "vjs_infonce_temporal")

    def __init__(self, a):
        self.a = a
        self.alpha = a.lora_alpha if getattr(a, "lora_alpha", None) is not None else a.rank / 2       # 공식 64/128
        self.ac = None
        self._rot = {}
        self.tr_cfg = None

    def check(self, loss_name, man):
        if loss_name not in self.LOSSES:
            raise SystemExit(f"[lora_train] --backbone cogvideox 는 loss {', '.join(self.LOSSES)} 만 ({loss_name} 은 Wan flow-matching x̂0·LoRA 전용)")
        if man.get("backbone") != "cogvideox":
            raise SystemExit(f"[lora_train] 학습 data 가 cogvideox 용이 아님 (manifest backbone {man.get('backbone')!r}; "
                             "python -m utils_local.lora_train.cogvideox prep 으로 만들기)")
        check_size(man["H"], man["W"], man["T"])
        if getattr(self.a, "cog_optim", "videorepa") == "videorepa" and self.a.steps < 3:
            raise SystemExit(f"[lora_train] --cog_optim videorepa 는 --steps ≥ 3 (DeepSpeed WarmupDecayLR 의 처음 두 update 는 lr 0; 지금 {self.a.steps})")

    def shift(self):
        return None

    def conf(self):
        c = {"backbone": "cogvideox", "lora_alpha": self.alpha, "lora_target": TARGET_MODULES, "lora_init": "peft default (kaiming A, zero B)",
             "objective": OBJECTIVE, "grad_ckpt": int(getattr(self.a, "grad_ckpt", 1))}
        c["optim"] = self.optim_conf()
        return c

    # -- optimizer (owner 2026-11-17: 공식 VideoREPA 설정)
    def optim_conf(self):
        if getattr(self.a, "cog_optim", "videorepa") == "same_as_wan":
            return {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0, "sched": "constant"}
        return {"name": "AdamW", "betas": [OPT_BETA1, float(getattr(self.a, "cog_beta2", 0.999))], "eps": OPT_EPS, "weight_decay": OPT_WD,
                "sched": "WarmupDecayLR(log warmup, min 0, linear decay to 0 at total)", "warmup": int(self.a.warmup_steps),
                "total": int(self.a.steps), "sched_impl": SCHED_IMPL}

    def make_optimizer(self, params):
        o = self.optim_conf()
        return torch.optim.AdamW(params, lr=self.a.lr, betas=tuple(o["betas"]), eps=o["eps"], weight_decay=o["weight_decay"])

    def set_lr(self, opt, step):
        """optimizer step k (0 부터) 에 쓰는 lr. videorepa = warmup_decay_lr(k); same_as_wan = 상수 (None)."""
        if getattr(self.a, "cog_optim", "videorepa") == "same_as_wan":
            return None
        lr = warmup_decay_lr(step, self.a.lr, int(self.a.warmup_steps), int(self.a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        return lr

    def load_scheduler(self, ckpt):
        from diffusers import CogVideoXDPMScheduler
        sch = CogVideoXDPMScheduler.from_pretrained(ckpt, subfolder="scheduler", local_files_only=True)    # M:96
        self.ac = sch.alphas_cumprod.float().cpu()
        self.n_train = sch.config.num_train_timesteps
        return sch

    def load_transformer(self, ckpt, dev):
        self.load_scheduler(ckpt)
        tr = load_tr(ckpt, dev)
        self.tr_cfg = tr.config
        return tr

    def inject(self, tr, rank):
        from peft import LoraConfig
        tr.requires_grad_(False)
        tr.add_adapter(LoraConfig(r=rank, lora_alpha=self.alpha, init_lora_weights=True, target_modules=TARGET_MODULES))
        names = []
        for n, p in tr.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()                                 # cast_training_params(fp32) (F/trainer.py:274)
                p.requires_grad_(True)
                names.append(n)
            else:
                p.requires_grad_(False)
        if not names:
            raise RuntimeError("LoRA 대상 Linear 가 없음")
        return sorted({n.rsplit(".lora_", 1)[0] for n in names})

    def lora_state(self, tr):
        from peft.utils import get_peft_model_state_dict
        return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(tr).items()}

    def load_lora_state(self, tr, sd):
        from peft.utils import set_peft_model_state_dict
        r = set_peft_model_state_dict(tr, sd, adapter_name="default")
        bad = list(getattr(r, "unexpected_keys", None) or [])
        if bad:
            raise RuntimeError(f"LoRA state 에 모르는 key {len(bad)} 개: {bad[:3]}")
        for n, p in tr.named_parameters():                              # set_peft 가 dtype 을 바꾸지 않게 다시 fp32
            if "lora_" in n and p.dtype != torch.float32:
                p.data = p.data.float()

    def save_lora(self, tr, path, **meta):
        """F/trainer.py:785–796 와 같은 형식 (CogVideoXPipeline.save_lora_weights) 을 tmp 폴더에 쓰고 path 로 rename, 그다음 .json."""
        from diffusers import CogVideoXPipeline
        out = os.path.dirname(os.path.abspath(path))
        tmpd = os.path.join(out, ".lora_tmp")
        os.makedirs(tmpd, exist_ok=True)
        CogVideoXPipeline.save_lora_weights(tmpd, transformer_lora_layers=self.lora_state(tr), weight_name=LORA_NAME)
        os.replace(os.path.join(tmpd, LORA_NAME), path)
        os.rmdir(tmpd)
        meta = dict(meta, lora_alpha=self.alpha, lora_scale=self.alpha / meta.get("rank", self.a.rank), format="diffusers CogVideoX peft (transformer.*)")
        with open(path + ".json.tmp", "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(path + ".json.tmp", path + ".json")

    def make_batch(self, data, step, bs, seed, shift=None):
        """(seed, step) → idx, x0 [B, F, C, H, W], ε, t (CPU). sig = √(1−ᾱ_t) (train_log 의 sigma 열; noise 표준편차)."""
        if self.ac is None:
            raise RuntimeError("load_transformer (scheduler) 를 먼저")
        idx = pick_batch(data, step, bs, seed)
        g = torch.Generator().manual_seed(seed * 1000003 + step)
        x0 = torch.stack([data[i]["latents"] for i in idx]).float().permute(0, 2, 1, 3, 4).contiguous()     # M:262
        eps = torch.randn(x0.shape, generator=g)
        t = torch.randint(0, self.n_train, (len(idx),), generator=g)                                      # M:256
        acp = self.ac[t]
        return {"step": step, "idx": idx, "x0": x0, "eps": eps, "t": t, "acp": acp, "sig": (1 - acp).sqrt()}

    def prepare(self, b, dev):
        v5 = lambda x: x.view(-1, 1, 1, 1, 1)
        sa, s1 = v5(b["acp"].sqrt()), v5((1 - b["acp"]).sqrt())
        b["xt"] = (sa * b["x0"] + s1 * b["eps"]).to(dev)                    # add_noise (M:264)
        b["x0d"] = b["x0"].to(dev)
        b["sa"], b["s1a"], b["w"] = sa.to(dev), s1.to(dev), v5(1 / (1 - b["acp"])).to(dev)
        b["sd"] = b["s1a"]
        return b

    def forward(self, tr, b, c, grad, dev):
        Bn, Fl, _, Hl, Wl = b["xt"].shape
        key = (Fl, Hl, Wl, str(dev))
        if key not in self._rot:
            self._rot[key] = rotary(self.tr_cfg or tr.config, Fl, Hl, Wl, dev) if (self.tr_cfg or tr.config).use_rotary_positional_embeddings else None
        with torch.set_grad_enabled(grad), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            dt = tr.patch_embed.proj.weight.dtype                          # 바탕 가중치 dtype (GPU = bf16)
            return tr(hidden_states=b["xt"].to(dt), encoder_hidden_states=c.to(dt), timestep=b["t"].to(dev),
                      image_rotary_emb=self._rot[key], return_dict=False)[0].float()

    def x0hat(self, b, v):
        return b["sa"] * b["xt"] - b["s1a"] * v                             # get_velocity (M:416)

    def dx0_dv(self, b):
        return -b["s1a"]

    def noise_level(self, b):
        """motion loss 의 시간 가중 λ0·(1 − t/T) 에 쓰는 값 (PGML 식: t/T_diff)."""
        return float((b["t"].float() / self.n_train).mean())

    def noise_levels(self, b):
        """샘플마다의 t/T_diff [B] (motion sched 의 batch > 1: λ_i = λ0·(1 − t_i/T))."""
        return b["t"].float() / self.n_train

    def motion_latent(self, x0hat):
        """[B, F, C, H, W] → motion loss 입력 [B, C, F, H, W]."""
        return x0hat.permute(0, 2, 1, 3, 4)

    def base_output(self, tr, fwd):
        """LoRA 를 끈 바탕 모델의 예측 (peft adapter)."""
        tr.disable_adapters()
        try:
            return fwd(False)
        finally:
            tr.enable_adapters()

    def sample_noise(self, x0, g, shift=None):
        """b18_train: positive latent [B, C, F, H, W] → 학습 항 (make_batch 와 같은 규칙)."""
        x0 = x0.permute(0, 2, 1, 3, 4).contiguous()
        eps = torch.randn(x0.shape, generator=g)
        t = torch.randint(0, self.n_train, (x0.shape[0],), generator=g)
        acp = self.ac[t]
        return {"x0": x0, "eps": eps, "t": t, "acp": acp, "sig": (1 - acp).sqrt()}

    def per_sample(self, v, b):
        return (b["w"] * (self.x0hat(b, v) - b["x0d"]) ** 2).reshape(v.shape[0], -1).mean(dim=1)      # M:418–423

    def blocks(self, tr):
        return tr.transformer_blocks

    def token_grid(self, xt):
        return xt.shape[1], xt.shape[3] // 2, xt.shape[4] // 2

    # -- aprx_vjs 용 decode (Wan 경로는 losses/aprx_vjs.py 에 그대로)
    def load_vae(self, ckpt, dev):
        from diffusers import AutoencoderKLCogVideoX
        vae = AutoencoderKLCogVideoX.from_pretrained(ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(dev)
        vae.requires_grad_(False)
        # tiling·slicing 안 씀: decode 와 VJP 가 같은 frame-batch 연산 (decode_frames). VJP 의 backward 저장량을 줄이려 VAE gradient
        # checkpointing (diffusers 가 grad 가 켜졌을 때만 resnet·block 단위로 다시 계산; 값은 같음; Codex r3: 480×720 frame batch 하나 ≈ 125 GiB)
        if int(getattr(self.a, "vae_grad_ckpt", 1)):
            vae.enable_gradient_checkpointing()
        return vae

    def decode(self, vae, x0hat):
        """x̂0 [B, F, C, h, w] → 영상 [B, 3, T, H, W] (−1..1 근처; pipeline decode_latents = permute · 1/scaling_factor · vae.decode)."""
        return decode_frames(vae, x0hat.permute(0, 2, 1, 3, 4).float() / vae.config.scaling_factor)

    def decode_vjp(self, vae, x0hat, gpix, frame_idx):
        sf = vae.config.scaling_factor
        gz = decode_vjp(vae, x0hat.detach().permute(0, 2, 1, 3, 4).float() / sf, gpix, frame_idx)
        return (gz / sf).permute(0, 2, 1, 3, 4).contiguous()


# ---------------------------------------------------------------- 생성 (jepa_reward.gen --backbone cogvideox)
GEN_DEFAULTS = {"H": 480, "W": 720, "T": 49, "nfe": 50, "guidance": 6.0, "fps": 8}     # inference/generate.py (vrepa_gen 머리말 줄 번호)
# 해상도·frame·step 은 모두 인자 (prep --H --W --T, train 은 data 의 값, gen --H --W --T --nfe). 공식 = 480×720×49 (offline 본 실험 기본).
# online 4090 은 owner 허락 (2026-11-17) 으로 낮춘 값: 288×432×25 (공식과 같은 2:3 비, 8N+1 frame → latent 7 (홀수), token 18×27 이 repa ds 3 으로 나눠짐).
#   결과 폴더 이름에 H×W×T 가 들어가 공식 해상도 결과와 섞이지 않게 shell 이 조립.
ONLINE_DEFAULTS = {"H": 288, "W": 432, "T": 25}


def lora_rank_alpha(lora_file, rank, alpha):
    """LoRA 옆 .json (train.py 가 씀) 이 있으면 그 rank·alpha 를 쓰고, 인자와 다르면 멈춤. 없으면 (공개 LoRA) 인자 그대로."""
    j = lora_file + ".json"
    if os.path.exists(j):
        m = json.load(open(j))
        r_, a_ = m.get("rank"), m.get("lora_alpha")
        if rank is not None and r_ is not None and rank != r_:
            raise SystemExit(f"[gen] --rank {rank} 가 {j} 의 rank {r_} 와 다름")
        if alpha is not None and a_ is not None and float(alpha) != float(a_):
            raise SystemExit(f"[gen] --lora_alpha {alpha} 가 {j} 의 lora_alpha {a_} 와 다름")
        rank, alpha = r_ if r_ is not None else rank, a_ if a_ is not None else alpha
    if rank is None or alpha is None:
        raise SystemExit(f"[gen] CogVideoX LoRA 의 rank·alpha 를 모름 ({j} 없음) → --rank R --lora_alpha A")
    return rank, alpha


def load_pipeline(ckpt, lora_file=None, rank=None, alpha=None, cpu_offload=True):
    """vrepa_gen.build_pipe (공식 inference 의 pipeline·LoRA fuse·DPM trailing·VAE slicing/tiling) 를 그대로 씀."""
    from types import SimpleNamespace
    from utils_local.physbench import vrepa_gen
    if lora_file and os.path.basename(lora_file) != vrepa_gen.LORA_NAME:
        raise SystemExit(f"[gen] CogVideoX LoRA 파일 이름은 {vrepa_gen.LORA_NAME} 이어야 함 (공식 loader): {lora_file}")
    ns = SimpleNamespace(model_path=ckpt, lora_path=os.path.dirname(os.path.abspath(lora_file)) if lora_file else "",
                         lora_alpha=alpha, lora_rank=rank, offload="model" if cpu_offload else "none")
    return vrepa_gen.build_pipe(ns)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--ckpt", required=True); p.add_argument("--clips", required=True); p.add_argument("--out", required=True)
    p.add_argument("--root", default="."); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--H", type=int, default=480); p.add_argument("--W", type=int, default=720); p.add_argument("--T", type=int, default=49)
    p.add_argument("--batch_size", type=int, default=1); p.add_argument("--vae_tiling", type=int, default=1); p.add_argument("--device", default="cuda")
    from utils_local.jepa_reward.aux_data import add_shard_args
    add_shard_args(p)
    a = ap.parse_args(argv)
    if a.batch_size < 1:
        raise SystemExit("--batch_size ≥ 1")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return cmd_prep(a)
    except KeyboardInterrupt:
        print("[cogvideox prep] 중단 (신호; 같은 명령으로 이어서)", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
