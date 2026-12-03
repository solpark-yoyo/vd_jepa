"""B9 LoRA trainer (Wan2.2-TI2V-5B): --loss 하나를 고르면 같은 data·step·seed 로 LoRA 를 학습한다.

  python -m utils_local.lora_train.train --loss base --ckpt <Wan2.2-TI2V-5B-Diffusers> --data <aux_data 출력> --out <LoRA 폴더> \
      --steps 4 --batch_size 1 --lr 1e-4 --rank 16 --seed 0 [loss 별 인자]
같은 것 (모든 arm): clip 순서 batch_of(n, step, bs, seed) (jepa_reward.train 과 같음), noise·σ = Generator(seed·1000003 + step)
  (jepa_reward.aux = B3c 와 같은 순서 → aprx_vjs_loss arm 은 B3c 와 같은 batch), LoRA 초기값 torch.manual_seed(seed) 뒤 inject,
  timestep 1000σ, flow shift = ckpt scheduler, AdamW (wd 0), clip 1.0. 보조 항의 무작위 (rSVD 등) 는 따로 seed 한 generator.
step: x_t = (1−σ)x0 + σε, v* = ε − x0 → pre (no_grad 준비) → v_θ (grad) → L_base = Σ w·mean((v−v*)²)/Σw → aux surrogate
  → g_base, g_aux (따로 autograd.grad) → λ (fixed λ0 | gradnorm λ0·‖g_base‖/‖g_aux‖, LoRA param 기준) → grad = base_coef·g_base + λ·g_aux.
출력 (<out>): train_log.csv (step, clips, sigma, terms, total, base, <aux>, lambda, gnorm_base, gnorm_aux, aux_extra, sec, peak_vram_mib),
  resume.pt (step 마다; LoRA·optimizer·추가 head·step·conf), loss_curve.{png,json} (step 마다), 끝나면 lora.safetensors (+ .json; gen.py --lora 로 씀)
  와 extra.pt (repa projector 등, 생성에는 안 씀).
이어 하기: 같은 명령 → resume.pt 다음 step (conf 가 다르면 멈춤), lora.safetensors 가 있고 그 .json 의 conf 가 같으면 아무것도 안 함. --stop_after n: 시험용.
conf 의 "ident" = 실제 입력의 식별자 (절대 경로 + 파일 크기·mtime 의 hash): Wan ckpt (transformer·vae·scheduler), 학습 latent (<stem>.pt +
  manifest 의 src), clip 목록 csv (내용 sha256), V-JEPA 2 (쓰는 loss 만), REPA teacher (repa 만). 값이 바뀌면 이어 하지 않고 멈춤.
L_base = Σ_i w_i·L_i / B (w 없음 = 1 → 평균; vjs_rw 는 w 를 데이터 전체 평균 가중치로 나눈 값 = 고정 정규화).
gradient clip 상한 = 1.0 × (batch 안 가중치 평균) (가중치 없는 loss 는 1.0 그대로): batch 1 에서 clip(w·g, 1) ≈ clip(g, 1) 로 가중치가 사라지지
  않게 clip(w·g, w) = w·clip(g, 1) (2026-11-17 Codex r2). loss·gradient 가 유한하지 않으면 저장 전에 멈춤.
--backbone (2026-11-17 B16): wan (기본; 위 그대로, conf·출력·resume 지문이 옛 판과 같음) | cogvideox (lora_train/cogvideox.py: VideoREPA 공식 finetune 의
  v-prediction DDPM 목표·peft LoRA (r·--lora_alpha)·RoPE, data = cogvideox prep 폴더, 완료 파일 <out>/pytorch_lora_weights.safetensors).
  바탕 모델마다 다른 부분은 lora_train/backbone.py 의 backend 객체 (ctx["bk"]) 로만 부름. cogvideox 에서 되는 loss: base·repa·aprx_vjs_loss·
  vjs_draft·vjs_rw(_contrastive) (motion·vjs_dpo 는 Wan 전용 → 멈춤).
--lazy_data 1 (2026-11-18, OpenVid 64,000 clip): clip 을 getitem 에서 .pt 로 읽음 (lazy_data.LazyClips, 최근 --lazy_cache 개만 RAM). conf 의 data = stem 목록의 hash,
  latent 지문 = (이름·크기·앞뒤 1 MiB sha256). --epochs E: step 수 = E·ceil(N / batch_size) 를 계산해 conf "steps" 에 기록, epoch 마다 seed 로 섞은 순열을 앞에서부터
  잘라 모든 clip 을 정확히 한 번 (마지막 batch 는 작을 수 있음; --steps 는 무시). --lazy_data 0 (기본) 의 conf·결과·resume 지문은 옛 판과 같음.
motion loss 의 --lambda_mode sched + batch > 1 (--lazy_data 1 일 때만): 샘플마다 λ_i = λ0·(1 − σ_i) (sched_batch_class). batch 1 과 --lazy_data 0 은 motion.py 그대로 (batch > 1 이면 멈춤)."""
import argparse
import copy
import csv
import hashlib
import json
import os
import time

import torch

from utils_local.jepa_reward import wan
from utils_local.jepa_reward.train import batch_of  # noqa: F401  (옛 경로로 쓰는 code 를 위해 남김)
from utils_local.lora_train import backbone as BB
from utils_local.lora_train import lazy_data as LD
from utils_local.lora_train import losses as L

COMMON = ("loss", "steps", "batch_size", "lr", "rank", "seed")
LOG_COLS = ["step", "clips", "sigma", "terms", "total", "base", "aux", "lambda", "gnorm_base", "gnorm_aux", "aux_extra", "sec", "peak_vram_mib"]


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", required=True, help=f"{', '.join(L.REGISTRY)}")
    ap.add_argument("--backbone", default="wan", choices=["wan", "wan21", "cogvideox"])
    ap.add_argument("--expect_clips", default="", help="주면 학습 data manifest 의 stem 이 이 csv 앞 --expect_n 줄 (0 = 전체) 과 같은지 GPU lock 안에서 먼저 확인")
    ap.add_argument("--expect_n", type=int, default=0)
    ap.add_argument("--lora_alpha", type=float, default=None, help="cogvideox 만: 없으면 rank/2 (VideoREPA 64/128). Wan 은 쓰지 않음")
    ap.add_argument("--grad_ckpt", type=int, default=1, help="transformer gradient checkpointing (1 = 켬, 옛 판과 같음)")
    ap.add_argument("--cog_optim", default="videorepa", choices=["videorepa", "same_as_wan"],
                    help="cogvideox 만: videorepa = 공식 AdamW wd 1e-4 β (0.9, --cog_beta2) + WarmupDecayLR warmup 100 (owner 2026-11-17), same_as_wan = Wan 과 같은 AdamW wd 0 LR 상수")
    ap.add_argument("--cog_beta2", type=float, default=0.999, help="cogvideox videorepa optimizer 의 β2 (실제 공식 DeepSpeed 실행 = 0.999; args.py 표기 0.95)")
    ap.add_argument("--warmup_steps", type=int, default=100, help="cogvideox --cog_optim videorepa 의 warmup step (공식 lr_warmup_steps 100)")
    ap.add_argument("--vae_grad_ckpt", type=int, default=1, help="cogvideox aprx_vjs: VAE decode VJP 의 gradient checkpointing (값 같음, 메모리만)")
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True, help="jepa_reward.aux_data 출력 폴더")
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=2); ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--lr_sched", default="const", choices=["const", "cosine"], help="wan·wan21 만: const = LR 상수 (옛 판), cosine = PGML 논문 (App. A.8) cosine 감쇠 (conf 에 들어감)")
    ap.add_argument("--lambda_mode", default=None, choices=[None, "fixed", "gradnorm", "sched"],
                    help="없으면 loss 기본 (aprx_vjs gradnorm, repa fixed, motion (pgml_loss 등) sched = λ0·(1−σ))")
    ap.add_argument("--lambda0", type=float, default=None, help="없으면 loss 기본 (aprx_vjs 0.1, repa 0.5 = VideoREPA proj_coeff, vjs_draft 1)")
    # aprx_vjs_loss · vjs_draft
    ap.add_argument("--vjepa", default="ckpt/original_ckpt/vjepa2-vitl-fpc64-256")
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--p", type=int, default=2); ap.add_argument("--q", type=int, default=1)
    ap.add_argument("--sign", type=float, default=1.0); ap.add_argument("--jepa_T", type=int, default=8); ap.add_argument("--jepa_stride", type=int, default=2)
    ap.add_argument("--offload_transformer", type=int, default=1)
    # repa (VideoREPA TRD)
    ap.add_argument("--repa_teacher", default="VideoMAEv2", choices=["VideoMAEv2", "vjepa2"])
    ap.add_argument("--repa_teacher_ckpt", default="", help="없으면 VideoMAEv2 = ckpt/original_ckpt/baselines/videorepa/teacher/VideoMAEv2/"
                    "vit_b_k710_dl_from_giant.pth, vjepa2 = --vjepa")
    ap.add_argument("--repa_layer", type=int, default=None, help="없으면 wan 13 / cogvideox 18 (VideoREPA align_layer)")
    ap.add_argument("--repa_ds", type=int, default=None, help="없으면 wan 1 / wan21 2 / cogvideox 3 (VideoREPA downsampler k=s=3)")
    ap.add_argument("--repa_margin", type=float, default=0.1); ap.add_argument("--repa_projector_dim", type=int, default=2048)
    ap.add_argument("--clip_root", default=".", help="manifest 의 clip csv 의 path 기준 폴더 (repa teacher 가 원 frame 을 읽음)")
    ap.add_argument("--teacher_cache", default="", help="없으면 <data>/repa_teacher/<teacher>_<H>x<W>")
    ap.add_argument("--teacher_batch", type=int, default=1)
    # vjs_rw
    ap.add_argument("--rw_weights", default="")
    # B14 motion loss (pgml_loss · pgml_trans_loss · ours_trans_loss)
    ap.add_argument("--motion_ref", type=int, default=1, help="1 = LoRA 끈 바탕 모델 x̂0 의 L_motion 도 기록 (aux_extra ref·d; 학습엔 안 씀)")
    ap.add_argument("--stop_after", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--log_dir", default="", help="train_log.csv·loss_curve 를 둘 폴더 (없으면 --out; B14 는 workdir/…/record 로 — 2026-11-17 Codex B14 r7)")
    ap.add_argument("--lazy_data", type=int, default=0, help="1 = clip·teacher feature 를 필요할 때 디스크에서 읽음 (conf 형식이 달라 0 인 결과와 섞이지 않음)")
    ap.add_argument("--lazy_cache", type=int, default=32, help="--lazy_data 1: RAM 에 둘 최근 clip 수 (결과에 영향 없음, conf 밖)")
    # 고정 probe 평가 (lora_train/probe.py; 학습에 영향 없음, conf 밖)
    ap.add_argument("--probe_n", type=int, default=0, help=">0 이면 학습 data 앞 n clip × --probe_sigmas 고정 (ε, σ) 에서 base·motion loss 를 no_grad 로 잼 → <log_dir>/probe_log.csv")
    ap.add_argument("--probe_sigmas", default="0.3,0.5,0.7"); ap.add_argument("--probe_every", type=int, default=5)
    ap.add_argument("--probe_batch", type=int, default=4); ap.add_argument("--probe_seed", type=int, default=777)
    ap.add_argument("--epochs", type=int, default=0, help="--lazy_data 1 전용: >0 이면 step 수 = epochs·ceil(N / batch_size), epoch 마다 모든 clip 을 정확히 한 번 (--steps 무시)")
    return ap


def sched_batch_class(cls):
    """motion loss 의 sched + batch > 1: L_aux = Σ_i w_i·L_i / B, w_i = (1 − σ_i) / mean(1 − σ), λ = λ0·mean(1 − σ) → λ·∇L_aux = ∇ Σ_i λ0(1 − σ_i)·L_i / B.
    L_i = motion 함수의 per_video. batch 하나짜리 조각 (--epochs 의 마지막 batch) 은 w = 1 이라 motion.py 의 batch 1 식과 같음."""
    class SchedBatch(cls):
        def __init__(self, a):
            one = copy.copy(a)
            one.batch_size = 1                                # motion.py 의 batch 1 확인은 옛 판 그대로 두고, batch > 1 은 이 class 가 맡음
            super().__init__(one)
            self.a, self.w = a, None

        def conf(self):
            return dict(super().conf(), lambda_sched="per_sample: lambda_i = lambda0*(1-sigma_i)")

        def _weights(self, ctx, b):
            bk = ctx.get("bk")
            s = bk.noise_levels(b) if bk is not None and bk.name == "cogvideox" else b["sig"]
            m = 1.0 - s.float()
            self.w = m / m.mean()

        def pre(self, ctx, b):
            self._weights(ctx, b)
            super().pre(ctx, b)

        def aux(self, ctx, b, v):
            self._weights(ctx, b)
            return super().aux(ctx, b, v)

        def motion(self, x0hat):
            r = super().motion(x0hat)
            return dict(r, loss=(self.w.to(r["per_video"]) * r["per_video"]).mean())
    SchedBatch.__name__ = cls.__name__
    return SchedBatch


def loss_class(a):
    cls = L.get(a.loss)
    from utils_local.lora_train.losses.motion import MotionLoss
    if a.lazy_data and issubclass(cls, MotionLoss) and (a.lambda_mode or "sched") == "sched" and a.batch_size > 1:
        return sched_batch_class(cls)
    return cls


def make_batch(data, step, bs, seed, shift):
    """(seed, step) → idx, x0, ε, σ (CPU). 모든 loss 에 같은 값 (loss 는 이것을 읽기만)."""
    idx = LD.pick_batch(data, step, bs, seed)
    g = torch.Generator().manual_seed(seed * 1000003 + step)
    x0 = torch.stack([data[i]["latents"] for i in idx]).float()
    eps = torch.randn(x0.shape, generator=g)
    sig = wan.flow_sigma(torch.rand(len(idx), generator=g), shift)
    return {"step": step, "idx": idx, "x0": x0, "eps": eps, "sig": sig}


def _h(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:16]


def path_id(p, subs=None):
    """파일 = {path, size, mtime}; 폴더 = {path, files, hash (상대 경로·크기·mtime)} (subs 가 있으면 그 하위 파일·폴더만). 없으면 {path, missing}."""
    ap_ = os.path.abspath(p)
    if os.path.isfile(ap_):
        st = os.stat(ap_)
        return {"path": ap_, "size": st.st_size, "mtime": int(st.st_mtime)}
    if not os.path.isdir(ap_):
        return {"path": ap_, "missing": True}
    items = []
    for sub in (subs or [""]):
        top = os.path.join(ap_, sub)
        if os.path.isfile(top):
            st = os.stat(top); items.append([sub, st.st_size, int(st.st_mtime)]); continue
        for dp, dn, fn in os.walk(top):
            dn[:] = sorted(d for d in dn if not d.startswith("."))
            for f in sorted(fn):
                if f.startswith(".") or f.endswith((".lock", ".tmp")):
                    continue
                q = os.path.join(dp, f); st = os.stat(q)
                items.append([os.path.relpath(q, ap_), st.st_size, int(st.st_mtime)])
    return {"path": ap_, "files": len(items), "hash": _h(items)}


def file_sha(p):
    if not p or not os.path.isfile(p):
        return {"path": os.path.abspath(p) if p else "", "missing": True}
    return {"path": os.path.abspath(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]}


def teacher_ckpt(a):
    return a.repa_teacher_ckpt or ("ckpt/original_ckpt/baselines/videorepa/teacher/VideoMAEv2/vit_b_k710_dl_from_giant.pth"
                                   if a.repa_teacher == "VideoMAEv2" else a.vjepa)


def idents(a, loss, man, stems):
    """실제 입력의 식별자 (conf["ident"]). 같은 이름의 다른 ckpt·clip·latent 로 이어 하거나 완료로 건너뛰지 않게."""
    clips = man.get("clips", "")
    if clips and not os.path.isabs(clips):                  # clip_paths 와 같은 기준
        clips = os.path.join(a.clip_root, clips)
    if getattr(a, "lazy_data", 0):                          # 64,000 clip: 이름·크기·앞뒤 1 MiB 만 읽음
        lat = LD.quick_ids(a.data, stems)
    else:
        lat = [[s, file_sha(os.path.join(a.data, s + ".pt"))] for s in stems]   # latent 는 작아서 내용 sha256 (Codex r1: size·mtime 만으로는 부족)
        for x in lat:
            x[1].pop("path", None)
    d = {"ckpt": path_id(a.ckpt, ["model_index.json", "transformer", "vae", "scheduler"]),
         "data": {"path": os.path.abspath(a.data), "hash": _h([lat, (man.get("src") or {}), man.get("model_id"), man.get("prep")])},
         "clips": file_sha(clips)}
    if getattr(a, "lazy_data", 0):
        d["data"]["fp"] = LD.FP_KIND
    if loss.name in ("aprx_vjs_loss", "vjs_draft") or (loss.name == "repa" and a.repa_teacher == "vjepa2"):
        d["vjepa"] = path_id(a.vjepa)
    if loss.name == "repa":
        d["teacher"] = path_id(teacher_ckpt(a))
    return d


def make_conf(a, loss, stems, shift, ident=None, extra=None):
    c = {k: getattr(a, k) for k in COMMON}
    c.update(loss=loss.name, ckpt=os.path.basename(os.path.normpath(a.ckpt)),
             data=f"{os.path.basename(os.path.normpath(a.data))}:{','.join(stems)}", shift=shift)
    if getattr(a, "lazy_data", 0):                            # conf 는 step 마다 resume.pt 에 저장 → stem 목록 대신 hash
        c.update(data=f"{os.path.basename(os.path.normpath(a.data))}:{json.dumps(LD.stems_key(stems), sort_keys=True)}", lazy_data=1, epochs=a.epochs)
    c.update(loss.conf())
    if extra:                                 # backend 값 (Wan = {} → 옛 conf 그대로)
        c.update(extra)
    if ident is not None:
        c["ident"] = ident
    return json.loads(json.dumps(c))          # JSON 왕복과 같은 꼴 (tuple → list): .json 에 쓴 conf 와 그대로 비교되게


def conf_diff(old, new):
    if "ident" in new and "ident" not in (old or {}):
        return "옛 형식 conf (입력 식별자 ident 없음) — 같은 입력인지 확인할 수 없음. 이 폴더를 옆으로 옮기고 다시 학습"
    return {k: (old.get(k), v) for k, v in new.items() if old.get(k) != v}


def bk_reader(bk):
    from utils_local.lora_train import cogvideox
    return cogvideox.read_clip


def bk_teacher_prep(bk):
    from utils_local.lora_train import cogvideox
    return cogvideox.TEACHER_PREP


def clip_paths(man, root):
    root = man.get("root", root)                               # cogvideox prep manifest 는 영상 root 를 적어 둠 (Wan manifest 에는 없음 → 옛 동작)
    rows = list(csv.DictReader(open(man["clips"] if os.path.isabs(man["clips"]) else os.path.join(root, man["clips"]))))
    out = {os.path.splitext(os.path.basename(r["path"]))[0]: os.path.join(root, r["path"]) for r in rows}
    for s, v in (man.get("src") or {}).items():                # 학습에 실제로 쓴 clip 의 경로 (csv 뒤쪽에 같은 이름이 있어도)
        if isinstance(v, dict) and v.get("path"):
            out[s] = os.path.join(root, v["path"])
    return out


def main(argv=None):
    a = parser().parse_args(argv)
    LD.check_args(a, "lora_train")
    loss = loss_class(a)(a)
    bk = BB.get(a.backbone)(a)
    if a.lr_sched != "const" and a.backbone == "cogvideox":
        raise SystemExit("[lora_train] --lr_sched 는 wan·wan21 만 (cogvideox 는 --cog_optim)")
    man = json.load(open(os.path.join(a.data, "manifest.json")))
    if a.epochs:                                              # bk 가 a 를 들고 있어 CogVideoX lr schedule 의 총 step 도 이 값
        a.steps = a.epochs * LD.steps_per_epoch(len(man["stems"]), a.batch_size)
    bk.check(loss.name, man)
    os.makedirs(a.out, exist_ok=True)
    stems = man["stems"]
    if a.expect_clips:                                        # 공용 latent 폴더를 다른 실행이 바꾼 경우 섞지 않음
        rows = list(csv.DictReader(open(a.expect_clips)))
        want = [os.path.splitext(os.path.basename(r["path"]))[0] for r in (rows[:a.expect_n] if a.expect_n else rows)]
        if stems != want:
            raise SystemExit(f"[lora_train] {a.data}/manifest.json 의 stem {len(stems)} 개가 clip csv 앞 {len(want)} 개와 다름 → 멈춤")
    if not stems:
        raise SystemExit(f"[lora_train] {a.data} 에 clip 이 없음")
    shift = bk.shift()
    conf = make_conf(a, loss, stems, shift, idents(a, loss, man, stems), bk.conf())
    lora_path, rpath = os.path.join(a.out, bk.lora_name), os.path.join(a.out, "resume.pt")
    if os.path.exists(lora_path + ".json"):
        old = json.load(open(lora_path + ".json")).get("conf") or {}
        if old != conf:
            raise SystemExit(f"[lora_train] {a.out} 에 다른 설정의 LoRA 가 있음: {conf_diff(old, conf)}")
        if os.path.exists(lora_path):
            if a.probe_n > 0:                                 # probe 를 요청했는데 끝난 LoRA 에 맞는 probe 기록이 없으면 옛 결과를 내놓지 않음 (Codex r1)
                from utils_local.lora_train.probe import complete as _probe_complete
                if not _probe_complete(a, a.log_dir or a.out, conf, len(stems)):
                    raise SystemExit(f"[lora_train] {lora_path} 는 끝났지만 지금 probe 설정 (--probe_*) 의 기록이 없음 → 다른 --out 으로 다시 학습")
            print(f"[lora_train] 이미 끝남: {lora_path}"); return 0
        print(f"[lora_train] {lora_path}.json 은 있는데 가중치가 없음 → resume.pt 에서 다시 저장 (없으면 처음부터)", flush=True)
    data = (LD.LazyClips(a.data, stems, a.lazy_cache, a.epochs) if a.lazy_data
            else [torch.load(os.path.join(a.data, s + ".pt"), map_location="cpu", weights_only=False) for s in stems])
    dev = torch.device(a.device)
    ctx = {"a": a, "dev": dev, "stems": stems, "data": data, "bk": bk}
    if loss.name == "repa":                                   # teacher feature 는 고정 → clip 마다 한 번 (teacher 를 학습 중 GPU 에 안 둠)
        from utils_local.lora_train.losses.repa import cache_teacher, teacher_size
        tck = teacher_ckpt(a)
        Ht, Wt = teacher_size(man["H"], man["W"], loss.ds, px=bk.token_px)
        cache = a.teacher_cache or os.path.join(a.data, "repa_teacher", f"{a.repa_teacher}_{Ht}x{Wt}")
        ctx["teacher_feats"], ctx["teacher_dim"] = cache_teacher(a.repa_teacher, tck, stems, lambda: clip_paths(man, a.clip_root), cache,
                                                                 man["T"], man["H"], man["W"], loss.ds, dev, a.teacher_batch,
                                                                 src={s: (man.get("src") or {}).get(s) for s in stems},
                                                                 teacher_id=conf["ident"]["teacher"],
                                                                 **({"lazy_cache": a.lazy_cache} if a.lazy_data else {}),
                                                                 **({} if bk.name == "wan" else {"px": bk.token_px} if bk.name == "wan21" else {"reader": bk_reader(bk), "prep": bk_teacher_prep(bk), "px": bk.token_px}))
    tr = bk.load_transformer(a.ckpt, dev)
    for prm in tr.parameters():
        prm.requires_grad_(False)
    torch.manual_seed(a.seed)                                 # LoRA 초기값: 모든 arm 같음
    names = bk.inject(tr, a.rank)
    if a.grad_ckpt:
        tr.enable_gradient_checkpointing()
    ctx["tr"] = tr
    loss.setup(ctx)
    lora_params = [prm for prm in tr.parameters() if prm.requires_grad]
    params = lora_params + loss.extra_params()
    opt = bk.make_optimizer(params)                           # Wan: AdamW(lr, wd 0) 그대로; CogVideoX: 공식 VideoREPA (cogvideox.py)
    step0 = 0
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu", weights_only=False)
        if st["conf"] != conf:
            raise SystemExit(f"[lora_train] resume.pt 설정이 다름: {conf_diff(st['conf'], conf)}")
        bk.load_lora_state(tr, st["lora"]); loss.load_extra_state(st.get("extra", {})); opt.load_state_dict(st["opt"]); step0 = st["step"]
        print(f"[lora_train] resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    with open(os.path.join(a.out, "conf.json.tmp"), "w") as f_:          # resume 설정 확인을 통과한 뒤에 씀 (Codex B14 r3)
        json.dump(conf, f_, indent=1)
    os.replace(os.path.join(a.out, "conf.json.tmp"), os.path.join(a.out, "conf.json"))
    print(f"[lora_train] loss {loss.name} (aux {loss.aux_name}, λ {loss.lambda_mode} {loss.lambda0}, base_coef {loss.base_coef}) | LoRA {len(names)} layer "
          f"+ extra {sum(p.numel() for p in loss.extra_params()) / 1e6:.2f} M | backbone {bk.name} | clips {len(stems)} steps {a.steps} batch {a.batch_size} seed {a.seed} shift {shift}",
          flush=True)
    os.makedirs(a.log_dir or a.out, exist_ok=True)
    log = os.path.join(a.log_dir or a.out, "train_log.csv")
    if step0 == 0 and os.path.exists(log):                    # resume.pt 없이 남은 log (step 1 이전 끊김) 는 새로
        os.replace(log, log + ".stale")
    if step0 > 0 and os.path.exists(log):                     # resume.pt 보다 뒤 step 의 줄 (기록 뒤·저장 전 끊김) 은 지우고 다시 함
        with open(log, newline="") as f_:
            rows_ = list(csv.reader(f_))
        keep = [r for r in rows_[1:] if r and r[0].isdigit() and int(r[0]) <= step0]
        if len(keep) != len(rows_) - 1:
            with open(log + ".tmp", "w", newline="") as f_:
                csv.writer(f_).writerows(rows_[:1] + keep)
            os.replace(log + ".tmp", log)
            print(f"[lora_train] train_log.csv: resume step {step0} 보다 뒤 줄 {len(rows_) - 1 - len(keep)} 개를 지우고 다시 함", flush=True)
    from utils_local.lora_train.probe import Probe
    probe = Probe(a, loss, bk, data, stems, a.log_dir or a.out, train_conf=conf, step0=step0)
    probe.trim(step0)
    if probe.due(step0, a.steps):                             # step 0 = 학습 전 (resume 이면 그 step 이 비었을 때만)
        probe.run(step0, tr, dev)
    new = not os.path.exists(log)
    fl = open(log, "a", newline=""); lw = csv.writer(fl)
    if new:
        lw.writerow(LOG_COLS); fl.flush()
    terms = " ".join(["base"] + ([loss.aux_name] if loss.aux_name else []))
    for step in range(step0, a.steps):
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        b = bk.make_batch(data, step, a.batch_size, a.seed, shift)
        bk.prepare(b, dev)                                    # xt·sd·(Wan target·timestep | CogVideoX t·√ᾱ·가중치) 를 device 로
        c = torch.stack([data[i]["prompt_embeds"] for i in b["idx"]]).to(dev, torch.bfloat16)

        def fwd(grad):
            return bk.forward(tr, b, c, grad, dev)
        ctx["fwd"] = fwd
        loss.pre(ctx, b)
        tr.train()
        loss.before_grad_forward(ctx, b)
        v = fwd(True)
        per = bk.per_sample(v, b)
        w = loss.base_weights(ctx, b)
        w = torch.ones_like(per) if w is None else w.to(per)
        cmax = float(w.mean()) if loss.base_weights(ctx, b) is not None else 1.0    # clip 상한 = 1·batch 평균 가중치 (아래)
        base = (w * per).sum() / len(per)                    # w 없음 = 평균; vjs_rw 의 w 는 이미 데이터 전체 평균으로 나눔 (batch 안 상쇄 없음)
        ax = loss.aux(ctx, b, v)
        gb = torch.autograd.grad(base, params, retain_graph=ax is not None, allow_unused=True)
        gb = [torch.zeros_like(p_) if x is None else x for x, p_ in zip(gb, params)]
        nlo = len(lora_params)
        nb = float(torch.sqrt(sum((x.float() ** 2).sum() for x in gb[:nlo])))
        if ax is not None:
            sur, aval, extra = ax
            ga = torch.autograd.grad(sur, params, allow_unused=True)
            ga = [torch.zeros_like(p_) if x is None else x for x, p_ in zip(ga, params)]
            na = float(torch.sqrt(sum((x.float() ** 2).sum() for x in ga[:nlo])))
        else:
            ga, aval, extra, na = None, None, {}, 0.0
        lam = loss.lam(nb, na)
        if not all(map(lambda x: x == x and abs(x) != float("inf"), (float(base), nb, na, lam) + ((aval,) if aval is not None else ()))):
            raise SystemExit(f"[lora_train] step {step + 1}: loss·gradient 가 유한하지 않음 (base {float(base)}, aux {aval}, |g_base| {nb}, "
                             f"|g_aux| {na}, λ {lam}) → optimizer·resume.pt 를 건드리지 않고 멈춤")
        opt.zero_grad(set_to_none=True)
        for i, p_ in enumerate(params):
            p_.grad = loss.base_coef * gb[i] + (lam * ga[i] if ga is not None else 0)
        try:                                                  # 합친 gradient 전체 (LoRA + 추가 head) 가 유한한지 (Codex r1)
            torch.nn.utils.clip_grad_norm_(params, cmax, error_if_nonfinite=True)
        except RuntimeError as e:
            raise SystemExit(f"[lora_train] step {step + 1}: 합친 gradient 가 유한하지 않음 ({e}) → optimizer·resume.pt 를 건드리지 않고 멈춤")
        lr_now = bk.set_lr(opt, step)                         # CogVideoX videorepa: step 의 WarmupDecayLR 값 (step 의 함수라 resume 에 상태 없음)
        if lr_now is not None:
            extra = dict(extra, lr=f"{lr_now:.6g}")
        opt.step()
        total = loss.base_coef * float(base) + (lam * aval if aval is not None else 0.0)
        peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0
        lw.writerow([step + 1, " ".join(stems[i] for i in b["idx"]), " ".join(f"{x:.3f}" for x in b["sig"].tolist()), terms, f"{total:.6f}",
                     f"{float(base):.6f}", "" if aval is None else f"{aval:.9g}", f"{lam:.4g}", f"{nb:.4g}", f"{na:.4g}",
                     ";".join(f"{k}={v_}" for k, v_ in extra.items()), f"{time.time() - t0:.1f}", f"{peak:.0f}"])
        fl.flush()
        # log 줄을 먼저 쓰고 resume.pt 를 저장 (2026-11-17 Codex B14 r1: 그 반대면 저장 뒤·기록 전에 끊길 때 그 step 줄이 영영 빠짐).
        #   기록 뒤·저장 전에 끊기면 다시 돌 때 resume.pt 의 step 보다 뒤 줄을 지우고 그 step 을 다시 함 (아래 log 정리).
        torch.save({"conf": conf, "step": step + 1, "lora": bk.lora_state(tr), "extra": loss.extra_state(), "opt": opt.state_dict()}, rpath + ".tmp")
        os.replace(rpath + ".tmp", rpath)
        try:
            if not a.lazy_data or (step + 1) % LD.PLOT_EVERY == 0 or step + 1 == a.steps:   # lazy: step 이 수만 개 → log 전체를 매 step 다시 읽지 않음
                from utils_local.jepa_reward.plot_loss import plot as _plot_loss
                _plot_loss(log)
        except Exception as _e:
            print(f"[plot_loss] 건너뜀: {_e}", flush=True)
        print(f"[lora_train] {loss.name} step {step + 1}/{a.steps}  base {float(base):.4f}"
              + ("" if aval is None else f"  {loss.aux_name} {aval:.4f}  λ {lam:.3g}") + f"  total {total:.4f}  |g_base| {nb:.3g} |g_aux| {na:.3g}  "
              f"{time.time() - t0:.1f} s  peak {peak:.0f} MiB", flush=True)
        del v, base, gb, ga, per
        if probe.due(step + 1, a.steps):                     # resume.pt 저장 뒤 (끊기면 다시 돌 때 그 step 을 재고 이어 감)
            probe.run(step + 1, tr, dev)
        if a.stop_after and step + 1 == a.stop_after and step + 1 < a.steps:     # == : 같은 명령을 다시 돌리면 그 step 뒤부터 끝까지
            print(f"[lora_train] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True); return 0
    if loss.extra_params():
        torch.save(loss.extra_state(), os.path.join(a.out, "extra.pt.tmp")); os.replace(os.path.join(a.out, "extra.pt.tmp"), os.path.join(a.out, "extra.pt"))
    bk.save_lora(tr, lora_path, conf=conf, layers=len(names), rank=a.rank, method=f"lora_train:{loss.name}")
    print(f"[Done] lora_train {loss.name} -> {lora_path}", flush=True)
    return 0


def _cli():
    """직접 실행: SIGTERM·Ctrl-C = "중단" (exit 130; resume.pt 는 step 마다 tmp → rename 이라 같은 명령으로 이어 함)."""
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return main()
    except KeyboardInterrupt:
        print("[lora_train] 중단 (신호; 같은 명령으로 resume.pt 에서 이어서)", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(_cli())
