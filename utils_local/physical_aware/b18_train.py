"""B18 InfoNCE LoRA 학습기 (Wan2.2-TI2V-5B): 학습 clip latent (aux_data) + VJS split (b18_report split) 로 losses/vjs_infonce.

  python -m utils_local.physical_aware.b18_train --loss vjs_infonce|vjs_infonce_temporal --split_score vjs|temporal --ckpt <Wan> --data <aux_data 폴더>
      --split <split.csv> --out <LoRA 폴더> --steps 40 --lr 1e-4 --rank 16 --seed 0 --vjepa <V-JEPA 2> [--batch_clips 4] [--n_neg_batch 1] [--n_pos 1]
      [--tau 0.1] [--lambda_mode gradnorm] [--lambda0 0.1] [--jepa_T 8] [--jepa_stride 2] [--offload_transformer 1] [--log_dir d] [--stop_after n]
  vjs_infonce = split 점수 Full VJS, vjs_infonce_temporal = Full VJS − Full VJS(frame shuffle) (같은 loss 식; 이름·split 만 다름 → LoRA 폴더가 따로).
lora_train/train.py 와 같은 틀 (같은 Wan LoRA 주입·초기값 torch.manual_seed(seed)·AdamW wd 0·gradient clip 1.0, backbone.WanBackend 의
  prepare·forward·per_sample·x0hat = train.py 의 L_FM·x̂0 와 같은 식).
step 의 batch (make_batch): Generator(seed·999983 + step) 로 negative 번호 randperm 앞 min(n_neg_batch, N) 개, positive 번호 randperm 앞
  batch_clips − n_neg_batch 개 (비복원), positive bank 순서 randperm; ε·σ = Generator(seed·1000003 + step) 로 randn(positive latent 꼴) 다음 rand.
  negative 는 FM 대상이 아님 (clean feature 로만). grad = g_FM + λ·g_con (anchor 평균; λ gradnorm = λ0·‖g_FM‖/‖g_con‖, LoRA param 기준).
출력: train_log.csv (lora_train 과 같은 열; terms "base con": base = L_FM (anchor 평균), aux = L_con (anchor 평균), total = base + λ·aux,
  clips = "anchor … | neg …", sigma = anchor 마다, gnorm_base·gnorm_aux (clip 전), aux_extra = cos_self·cos_pos·cos_neg·n_from_bank·n_anchor·n_neg·gnorm_total),
  clean_feats.pt (P·N feature, 기록용), resume.pt (step 마다; LoRA·optimizer·step·conf·그 step 의 log 행), 끝나면 lora.safetensors (+ .json; jepa_reward.gen --lora).
이어 하기: 같은 명령 → resume.pt 다음 step (conf 가 다르면 멈춤), lora.safetensors 와 같은 conf 의 .json 이 있으면 아무것도 안 함.
conf ident = Wan ckpt 지문 (wan.ckpt_fp) + latent 파일 내용 sha256 + manifest src + split csv 내용 sha256 + V-JEPA 2 경로 지문 → 바뀌면 섞지 않고 멈춤.
SIGTERM·Ctrl-C = "중단" (exit 130).
--lazy_data 1 (2026-11-18, OpenVid 64,000 clip): clip 을 필요할 때 읽음 (--lazy_cache 개만 RAM), clean feature 는 쓰는 순간 계산해 <out>/clean_feats/<stem>.pt 에 저장·재사용
  (clean_feats.pt 는 만들지 않음), positive bank = seed 로 고정한 --bank_clips 개 (step 마다 순서만 바뀜), negative 는 split 의 negative 에서 step 마다 뽑음.
  conf 의 data·pos·neg = 목록의 hash, latent 지문 = (이름·크기·앞뒤 1 MiB sha256). --epochs E: step 수 = E·ceil(positive 수 / (batch_clips − n_neg_batch)),
  epoch 마다 모든 positive 가 anchor 로 정확히 한 번."""
import argparse
import csv
import hashlib
import json
import os
import signal
import sys
import time
from types import SimpleNamespace

import torch

from utils_local.jepa_reward import wan
from utils_local.lora_train import backbone as BB
from utils_local.lora_train import lazy_data as LD
from utils_local.lora_train.losses.vjs_infonce import VjsInfoNCELoss
from utils_local.lora_train.train import LOG_COLS, _h, conf_diff, file_sha, path_id


class VjsInfoNCETemporalLoss(VjsInfoNCELoss):
    """`vjs_infonce_temporal`: vjs_infonce 와 같은 식, split 점수만 r = VJS − VJS(frame shuffle) (b18_report split --scores_shuffle)."""
    name = "vjs_infonce_temporal"


# loss 등록: setup(ctx) · step(ctx, b, c, params) → (g_FM, g_con, L_FM, L_con, 통계) · conf() · lam(). 이름이 LoRA 폴더·conf 를 가름.
LOSSES = {"vjs_infonce": VjsInfoNCELoss, "vjs_infonce_temporal": VjsInfoNCETemporalLoss}
SPLIT_OF = {"vjs_infonce": "vjs", "vjs_infonce_temporal": "temporal"}


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", default="vjs_infonce", choices=sorted(LOSSES))
    ap.add_argument("--split_score", default=None, choices=["vjs", "temporal"], help="없으면 loss 기본 (vjs_infonce vjs, _temporal temporal)")
    ap.add_argument("--backbone", default="wan", choices=["wan", "wan21", "cogvideox"], help="wan = Wan2.2-TI2V-5B, wan21 = Wan2.1-T2V-1.3B diffusers 폴더, cogvideox = CogVideoX-5B")
    ap.add_argument("--lora_alpha", type=float, default=None, help="cogvideox 만 (없으면 rank/2)"); ap.add_argument("--warmup_steps", type=int, default=100, help="cogvideox 만 (공식 WarmupDecayLR)")
    ap.add_argument("--cog_beta2", type=float, default=0.999, help="cogvideox 만")
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True, help="jepa_reward.aux_data 출력 폴더")
    ap.add_argument("--split", required=True, help="b18_report split 출력 csv (stem, label = pos|neg, score_kind)")
    ap.add_argument("--expect_clips", default="", help="주면 학습 latent manifest 의 stem 이 이 csv 앞 --expect_n 줄과 같은지 먼저 확인 (공용 폴더 보호)")
    ap.add_argument("--expect_n", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--log_dir", default="", help="train_log.csv·loss_curve 폴더 (없으면 --out)")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=None, help="쓰지 않음 (shell 공통 인자 호환; batch = --batch_clips)")
    ap.add_argument("--batch_clips", type=int, default=4, help="step 당 clip 수 B (negative 포함)")
    ap.add_argument("--n_neg_batch", type=int, default=1, help="batch 안 negative 수 (모자라면 전부)")
    ap.add_argument("--n_pos", type=int, default=1, help="anchor 당 positive 수 K (자기 clean 포함; K=1 = 보통 InfoNCE)")
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--vjepa", default="ckpt/original_ckpt/vjepa2-vitl-fpc64-256")
    ap.add_argument("--tau", type=float, default=None, help="없으면 0.1")
    ap.add_argument("--lambda_mode", default="gradnorm", choices=["fixed", "gradnorm"]); ap.add_argument("--lambda0", type=float, default=None, help="없으면 0.1")
    ap.add_argument("--jepa_T", type=int, default=8); ap.add_argument("--jepa_stride", type=int, default=2)
    ap.add_argument("--offload_transformer", type=int, default=1, help="1 = decode·V-JEPA 동안 transformer 를 CPU 로 (메모리만, 값 같음)")
    ap.add_argument("--stop_after", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--lazy_data", type=int, default=0, help="1 = clip·clean feature 를 필요할 때 읽음 (conf 형식이 달라 0 인 결과와 섞이지 않음)")
    ap.add_argument("--lazy_cache", type=int, default=32, help="--lazy_data 1: RAM 에 둘 최근 clip 수 (결과에 영향 없음, conf 밖)")
    ap.add_argument("--epochs", type=int, default=0, help="--lazy_data 1 전용: >0 이면 step 수 = epochs·ceil(positive 수 / (batch_clips − n_neg_batch)) (--steps 무시)")
    ap.add_argument("--bank_clips", type=int, default=256, help="--lazy_data 1: positive bank 로 쓸 clip 수 (seed 로 고정 선택)")
    return ap


def read_split(path, stems, kind):
    """→ (pos stems, neg stems) — manifest 순서. split 의 stem 이 manifest 와 정확히 같고 점수 종류 (score_kind) 가 kind 여야 함."""
    lab, kinds = {}, set()
    for r in csv.DictReader(open(path)):
        if r["label"] not in ("pos", "neg"):
            raise SystemExit(f"[b18_train] {path}: {r['stem']} 의 label {r['label']!r} (pos|neg)")
        if r["stem"] in lab:
            raise SystemExit(f"[b18_train] {path}: stem {r['stem']} 이 두 번")
        lab[r["stem"]] = r["label"]; kinds.add(r.get("score_kind"))
    if kinds != {kind}:
        raise SystemExit(f"[b18_train] {path}: split 점수 종류 {sorted(map(str, kinds))} ≠ --split_score {kind}")
    if set(lab) != set(stems):
        raise SystemExit(f"[b18_train] split 의 clip {sorted(set(lab) ^ set(stems))[:5]} 이 학습 latent manifest 와 다름")
    pos, neg = [s for s in stems if lab[s] == "pos"], [s for s in stems if lab[s] == "neg"]
    if not pos or not neg:
        raise SystemExit(f"[b18_train] positive {len(pos)} · negative {len(neg)} — 둘 다 1 개 이상")
    return pos, neg


def bank_ids(n_pos, bank_clips, seed):
    """--lazy_data 1 의 positive bank: seed 로 고정한 positive 번호 집합 (bank_clips ≥ positive 수 면 전부)."""
    return set(torch.randperm(n_pos, generator=torch.Generator().manual_seed(seed * 15485863 + 11))[:bank_clips].tolist())


def make_batch(pos, n_negs, step, B, n_neg, seed, shift, bk=None, bank_set=None, epochs=0):
    """(seed, step) → pos_ids (anchor), neg_ids, bank, x0 (anchor), ε, σ (CPU). bank_set·epochs 는 --lazy_data 1 만 (없으면 옛 동작 그대로)."""
    gs = torch.Generator().manual_seed(seed * 999983 + step)
    neg_ids = torch.randperm(n_negs, generator=gs)[:min(n_neg, n_negs)].tolist()
    pos_ids = torch.randperm(len(pos), generator=gs)[:B - n_neg].tolist()
    bank = torch.randperm(len(pos), generator=gs).tolist()
    if epochs:
        pos_ids = LD.epoch_batch(len(pos), step, B - n_neg, seed)
    if bank_set is not None:
        bank = [p for p in bank if p in bank_set]
    g = torch.Generator().manual_seed(seed * 1000003 + step)
    x0 = torch.stack([pos[i] for i in pos_ids]).float()
    if bk is not None and bk.name == "cogvideox":
        return {"pos_ids": pos_ids, "neg_ids": neg_ids, "bank": bank, **bk.sample_noise(x0, g)}
    eps = torch.randn(x0.shape, generator=g)
    sig = wan.flow_sigma(torch.rand(len(pos_ids), generator=g), shift)
    return {"pos_ids": pos_ids, "neg_ids": neg_ids, "bank": bank, "x0": x0, "eps": eps, "sig": sig}


def make_conf(a, loss, man, stems, pos, neg, shift, ckpt_id):
    if a.lazy_data:
        lat = LD.quick_ids(a.data, stems)
    else:
        lat = [[s, file_sha(os.path.join(a.data, s + ".pt"))] for s in stems]
        for x in lat:
            x[1].pop("path", None)
    c = {"loss": loss.name, "split_score": a.split_score, "steps": a.steps, "lr": a.lr, "rank": a.rank, "seed": a.seed, "shift": shift,
         "ckpt": os.path.basename(os.path.normpath(a.ckpt)), "data": f"{os.path.basename(os.path.normpath(a.data))}:{','.join(stems)}",
         "pos": pos, "neg": neg, "sampler": "b18 stratified v1", **loss.conf(),
         "ident": {"ckpt": ckpt_id, "data": {"path": os.path.abspath(a.data), "hash": _h([lat, man.get("src") or {}, man.get("model_id"), man.get("prep")])},
                   "split": {"sha256": hashlib.sha256(open(a.split, "rb").read()).hexdigest()[:16]},   # 내용만 (경로는 기록 밖; Codex r2)
                   "vjepa": path_id(a.vjepa)}}
    if a.lazy_data:                                            # conf 는 step 마다 resume.pt 에 저장 → 목록 대신 hash
        c.update(data=f"{os.path.basename(os.path.normpath(a.data))}:{json.dumps(LD.stems_key(stems), sort_keys=True)}", pos=LD.stems_key(pos), neg=LD.stems_key(neg),
                 lazy_data=1, epochs=a.epochs, bank_clips=a.bank_clips, sampler="b18 stratified lazy v1")
        c["ident"]["data"]["fp"] = LD.FP_KIND
    return json.loads(json.dumps(c))


def gnorm(gs):
    return float(torch.sqrt(sum((g.float() ** 2).sum() for g in gs)))


def main(argv=None):
    a = parser().parse_args(argv)
    a.split_score = a.split_score or SPLIT_OF[a.loss]
    LD.check_args(a, "b18_train")
    if a.bank_clips < 1:
        raise SystemExit(f"[b18_train] --bank_clips ≥ 1: {a.bank_clips}")
    if a.batch_clips - a.n_neg_batch < 1 or a.n_neg_batch < 0:
        raise SystemExit(f"[b18_train] --batch_clips {a.batch_clips} − --n_neg_batch {a.n_neg_batch} ≥ 1 이어야 함 (positive anchor)")
    loss = LOSSES[a.loss](a)
    man = json.load(open(os.path.join(a.data, "manifest.json")))
    stems = man["stems"]
    if not stems:
        raise SystemExit(f"[b18_train] {a.data} 에 clip 이 없음")
    if a.epochs:                                               # bk 를 만들기 전에: CogVideoX lr schedule 의 총 step 도 이 값
        a.steps = a.epochs * LD.steps_per_epoch(len(read_split(a.split, stems, a.split_score)[0]), a.batch_clips - a.n_neg_batch)
    bk = BB.get(a.backbone)(SimpleNamespace(ckpt=a.ckpt, shift=a.shift, lora_alpha=a.lora_alpha, lr=a.lr, rank=a.rank, steps=a.steps, grad_ckpt=1, cog_optim="videorepa",
                                            cog_beta2=a.cog_beta2, warmup_steps=a.warmup_steps, vae_grad_ckpt=1))
    bk.check(loss.name, man)                                   # 다른 바탕 모델의 latent 로 학습하지 않게
    if a.expect_clips:
        rows = list(csv.DictReader(open(a.expect_clips)))
        want = [os.path.splitext(os.path.basename(r["path"]))[0] for r in (rows[:a.expect_n] if a.expect_n else rows)]
        if stems != want:
            raise SystemExit(f"[b18_train] {a.data}/manifest.json 의 stem {len(stems)} 개가 clip csv 앞 {len(want)} 과 다름 (공용 manifest 가 바뀜?) — 멈춤")
    pos_s, neg_s = read_split(a.split, stems, a.split_score)
    if a.batch_clips - a.n_neg_batch > len(pos_s):
        raise SystemExit(f"[b18_train] batch positive {a.batch_clips - a.n_neg_batch} > positive clip {len(pos_s)}")
    os.makedirs(a.out, exist_ok=True)
    shift = bk.shift()
    conf = make_conf(a, loss, man, stems, pos_s, neg_s, shift, {"fp": wan.ckpt_fp(a.ckpt, ["transformer", "vae", "scheduler"]), "path": os.path.abspath(a.ckpt)})
    conf.update(bk.conf())                                     # Wan2.2 = {} (옛 conf 그대로)
    lora_path, rpath = os.path.join(a.out, bk.lora_name), os.path.join(a.out, "resume.pt")
    if os.path.exists(lora_path + ".json"):
        old = json.load(open(lora_path + ".json")).get("conf") or {}
        if old != conf:
            raise SystemExit(f"[b18_train] {a.out} 에 다른 설정의 LoRA 가 있음: {conf_diff(old, conf)}")
        if os.path.exists(lora_path):
            print(f"[b18_train] 이미 끝남: {lora_path}"); return 0
    st0 = None
    if os.path.exists(rpath):                                  # 무거운 load 전에 설정부터 확인
        st0 = torch.load(rpath, map_location="cpu", weights_only=False)
        if st0["conf"] != conf:
            raise SystemExit(f"[b18_train] resume.pt 설정이 다름: {conf_diff(st0['conf'], conf)}")
    dev = torch.device(a.device)
    bank_set = None
    if a.lazy_data:
        clips = LD.LazyClips(a.data, stems, a.lazy_cache)
        num = {s: i for i, s in enumerate(stems)}
        pos = LD.ClipView(clips, [num[s] for s in pos_s], "latents", lambda x: x.float()); neg = LD.ClipView(clips, [num[s] for s in neg_s], "latents", lambda x: x.float())
        cpos = LD.ClipView(clips, [num[s] for s in pos_s], "prompt_embeds")
        bank_set = bank_ids(len(pos_s), a.bank_clips, a.seed)
        clean_fp = _h([conf["ident"]["data"]["hash"], conf["ident"]["ckpt"]["fp"], conf["ident"]["vjepa"], a.jepa_T, a.jepa_stride])
        loss.setup({"dev": dev, "pos_lat": pos, "neg_lat": neg, "bk": bk, "pos_stems": pos_s, "neg_stems": neg_s,
                    "clean_dir": os.path.join(a.out, "clean_feats"), "clean_fp": clean_fp})   # VAE·V-JEPA load 만 (clean feature 는 쓰는 순간)
    else:
        data = {s: torch.load(os.path.join(a.data, s + ".pt"), map_location="cpu", weights_only=False) for s in stems}
        pos = [data[s]["latents"].float() for s in pos_s]; neg = [data[s]["latents"].float() for s in neg_s]
        cpos = [data[s]["prompt_embeds"] for s in pos_s]
        loss.setup({"dev": dev, "pos_lat": pos, "neg_lat": neg, "bk": bk})   # VAE·V-JEPA load + clean feature (transformer 를 올리기 전)
        fp = os.path.join(a.out, "clean_feats.pt")
        torch.save({"pos": pos_s, "neg": neg_s, "zpos": loss.zpos.cpu(), "zneg": loss.zneg.cpu()}, fp + ".tmp"); os.replace(fp + ".tmp", fp)
    tr = bk.load_transformer(a.ckpt, dev)
    for prm in tr.parameters():
        prm.requires_grad_(False)
    torch.manual_seed(a.seed)                                  # LoRA 초기값: train.py 의 arm 과 같음
    names = bk.inject(tr, a.rank)
    tr.enable_gradient_checkpointing()
    params = [prm for prm in tr.parameters() if prm.requires_grad]
    opt = bk.make_optimizer(params)                            # Wan: AdamW(lr, wd 0); CogVideoX: 공식 VideoREPA
    step0, last_row = 0, None
    if st0 is not None:
        bk.load_lora_state(tr, st0["lora"]); opt.load_state_dict(st0["opt"]); step0 = st0["step"]
        last_row = st0.get("row")
        print(f"[b18_train] resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    with open(os.path.join(a.out, "conf.json.tmp"), "w") as f:
        json.dump(conf, f, indent=1)
    os.replace(os.path.join(a.out, "conf.json.tmp"), os.path.join(a.out, "conf.json"))
    clean_msg = ("| clean feature 는 쓰는 순간 계산" if a.lazy_data else
                 f"({','.join(neg_s)}) | clean cos(P,N) 평균 {float((loss.zpos @ loss.zneg.T).mean()):.4f} cos(P,P) 평균 {float((loss.zpos @ loss.zpos.T).mean()):.4f}")
    print(f"[b18_train] {loss.name} (split {a.split_score}) τ {loss.tau} K {loss.K} B {a.batch_clips} n_neg {a.n_neg_batch} λ {loss.lambda_mode} {loss.lambda0} "
          f"| LoRA {len(names)} layer | pos {len(pos_s)} neg {len(neg_s)} {clean_msg} | steps {a.steps} seed {a.seed} shift {shift}", flush=True)
    os.makedirs(a.log_dir or a.out, exist_ok=True)
    log = os.path.join(a.log_dir or a.out, "train_log.csv")
    if step0 == 0 and os.path.exists(log):
        os.replace(log, log + ".stale")
    if os.path.exists(log):                                    # 반쯤 쓴 마지막 줄 자르기 + resume step 보다 뒤 줄 지우기
        with open(log, newline="") as f:
            raw = f.read()
        if raw and not raw.endswith("\n"):
            raw = raw[:raw.rfind("\n") + 1]
        rows_ = list(csv.reader(raw.splitlines()))
        keep = rows_[:1] + [r for r in rows_[1:] if r and r[0].isdigit() and int(r[0]) <= step0 and len(r) == len(LOG_COLS)]
        with open(log + ".tmp", "w", newline="") as f:
            csv.writer(f).writerows(keep)
        os.replace(log + ".tmp", log)
    new = not os.path.exists(log) or os.path.getsize(log) == 0
    fl = open(log, "a", newline=""); lw = csv.writer(fl)
    if new:
        lw.writerow(LOG_COLS); fl.flush()
    if last_row is not None:                                   # resume.pt 저장 뒤 log 기록 전에 끊긴 step 행을 되살림
        logged = {r[0] for r in csv.reader(open(log, newline="")) if r}
        if str(last_row[0]) not in logged:
            lw.writerow(last_row); fl.flush()
    ctx = {"bk": bk, "tr": tr, "dev": dev}
    tr.train()
    for step in range(step0, a.steps):
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        b = make_batch(pos, len(neg), step, a.batch_clips, a.n_neg_batch, a.seed, shift, bk, bank_set=bank_set, epochs=a.epochs)
        bk.prepare(b, dev)
        c = torch.stack([cpos[i] for i in b["pos_ids"]]).to(dev, torch.bfloat16)
        g_fm, g_con, fv, cv, st = loss.step(ctx, b, c, params)
        nb, na = gnorm(g_fm), gnorm(g_con)
        if not all(x == x and abs(x) != float("inf") for x in (fv, cv, nb, na)):
            raise SystemExit(f"[b18_train] step {step + 1}: loss·gradient 가 유한하지 않음 (L_FM {fv}, con {cv}, |g| {nb} {na}) → resume.pt 를 건드리지 않고 멈춤")
        lam = loss.lam(nb, na)
        opt.zero_grad(set_to_none=True)
        for i, p in enumerate(params):
            p.grad = g_fm[i] + lam * g_con[i]
        try:
            gt = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        except RuntimeError as e:
            raise SystemExit(f"[b18_train] step {step + 1}: gradient 가 유한하지 않음 ({e}) → resume.pt 를 건드리지 않고 멈춤")
        bk.set_lr(opt, step)                                   # CogVideoX: 공식 WarmupDecayLR (Wan 은 상수)
        opt.step()
        peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0
        st["gnorm_total"] = gt
        clips = " ".join(pos_s[i] for i in b["pos_ids"]) + " | " + " ".join(neg_s[i] for i in b["neg_ids"])
        row = [step + 1, clips, " ".join(f"{x:.3f}" for x in b["sig"].tolist()), f"base {loss.aux_name}",
               f"{fv + lam * cv:.6f}", f"{fv:.6f}", f"{cv:.9g}", f"{lam:.4g}", f"{nb:.4g}", f"{na:.4g}",
               ";".join(f"{k}={v:.4g}" for k, v in st.items()), f"{time.time() - t0:.1f}", f"{peak:.0f}"]
        torch.save({"conf": conf, "step": step + 1, "lora": bk.lora_state(tr), "opt": opt.state_dict(), "row": row}, rpath + ".tmp")
        os.replace(rpath + ".tmp", rpath)
        lw.writerow(row); fl.flush()
        try:
            if not a.lazy_data or (step + 1) % LD.PLOT_EVERY == 0 or step + 1 == a.steps:   # lazy: step 이 수만 개 → log 전체를 매 step 다시 읽지 않음
                from utils_local.jepa_reward.plot_loss import plot as _plot_loss
                _plot_loss(log)
        except Exception as _e:
            print(f"[plot_loss] 건너뜀: {_e}", flush=True)
        print(f"[b18_train] step {step + 1}/{a.steps}  L_FM {fv:.4f}  L_con {cv:.4f}  cos self {st['cos_self']:.4f} pos {st['cos_pos']:.4f} neg {st['cos_neg']:.4f}  "
              f"λ {lam:.3g}  |g_fm| {nb:.3g} |g_con| {na:.3g}  anchor {st['n_anchor']} bank {st['n_from_bank']}  {time.time() - t0:.1f} s  peak {peak:.0f} MiB",
              flush=True)
        del g_fm, g_con
        if a.stop_after and step + 1 == a.stop_after and step + 1 < a.steps:
            print(f"[b18_train] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True); return 0
    bk.save_lora(tr, lora_path, conf=conf, layers=len(names), rank=a.rank, method=f"b18_train:{loss.name}")
    print(f"[Done] b18_train {loss.name} -> {lora_path}", flush=True)
    return 0


def _cli():
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return main()
    except KeyboardInterrupt:
        print("[b18_train] 중단 (신호; 같은 명령으로 resume.pt 에서 이어서)", flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(_cli())
