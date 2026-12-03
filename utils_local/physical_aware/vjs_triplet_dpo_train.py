"""VJS triplet Flow-DPO 학습기 (2026-11-27): b12_train 과 같은 식·같은 conf (resume.pt·lora.safetensors 지문이 같아 서로 이어 씀) 에
tqdm 진행 막대·ETA·--save_every 만 더한 판. b12_train (B12 와 공유) 은 고치지 않음.

  python -m utils_local.physical_aware.vjs_triplet_dpo_train --ckpt <Wan> --data <짝 cache> --out <LoRA 폴더> --steps 200 --batch_size 2 \
      --lr 5e-5 --rank 16 --seed 0 --dpo_beta 5000 [--save_every 1] [--stop_after n]

같은 것 (b12_train 에서 그대로 가져옴): parser 인자·make_conf (conf 지문)·make_pair_batch (짝 순서 batch_of_v2(seed, step), ε·σ = Generator(seed·1000003 + step))
  · LoRA 주입·초기값 torch.manual_seed(seed) · AdamW wd 0 · clip 1.0 · Flow-DPO loss (losses/vjs_dpo.py pair_step) · train_log.csv 열 (LOG_COLS).
batch: --batch_size = step 당 짝 수 (w·l 을 한 번에 [2B] 로 forward).
resume: --save_every N step 마다 resume.pt (LoRA·optimizer·step·마지막 log 행; RNG 는 (seed, step) 로 정해져 따로 저장하지 않음), 마지막 step 은 항상.
  다시 돌리면 resume.pt 의 step 다음부터, train_log.csv 는 그 step 까지로 정리 (vjs_triplet_progress.trim_log). 끝난 LoRA (같은 conf) 가 있으면 건너뜀.
  b12_train ↔ 이 학습기 섞어 이어 하기: resume.pt·LoRA 는 호환되나 b12_train 은 log 를 정리하지 않으므로 --save_every > 1 로 끊긴 폴더를 b12_train 으로
  이어 하는 것은 지원하지 않음 (triplet pipeline 은 이 학습기만 씀).
multi-GPU (2026-11-27): --num_gpus N (기본 env NUM_GPUS 또는 1) > 1 이면 torchrun N process (vjs_triplet_ddp). step 의 짝 목록·ε·σ 는 N = 1 과 똑같이
  모든 rank 에서 만들고 rank r 이 짝 [r::N] 을 맡음; loss 는 (자기 짝 수 / 전체 짝 수) 로 가중 → LoRA gradient SUM all-reduce = N = 1 gradient.
  rank 0 만 resume.pt·log·LoRA 를 씀, num_gpus 는 conf 밖 (다른 N 으로 이어 하기)."""
import csv
import json
import os
import sys
import time

import torch

from utils_local.jepa_reward import wan
from utils_local.lora_train import losses as L
from utils_local.lora_train.train import LOG_COLS, conf_diff
from utils_local.physical_aware.b12_train import make_conf, make_pair_batch, parser as b12_parser
from utils_local.common import multi_gpu as MG
from utils_local.physical_aware import vjs_triplet_ddp as DDP
from utils_local.physical_aware.vjs_triplet_progress import bar, eta, trim_log


def parser():
    ap = b12_parser()
    ap.add_argument("--save_every", type=int, default=1, help="N step 마다 resume.pt (마지막 step 은 항상); 결과·conf 와 무관")
    MG.add_args(ap)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    if a.save_every < 1 or a.batch_size < 1:
        raise SystemExit("[dpo] --save_every·--batch_size 는 1 이상")
    if a.num_gpus > 1 and not DDP.under_torchrun():
        return DDP.launch("utils_local.physical_aware.vjs_triplet_dpo_train", argv, a.num_gpus)
    rank, world, lrank = DDP.init(a.num_gpus)
    main0 = rank == 0
    loss = L.get("vjs_dpo")(a)
    man = json.load(open(os.path.join(a.data, "manifest.json")))
    if not man.get("pairs"):
        raise SystemExit(f"[dpo] {a.data} 에 짝이 없음")
    if main0:
        os.makedirs(a.out, exist_ok=True)
    DDP.barrier(world)
    shift = a.shift or wan.flow_shift(a.ckpt)
    conf = make_conf(a, loss, man, shift, {"fp": wan.ckpt_fp(a.ckpt, ["transformer", "scheduler"]), "path": os.path.abspath(a.ckpt)})
    lora_path, rpath = os.path.join(a.out, "lora.safetensors"), os.path.join(a.out, "resume.pt")
    if os.path.exists(lora_path + ".json"):
        old = json.load(open(lora_path + ".json")).get("conf") or {}
        if old != conf:
            raise SystemExit(f"[dpo] {a.out} 에 다른 설정의 LoRA 가 있음: {conf_diff(old, conf)}")
        if os.path.exists(lora_path):
            print(f"[dpo] 이미 끝남: {lora_path}"); DDP.finish(world); return 0
    data = [torch.load(os.path.join(a.data, p + ".pt"), map_location="cpu", weights_only=False) for p in man["pairs"]]
    dev = DDP.device(lrank, a.device) if world > 1 else torch.device(a.device)
    tr = wan.load_transformer(a.ckpt, dev)
    for prm in tr.parameters():
        prm.requires_grad_(False)
    torch.manual_seed(a.seed)
    names = wan.inject(tr, a.rank)
    tr.enable_gradient_checkpointing()
    loss.setup({"pairs": data, "tr": tr})
    params = [prm for prm in tr.parameters() if prm.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    step0, last_row = 0, None
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu", weights_only=False)
        if st["conf"] != conf:
            raise SystemExit(f"[dpo] resume.pt 설정이 다름: {conf_diff(st['conf'], conf)}")
        tr.load_state_dict(st["lora"], strict=False); opt.load_state_dict(st["opt"]); step0 = st["step"]; last_row = st.get("row")
        print(f"[dpo] rank {rank}: resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    DDP.barrier(world)                                          # 모든 rank 가 resume.pt 를 읽은 뒤에 rank 0 이 log 를 정리
    log = os.path.join(a.out, "train_log.csv")
    fl = lw = None
    if main0:
        with open(os.path.join(a.out, "conf.json.tmp"), "w") as f:
            json.dump(conf, f, indent=1)
        os.replace(os.path.join(a.out, "conf.json.tmp"), os.path.join(a.out, "conf.json"))
        if step0 == 0 and os.path.exists(log):
            os.replace(log, log + ".stale")
        trim_log(log, LOG_COLS, step0, last_row)
        fl = open(log, "a", newline=""); lw = csv.writer(fl)
    if main0:
        print(f"[dpo] vjs_dpo β {loss.beta} | LoRA {len(names)} layer | 짝 {len(data)} steps {a.steps} batch {a.batch_size} (전체; GPU {world} 장에 나눔) "
              f"seed {a.seed} shift {shift}", flush=True)

    def fwd(xt, s, c, grad):
        ts = wan.expand_timestep((s * 1000).to(dev), xt)
        with torch.set_grad_enabled(grad), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            return tr(hidden_states=xt.to(torch.bfloat16), timestep=ts, encoder_hidden_states=c, return_dict=False)[0].float()

    tr.train()
    pb, t_run = (bar(a.steps, step0, "dpo train", "step") if main0 else None), time.time()
    for step in range(step0, a.steps):
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        b = make_pair_batch(data, step, a.batch_size, a.seed, shift)       # N = 1 과 같은 전체 batch (모든 rank 똑같이)
        mine = DDP.shard(list(range(len(b["idx"]))), rank, world)
        opt.zero_grad(set_to_none=True)
        if mine:
            sel = torch.as_tensor(mine)
            c = torch.stack([data[b["idx"][j]]["prompt_embeds"] for j in mine]).to(dev, torch.bfloat16)
            lo_l, raw_l, st_l = loss.pair_step(fwd, tr, b["xw"][sel].to(dev), b["xl"][sel].to(dev), b["eps"][sel].to(dev), b["sig"][sel].to(dev), c)
            w = len(mine) / len(b["idx"])                         # 자기 짝 평균 × 비율 → rank SUM = 전체 평균
            if not torch.isfinite(lo_l):
                raise SystemExit(f"[dpo] step {step + 1}: DPO loss 가 유한하지 않음 ({float(lo_l)}) → resume.pt 를 건드리지 않고 멈춤")
            (lo_l * w).backward()
            vals = [float(lo_l) * w, raw_l * w] + [v * w for v in st_l.values()]
            keys = list(st_l.keys())
        else:
            keys = ["implicit_acc", "inside", "model_diff", "ref_diff", "ref_err"]; vals = [0.0] * (2 + len(keys))
        DDP.allreduce_grads(params, world)
        vals = DDP.allreduce_sum(vals, world, dev)
        lo = torch.tensor(vals[0]); raw = vals[1]; st = dict(zip(keys, vals[2:]))
        try:
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        except RuntimeError as e:
            raise SystemExit(f"[dpo] step {step + 1}: gradient 가 유한하지 않음 ({e}) → resume.pt 를 건드리지 않고 멈춤")
        opt.step()
        peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0
        lv = float(lo)
        row = [step + 1, " ".join(man["pairs"][i] for i in b["idx"]), " ".join(f"{x:.3f}" for x in b["sig"].tolist()), "base dpo", f"{lv:.6f}",
               f"{raw:.6f}", f"{lv:.6f}", "1", "0", f"{gn:.4g}", ";".join(f"{k}={v:.4g}" for k, v in st.items()),
               f"{time.time() - t0:.1f}", f"{peak:.0f}"]
        last = step + 1 == a.steps or (a.stop_after and step + 1 == a.stop_after)
        if not main0:
            if a.stop_after and step + 1 == a.stop_after and step + 1 < a.steps:
                DDP.finish(world); return 0
            continue
        if (step + 1) % a.save_every == 0 or last:
            torch.save({"conf": conf, "step": step + 1, "lora": wan.lora_state(tr), "opt": opt.state_dict(), "row": row}, rpath + ".tmp")
            os.replace(rpath + ".tmp", rpath)
        lw.writerow(row); fl.flush()
        pb.update(1)
        try:
            from utils_local.jepa_reward.plot_loss import plot as _plot_loss
            _plot_loss(log)
        except Exception as _e:
            print(f"[plot_loss] 건너뜀: {_e}", flush=True)
        print(f"[dpo] step {step + 1}/{a.steps}  dpo {lv:.4f}  acc {st['implicit_acc']:.2f}  θ err {raw:.4f}  ref err {st['ref_err']:.4f}  |g| {gn:.3g}  "
              f"{time.time() - t0:.1f} s  peak {peak:.0f} MiB  {eta(t_run, step + 1, step0, a.steps)}", flush=True)
        if a.stop_after and step + 1 == a.stop_after and step + 1 < a.steps:
            print(f"[dpo] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True); pb.close(); DDP.finish(world); return 0
    if not main0:
        DDP.finish(world); return 0
    pb.close()
    try:                                                     # 마지막 checkpoint 뒤 끊긴 경우에도 곡선을 끝 상태로 (Codex 261127 r2)
        from utils_local.jepa_reward.plot_loss import plot as _plot_loss
        _plot_loss(log)
    except Exception as _e:
        print(f"[plot_loss] 건너뜀: {_e}", flush=True)
    wan.save_lora(tr, lora_path, conf=conf, layers=len(names), rank=a.rank, method="b12_train:vjs_dpo")   # b12_train 과 같은 표시 (같은 LoRA)
    print(f"[Done] vjs_triplet_dpo_train -> {lora_path}", flush=True)
    DDP.finish(world)
    return 0


if __name__ == "__main__":
    sys.exit(main())
