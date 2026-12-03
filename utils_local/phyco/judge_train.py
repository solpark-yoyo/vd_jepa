"""[phyco] S0: Qwen2.5-VL-3B 물리 judge LoRA 학습. PhyCo Eq. 1: L = −log σ(ζ_correct − ζ_wrong) (correct = label 1 이면 Yes).

  python -m utils_local.phyco.judge_train --ckpt ckpt/original_ckpt/ours/Qwen2.5-VL-3B-Instruct --items <items.jsonl> \
      --out <lora 폴더> --record <record/train 폴더> --cache <frame cache> --steps 1000 --batch_size 8 --micro_bs 2 [--num_gpus N]
data: items.jsonl (judge_data) 의 split=train, --sources·--kinds 로 고름. video → frame --n_frames 장 (처음·끝 포함 고르게) → resize
  (qwen_judge.resize01, judge 해상도 --rh×--rw) → uint8 cache (--cache, 한 번 만들면 읽기만) → aug (reverse·shuffle·freeze; frame 순서만).
batch: step s 의 global batch = batch_of_v2(len, s, batch_size, seed) (permutation 을 이어 씀 → (seed, step) 로만 정해짐).
  --class_balance 1: label 0/1 을 따로 permutation 해 batch 의 절반씩 (홀수면 1 쪽 하나 더).
--num_gpus N: torchrun 으로 N process, global batch 의 자리 j 를 rank j % N 이 맡음, loss = Σ/batch_size, gradient 는 all_reduce 합
  → N 과 무관하게 같은 update (float 합 순서 차이만). micro_bs = rank 당 한 번에 forward 하는 수 (메모리; 결과와 무관).
LoRA: peft, language model 의 q·k·v·o·gate·up·down (vision tower 고정), r = α = --rank (PhyCo 64). gradient checkpointing.
출력: <out>/adapter (peft save_pretrained; 끝났을 때만) + <out>/done.json (conf), <out>/resume.pt (--save_every 마다; LoRA·opt·step),
  <record>/train_log.csv (step, loss, acc, margin, lr, sec, peak_vram_mib), <record>/conf.json.
이어 하기: 같은 명령 → resume.pt 의 다음 step (conf 가 다르면 멈춤). done.json 이 같은 conf 면 아무것도 안 함. --stop_after n: 시험용.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

from utils_local.phyco import qwen_judge as QJ

KEYS = ("items_sha", "sources", "kinds", "steps", "batch_size", "lr", "warmup", "rank", "seed", "n_frames", "rh", "rw", "fps",
        "class_balance", "wd", "ckpt_name")
LORA_TARGET = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def perm_seq(n, start, count, seed, salt):
    """epoch 마다 randperm (seed·salt·epoch 로 정함) 을 이어 붙인 열의 [start, start+count)."""
    out = []
    for j in range(start, start + count):
        e, k = divmod(j, n)
        g = torch.Generator().manual_seed((seed * 100003 + salt * 7919 + e) % (2 ** 63))
        out.append(int(torch.randperm(n, generator=g)[k]))
    return out


def global_batch(items, step, bs, seed, balance):
    if not balance:
        return [items[i] for i in perm_seq(len(items), step * bs, bs, seed, 0)]
    pos = [x for x in items if x["label"] == 1]; neg = [x for x in items if x["label"] == 0]
    if not pos or not neg:
        raise SystemExit("[judge_train] class_balance: label 0 또는 1 항목이 없음")
    n1 = bs - bs // 2; n0 = bs // 2
    return [pos[i] for i in perm_seq(len(pos), step * n1, n1, seed, 1)] + [neg[i] for i in perm_seq(len(neg), step * n0, n0, seed, 2)]


def apply_aug(fr, aug, key):
    """fr [T, 3, H, W]; aug: none · reverse · shuffle (4 조각, id 로 정한 항등이 아닌 순열) · freeze (중간 frame 에서 멈춤)."""
    T = fr.shape[0]
    if aug == "none":
        return fr
    if aug == "reverse":
        return fr.flip(0)
    if aug == "freeze":
        m = T // 3
        return torch.cat([fr[:m + 1], fr[m:m + 1].expand(T - m - 1, *fr.shape[1:])], dim=0)
    if aug == "shuffle":
        k = 4
        bounds = [round(i * T / k) for i in range(k + 1)]
        chunks = [fr[bounds[i]:bounds[i + 1]] for i in range(k)]
        g = torch.Generator().manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
        while True:
            p = torch.randperm(k, generator=g).tolist()
            if p != list(range(k)):
                break
        return torch.cat([chunks[i] for i in p], dim=0)
    raise ValueError(f"aug {aug!r}")


def item_frames(x, a):
    """→ (frames [T, 3, rh, rw] (aug 적용), spg). aug 는 frame 순서만 바꿔 spg 는 그대로."""
    fr, spg = QJ.cache_frames(x["video"], a.n_frames, a.rh, a.rw, a.cache)
    return apply_aug(fr, x.get("aug", "none"), x["id"]), spg


def load_items(path, split, sources, kinds):
    src = set(sources.split(",")); kd = set(kinds.split(","))
    out = []
    with open(path) as f:
        for line in f:
            x = json.loads(line)
            if x["split"] == split and x["source"] in src and x["kind"] in kd and x["label"] in (0, 1):
                out.append(x)
    return out


def dist_env():
    ws = int(os.environ.get("WORLD_SIZE", "1")); rk = int(os.environ.get("RANK", "0"))
    return ws, rk


def relaunch_torchrun(argv, n):
    import subprocess
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis != "":
        devs = vis.split(",")
        if len(devs) < n:
            print(f"[judge_train] --num_gpus {n} > CUDA_VISIBLE_DEVICES {vis}", file=sys.stderr); return 2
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
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--master_port={port}", f"--nproc_per_node={n}",
           "-m", "utils_local.phyco.judge_train", *rest, "--num_gpus", "1", "--_ddp", "1"]
    return subprocess.call(cmd)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--record", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--sources", default="vp2,phyco,wisa"); ap.add_argument("--kinds", default="pc,rule,prop")
    ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--micro_bs", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50); ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--rank", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_frames", type=int, default=16); ap.add_argument("--rh", type=int, default=252); ap.add_argument("--rw", type=int, default=448)
    ap.add_argument("--fps", type=float, default=2.0); ap.add_argument("--class_balance", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=50); ap.add_argument("--stop_after", type=int, default=0)
    ap.add_argument("--num_gpus", type=int, default=int(os.environ.get("NUM_GPUS", "1")))
    ap.add_argument("--_ddp", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    from utils_local.phyco.qwen_judge import check_out
    check_out(a.out, "out")
    check_out(a.record, "record")
    check_out(a.cache, "cache")
    if a.num_gpus > 1 and not a._ddp:
        return relaunch_torchrun(argv, a.num_gpus)
    ws, rk = dist_env()
    if ws > 1:
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        dist.init_process_group("nccl")
    main0 = rk == 0
    conf = {k: getattr(a, k) for k in KEYS if hasattr(a, k)}
    from utils_local.jepa_reward.wan import ckpt_fp
    conf.update(items_sha=sha_file(a.items), ckpt_name=os.path.basename(os.path.normpath(a.ckpt)), ckpt_fp=ckpt_fp(a.ckpt),
                spg="real")                                  # spg: 실제 frame 간격 (2026-11-29 Codex r1)
    for d in (a.out, a.record, a.cache):
        os.makedirs(d, exist_ok=True)
    items = load_items(a.items, "train", a.sources, a.kinds)
    if not items:
        raise SystemExit("[judge_train] 학습 항목이 없음")
    vids = sorted({x["video"] for x in items})            # 학습 영상 지문 (크기·mtime) → 끊긴 뒤 영상이 바뀌면 이어 하지 않음
    conf["videos_fp"] = hashlib.sha256("\n".join(f"{v}|{os.stat(v).st_size}|{os.stat(v).st_mtime_ns}" for v in vids).encode()).hexdigest()[:16]
    done_p, rpath = os.path.join(a.out, "done.json"), os.path.join(a.out, "resume.pt")
    if os.path.isfile(done_p) and os.path.isdir(os.path.join(a.out, "adapter")):
        old = json.load(open(done_p)).get("conf")
        if old == conf:
            if main0:
                print(f"[judge_train] 이미 끝남: {a.out}")
            return 0
        raise SystemExit(f"[judge_train] {a.out} 에 다른 설정의 judge 가 있음: { {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} }")
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    from peft import LoraConfig, get_peft_model
    jd = QJ.Judge(a.ckpt, device=str(dev), rh=a.rh, rw=a.rw, fps=a.fps)
    for p in jd.model.parameters():
        p.requires_grad_(False)
    model = get_peft_model(jd.model, LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, target_modules=LORA_TARGET, bias="none"))
    for n_, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()                      # LoRA 가중치는 fp32 (계산은 autocast bf16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = lambda s: min(1.0, (s + 1) / max(1, a.warmup))
    step0 = 0
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu", weights_only=False)
        if st["conf"] != conf:
            raise SystemExit(f"[judge_train] resume.pt 설정이 다름: { {k: (st['conf'].get(k), v) for k, v in conf.items() if st['conf'].get(k) != v} }")
        res = model.load_state_dict(st["lora"], strict=False)
        lk = [k for k in model.state_dict() if "lora_" in k]
        if res.unexpected_keys or any(k in res.missing_keys for k in lk):
            raise SystemExit(f"[judge_train] resume.pt LoRA key 가 맞지 않음 (unexpected {res.unexpected_keys[:3]})")
        opt.load_state_dict(st["opt"]); step0 = st["step"]
        if main0:
            print(f"[judge_train] resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    if main0:
        with open(os.path.join(a.record, "conf.json"), "w") as f:
            json.dump({"conf": conf, "n_train_items": len(items), "num_gpus": ws, "micro_bs": a.micro_bs}, f, indent=1)
    log = os.path.join(a.record, "train_log.csv")
    if main0:
        new = not os.path.exists(log)
        if not new:                                       # resume: step0 뒤의 줄 (끊긴 run 이 남긴 것) 은 버림
            rows = list(csv.reader(open(log)))
            keep = [rows[0]] + [r for r in rows[1:] if r and r[0].isdigit() and int(r[0]) <= step0]
            with open(log + ".tmp", "w", newline="") as f:
                csv.writer(f).writerows(keep)
            os.replace(log + ".tmp", log)
        fl = open(log, "a", newline=""); lw = csv.writer(fl)
        if new:
            lw.writerow(["step", "loss", "acc", "margin", "lr", "sec", "peak_vram_mib"]); fl.flush()
    from utils_local.common.progress import pbar
    bar = pbar(total=a.steps, desc="[judge_train]", unit="step") if main0 else None
    if bar is not None:
        bar.update(step0)
    model.train()
    if a.stop_after and step0 >= a.stop_after and step0 < a.steps:
        if main0:
            print(f"[judge_train] 이미 --stop_after {a.stop_after} 까지 함 (step {step0}): 그대로 멈춤", flush=True)
        if ws > 1:
            import torch.distributed as dist
            dist.barrier(); dist.destroy_process_group()
        return 0
    for step in range(step0, a.steps):
        t0 = time.time(); torch.cuda.reset_peak_memory_stats(dev)
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        gb = global_batch(items, step, a.batch_size, a.seed, a.class_balance)
        mine = [x for j, x in enumerate(gb) if j % ws == rk]
        opt.zero_grad(set_to_none=True)
        stats = torch.zeros(3, device=dev)               # loss 합, 맞은 수, margin 합
        for m0 in range(0, len(mine), a.micro_bs):
            mb = mine[m0:m0 + a.micro_bs]
            got = [item_frames(x, a) for x in mb]
            fr = torch.stack([g[0] for g in got]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zy, zn = jd.logits_pair(model, fr, [[x["question"]] for x in mb], spg=[g[1] for g in got])
            lab = torch.tensor([x["label"] for x in mb], device=dev, dtype=torch.float32)
            marg = (zy - zn)[:, 0] * (2 * lab - 1)           # ζ_correct − ζ_wrong
            loss = F.softplus(-marg).sum() / a.batch_size
            loss.backward()
            stats += torch.stack([F.softplus(-marg).sum().detach(), (marg > 0).float().sum().detach(), marg.sum().detach()])
        if ws > 1:
            import torch.distributed as dist
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
            dist.all_reduce(stats)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        lv = float(stats[0]) / a.batch_size
        if not (math.isfinite(lv) and math.isfinite(gn)):
            raise SystemExit(f"[judge_train] step {step + 1}: 유한하지 않은 loss {lv} / grad {gn} → 멈춤")
        opt.step()
        if main0:
            peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20
            lw.writerow([step + 1, f"{lv:.5f}", f"{float(stats[1]) / a.batch_size:.4f}", f"{float(stats[2]) / a.batch_size:.4f}",
                         f"{a.lr * sched(step):.3g}", f"{time.time() - t0:.1f}", f"{peak:.0f}"]); fl.flush()
            bar.update(1); bar.set_postfix(loss=f"{lv:.3f}", acc=f"{float(stats[1]) / a.batch_size:.2f}")
            last = step + 1 == a.steps
            if (step + 1) % a.save_every == 0 or last or (a.stop_after and step + 1 >= a.stop_after):
                lora = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
                torch.save({"conf": conf, "step": step + 1, "lora": lora, "opt": opt.state_dict()}, rpath + ".tmp")
                os.replace(rpath + ".tmp", rpath)
        if a.stop_after and step + 1 >= a.stop_after and step + 1 < a.steps:
            if main0:
                print(f"[judge_train] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True)
            if ws > 1:
                import torch.distributed as dist
                dist.barrier(); dist.destroy_process_group()
            return 0
    if main0:
        bar.close()
        tmpd = os.path.join(a.out, "adapter.tmp")
        model.save_pretrained(tmpd)
        if os.path.isdir(os.path.join(a.out, "adapter")):
            import shutil
            shutil.rmtree(os.path.join(a.out, "adapter"))
        os.replace(tmpd, os.path.join(a.out, "adapter"))
        with open(done_p + ".tmp", "w") as f:
            json.dump({"conf": conf, "steps": a.steps}, f, indent=1)
        os.replace(done_p + ".tmp", done_p)
        print(f"[Done] judge_train -> {a.out}/adapter", flush=True)
    if ws > 1:
        import torch.distributed as dist
        dist.barrier(); dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
