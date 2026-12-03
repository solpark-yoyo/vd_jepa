"""VJS triplet 학습 (DPO·offline GRPO·online GRPO) 의 multi-GPU (2026-11-27): torchrun DDP, LoRA parameter 만 gradient all-reduce.

설계 (N = --num_gpus; 1 이면 지금 code path 그대로, 이 모듈의 함수는 아무것도 하지 않음):
  launch(module, argv, n): 부모 process 가 torchrun (python -m torch.distributed.run --standalone --nproc_per_node n -m module …) 을 띄움.
      CUDA_VISIBLE_DEVICES = 보이는 GPU 의 앞 n 장 (utils_local/common/multi_gpu.check_num_gpus; 모자라면 exit 2). 부모가 TERM·INT 를 받으면
      torchrun process group 전부 TERM → 기다림 → 130.
  init(): torchrun 의 자식이면 process group (nccl; CPU 시험은 gloo) 을 열고 (rank, world, local_rank) 를 돌려줌. 아니면 (0, 1, 0).
  global batch = N = 1 과 같게: 한 step 의 일 단위 (DPO 짝 / 그룹 학습의 (그룹, 영상) / online GRPO 의 (단계, rollout)) 목록을 (seed, step) 으로
      모든 rank 가 똑같이 만든 뒤 rank r 이 units[r::N] 을 맡음 (N 이 단위 수보다 크면 남는 rank 는 0 gradient). ε·σ 도 N = 1 과 같은 순서로
      모든 rank 에서 만든 뒤 자기 몫만 씀.
  loss 의 분모는 N = 1 과 같은 전체 단위 수 → 각 rank 의 gradient 를 SUM all-reduce (allreduce_grads) 하면 N = 1 gradient 와 같음 (bf16 오차 안).
      그룹 손실 (listwise) 은 rank 마다 자기 영상의 오차만 grad 로, 다른 rank 의 오차는 all_gather 한 값 (상수) 으로 넣어 같은 손실을 계산 →
      ∂L/∂(자기 오차) 만 흘러 SUM 하면 전체 gradient (gather_fill).
  clip_grad_norm·AdamW step 은 all-reduce 뒤 모든 rank 가 똑같이 (LoRA parameter 가 rank 사이에서 같게 유지; DDP wrapper 는 쓰지 않음 —
      gradient checkpointing·LoRA scale 0 ref forward 와 섞이지 않게).
  resume.pt·train_log·LoRA 는 rank 0 만 씀 (conf 에 num_gpus 없음 → 어떤 N 으로도 이어 하기). 시작 때 모든 rank 가 같은 resume.pt 를 읽음.
"""
import os
import signal
import subprocess
import sys

import torch

from utils_local.common import multi_gpu as MG


def under_torchrun():
    return "LOCAL_RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1


def launch(module, argv, n):
    """부모: torchrun 으로 n process. → rc (0 / 실패 rc / 130)."""
    devs = MG.check_num_gpus(n)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devs), NUM_GPUS=str(n), OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"))
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(n), "-m", module] + MG.strip_args(list(argv)) + \
          ["--num_gpus", str(n)]
    print(f"[ddp] torchrun {n} process (gpu {','.join(devs)}): {module}", flush=True)
    pre = MG._preexec_for(os.getpid()) if hasattr(MG, "_preexec_for") else getattr(MG, "_preexec", None)   # 공용 multi_gpu 의 이름 (2026-11-27 바뀜)
    p = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, preexec_fn=pre)
    stop = {"sig": 0}

    def on_sig(signum, frame):
        stop["sig"] = signum
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    old = {s: signal.signal(s, on_sig) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        rc = p.wait()
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    if stop["sig"]:
        return 130
    return rc if rc >= 0 else 130


def init(num_gpus, backend=None):
    """→ (rank, world, local_rank). torchrun 밖이면 (0, 1, 0). world 가 --num_gpus 와 다르면 멈춤."""
    if not under_torchrun():
        return 0, 1, 0
    import torch.distributed as dist
    rank, world, lr = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    if world != num_gpus:
        raise SystemExit(f"[ddp] WORLD_SIZE {world} ≠ --num_gpus {num_gpus}")
    be = backend or os.environ.get("TP_DDP_BACKEND") or ("nccl" if torch.cuda.is_available() else "gloo")
    if be == "nccl":
        torch.cuda.set_device(lr)
    from datetime import timedelta                         # rank 0 의 VJS 측정 (online GRPO, 수 분) 동안 다른 rank 가 기다리므로 넉넉히 (Codex multigpu r2)
    dist.init_process_group(be, timeout=timedelta(hours=float(os.environ.get("TP_DDP_TIMEOUT_H", "6"))))
    return rank, world, lr


def device(local_rank, want="cuda"):
    """분산 실행: cuda 계열 (cuda·cuda:k) 은 항상 cuda:local_rank (모든 rank 가 같은 GPU 를 쓰지 않게; Codex multigpu r1)."""
    if str(want).startswith("cuda") and torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu" if str(want).startswith("cuda") else want)


def shard(units, rank, world):
    return units[rank::world]


def allreduce_grads(params, world):
    """LoRA parameter gradient 를 rank 사이 SUM (없는 grad 는 0 으로). world 1 이면 아무것도 안 함."""
    if world == 1:
        return
    import torch.distributed as dist
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    flat = torch.cat([p.grad.reshape(-1).float() for p in params])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    o = 0
    for p in params:
        n = p.numel(); p.grad.copy_(flat[o:o + n].view_as(p.grad).to(p.grad.dtype)); o += n


def allreduce_sum(x, world, dev):
    """float 또는 list[float] 를 rank 사이 SUM (통계·log 용)."""
    if world == 1:
        return x
    import torch.distributed as dist
    t = torch.tensor(x if isinstance(x, (list, tuple)) else [x], dtype=torch.float64, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    v = t.tolist()
    return v if isinstance(x, (list, tuple)) else v[0]


def gather_fill(local_vals, local_idx, total, world, dev):
    """rank 마다 자기 단위 (local_idx) 의 값 [len] (grad 있음) → 전체 [total]: 자기 자리는 grad 그대로, 남의 자리는 all_gather 값 (상수).
    world 1 이면 local_vals 그대로 (local_idx = 0..total−1 이어야)."""
    if world == 1:
        return local_vals
    import torch.distributed as dist
    buf = torch.zeros(total, dtype=torch.float32, device=dev)
    if len(local_idx):
        buf[torch.as_tensor(local_idx, device=dev)] = local_vals.detach().float()
    dist.all_reduce(buf, op=dist.ReduceOp.SUM)                 # 단위마다 한 rank 만 값을 가짐 → SUM = gather
    out = buf.clone()
    if len(local_idx):
        mask = torch.zeros(total, dtype=torch.bool, device=dev); mask[torch.as_tensor(local_idx, device=dev)] = True
        out = torch.where(mask, torch.zeros_like(out).index_put((torch.as_tensor(local_idx, device=dev),), local_vals.float()), out)
    return out


def barrier(world):
    if world > 1:
        import torch.distributed as dist
        dist.barrier()


def broadcast_obj(obj, world, src=0):
    if world == 1:
        return obj
    import torch.distributed as dist
    lst = [obj]
    dist.broadcast_object_list(lst, src=src)
    return lst[0]


def finish(world):
    if world > 1:
        import torch.distributed as dist
        dist.barrier(); dist.destroy_process_group()


def _selftest(argv=None):
    """launch 경로 자가 시험: python -m utils_local.physical_aware.vjs_triplet_ddp --num_gpus N (TP_DDP_BACKEND=gloo 면 CPU).
    부모 → torchrun N process → 각 rank 가 (rank+1) 을 SUM all-reduce → rank 0 이 합을 찍음."""
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(); MG.add_args(ap); a = ap.parse_args(argv)
    if a.num_gpus > 1 and not under_torchrun():
        return launch("utils_local.physical_aware.vjs_triplet_ddp", argv, a.num_gpus)
    rank, world, lr = init(a.num_gpus)
    s = allreduce_sum(float(rank + 1), world, torch.device("cpu") if (os.environ.get("TP_DDP_BACKEND") == "gloo" or not torch.cuda.is_available()) else device(lr))
    if rank == 0:
        print(f"[ddp selftest] world {world} sum {s}", flush=True)
    finish(world)
    return 0


if __name__ == "__main__":
    sys.exit(_selftest())
