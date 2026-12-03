"""MOTIVE 선택 data 로 Wan2.2-TI2V-5B DiT 파인튜닝 (part C, 2026-11-29). full (FSDP) / lora (wan.inject; 온라인 기능 확인용).

  python -m utils_local.motive.finetune --ckpt <Wan2.2-TI2V-5B-Diffusers> --lat_dir <latents 폴더> --selected <selected.csv> \
      --out <results/ckpt> --log_dir <record/train> --mode full|lora --lr 1e-5 --repeat 50 --global_batch 4 --seed 0 --num_gpus 4 \
      --save_every 500 [--max_steps 0] [--rank 16] [--grad_ckpt 1] [--device cuda] [--stop_after n] [--optim adamw|adamw8bit]

data: <lat_dir>/<id>.pt = {latents [48, F, h, w] f32, prompt_embeds bf16 [512, 4096], …} (part B latents.py). T5·VAE 는 불러오지 않음.
순서 (epoch 없음): 목록 = selected ids × repeat (ids 를 repeat 번 이어 붙임) 을 torch.Generator().manual_seed(seed) 의 randperm 으로 한 번 섞음.
  step s 는 global 자리 [s·GB, (s+1)·GB) (마지막 step 은 짧을 수 있음). steps = ceil(len / GB) (--max_steps > 0 이면 그 값으로 자름).
sample 마다 noise (sample_noise): Generator().manual_seed(seed·1000003 + global 자리) 에서 u ~ U(0,1) [1] 먼저, 그 다음 ε ~ N(0, I) (latent 꼴).
  → rank·N·micro-batch 와 무관 (global 자리에만 달림). 자리는 1000003 보다 작아야 seed 사이에 겹치지 않음 (확인함).
  σ = wan.flow_sigma(u, shift) (shift = ckpt scheduler flow_shift, --shift > 0 이면 그 값), x_t = (1−σ)x0 + σε, v* = ε − x0, timestep = 1000σ
  (wan.expand_timestep: Wan2.2 TI2V 의 token 마다 timestep). sample loss = mean((v − v*)²), step loss = global batch 평균.
--num_gpus N (rank 마다 process; 부모가 RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT env 로 N 개를 띄움, CUDA_VISIBLE_DEVICES = multi_gpu.check_num_gpus(N)
  의 목록, rank r 은 cuda:r; 경로 인자는 부모가 절대 경로로 바꿔 넘김). GB 는 N 의 배수가 아니어도 됨 (Codex r1). rank r 은 global batch 의 자리 r, r+N, r+2N, … (strided) 를 micro-batch 1 로 하나씩 backward (gradient 누적).
  gradient = Σ_i ∇L_i / b (b = 그 step 의 실제 sample 수) → N 과 무관하게 같은 식 (합산 순서에 따른 fp 차이만).
  - replicate (lora, --device cpu 시험, full + adamw8bit): 모델 전체가 rank 마다, backward 뒤 all_reduce(SUM) (N = 1 이면 통신 없음).
  - fsdp (mode full, cuda, adamw; N = 1 도 world 1 FSDP → N 과 무관하게 같은 정밀도, Codex r1): FSDP FULL_SHARD, transformer block 마다 wrap, MixedPrecision(param bf16, reduce fp32), fp32 master (sharded),
    use_orig_params. FSDP 는 gradient 를 N 으로 나누므로 loss 에 N/b 를 곱함. rank 마다 ceil(GB/N) 번 micro-step 으로 맞추고, sample 이 모자란
    rank (GB 가 N 의 배수가 아닐 때·마지막 짧은 step) 는 weight 0 의 dummy forward/backward 를 함 (collective 수를 맞춤). (CPU·gloo 에서는 FSDP 가 돌지 않음 (torch 2.5: "FSDP needs a non-CPU
    accelerator") → 시험은 replicate 로만 N=1 vs N=2 동치를 확인; fsdp 경로는 offline H100 에서 처음 돔.)
optimizer: torch AdamW(lr, betas (0.9, 0.999), eps 1e-8, weight_decay 0) — lora_train 과 같음 (DiffSynth 기본 wd 0.01 이 아니라 wd 0 을 고름; 논문 미기재,
  --weight_decay 로 바꿈), LR 상수, grad clip 1.0 (clip 전 norm 을 gnorm 으로 기록). 비유한 loss·gnorm → optimizer step 전에 멈춤.
mode full: DiT parameter 전부 학습. 메모리 (fp32 master + grad + Adam m·v = 16 byte/param): 5B → 80 GB → N = 1 (H100 80 GB) 에는 안 들어감.
  N = 1 full 은 --optim adamw8bit (bitsandbytes, ≈ 10 byte/param ≈ 50 GB + 활성값; replicate 경로) 또는 N ≥ 4 FSDP (≈ 20 GB/GPU + 활성값) 를 씀.
  replicate 에서 들어가지 않을 것 같으면 경고만. 정밀도: fsdp = param bf16 계산 + fp32 reduce·master (N 과 무관), replicate cuda (adamw8bit)
  = fp32 param + autocast bf16 (같은 식, bf16 수치 차이 → 경고), CPU 시험 = fp32 (autocast 없음).
  끝: <out>/transformer/ (diffusers save_pretrained 꼴: config.json (ckpt/transformer 의 것) + diffusion_pytorch_model.safetensors, --save_dtype bf16) + <out>/done.json.
mode lora: torch.manual_seed(seed) 뒤 wan.inject(tr, rank) (LoRA param 만 학습, base bf16), 끝: wan.save_lora → <out>/lora.safetensors (+ .json; gen.py --lora) + done.json.
이어 하기: <out>/resume/step_<s>/ (full + adamw = torch.distributed.checkpoint 의 sharded state (model + optim; 다른 N 으로도 읽힘),
  그 밖 = rank 0 의 torch.save state.pt) + resume.json {step, conf} (마지막에 씀 = 완료 표시). 같은 명령 → resume.json 이 있는 가장 큰 step 에서 이어 감
  (conf 가 다르면 멈춤). 새 checkpoint 가 끝나면 그 전 것은 지움 (--keep_ckpt 개만 남김). done.json = {conf, step, files_sha256 (최종 가중치 파일
  전체 sha256)}: 같은 conf 이고 파일이 모두 있고 sha256 이 같으면 아무것도 안 함; conf 가 다르거나 가중치가 없거나 바뀌었으면 멈춤 (다시 학습하지
  않음, Codex r3). 출력: --out 은 ROOT/workdir 또는 ROOT/ckpt/lora_ckpt, --log_dir 은 ROOT/workdir 아래만 (realpath; 그 아래 실제 생성 경로도 확인,
  하위 symlink 금지; motive.outpath, Codex r4). ckpt 지문 = transformer·scheduler 파일 전체 sha256 (motive.common.dir_fp; 첫 실행만 ≈ 20 GB 읽음).
  latent 지문 = 파일 전체 sha256 (<out>/lat_sha_cache.json 에 크기·mtime_ns·inode 와 함께 cache; 새 실행이면 부모가 미리 채움). done.json·
  resume checkpoint 가 있으면 (완료 확인·이어 하기) cache 를 쓰지 않고 모두 다시 해시 (rank 마다; Codex r2).
  --save_every k step 마다 + --stop_after n (시험·중간 멈춤: n step 뒤 저장하고 멈춤). conf 에 num_gpus 는 넣지 않음 (다른 N 으로 이어 해도 됨).
log: <log_dir>/train_log.csv (step, loss, lr, gnorm, sec, peak_vram_mib), rank 0 만 tqdm (common.progress.pbar). resume 때 그 step 보다 뒤 줄은 지움.
바꿔 끼우기 (시험): env MOTIVE_FT_FACTORY="<module>:<함수>" (함수(ckpt, device) → nn.Module, 호출 꼴 tr(hidden_states=, timestep=,
  encoder_hidden_states=, return_dict=False)[0]) 이면 wan.load_transformer 대신 그것 (subprocess rank 에도 env 로 넘어감). conf 에 기록.
"""
import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

import torch

from utils_local.common import multi_gpu as MG
from utils_local.jepa_reward import wan

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_COLS = ["step", "loss", "lr", "gnorm", "sec", "peak_vram_mib"]
SEED_MUL = 1000003
SCHEDULE = "ids*repeat randperm(Generator(seed)); step s = [s*GB,(s+1)*GB); noise Generator(seed*1000003+global_idx): u[1] then eps"


def tag(*x):
    print("[motive.finetune]", *x, flush=True)


# ---------------------------------------------------------------- 순서·noise (순수 함수; 시험이 직접 부름)
def schedule(n_ids, repeat, seed):
    """→ 자리마다 id 번호 (길이 n_ids·repeat). 목록 [ids, ids, …] 의 자리 p = ids[p % n_ids] 를 randperm 으로 섞음."""
    g = torch.Generator().manual_seed(seed)
    return [p % n_ids for p in torch.randperm(n_ids * repeat, generator=g).tolist()]


def n_steps(n_items, gb, max_steps=0):
    s = math.ceil(n_items / gb)
    return min(s, max_steps) if max_steps > 0 else s


def rank_positions(b, rank, world):
    """global batch 안 자리 (0..b-1) 중 rank 의 것 (strided: r, r+N, …)."""
    return list(range(rank, b, world))


def sample_noise(seed, gidx, shape, shift):
    """global 자리 gidx 의 (ε, σ [1]). rank·N·micro-batch 와 무관."""
    g = torch.Generator().manual_seed(seed * SEED_MUL + gidx)
    u = torch.rand(1, generator=g)
    eps = torch.randn(tuple(shape), generator=g)
    return eps, wan.flow_sigma(u, shift)


# ---------------------------------------------------------------- 입력·지문
def read_selected(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if "id" not in (rd.fieldnames or []):
            raise SystemExit(f"[motive.finetune] {path} header 에 'id' 열이 없음")
        ids = [r["id"] for r in rd]
    if not ids or any(not i for i in ids) or len(set(ids)) != len(ids):
        raise SystemExit(f"[motive.finetune] {path}: id 목록이 비었거나 빈 값·중복")
    return ids


def _sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def lat_ident(lat_dir, ids, cache_path=None, use_cache=True):
    """latent 파일 전체 sha256 (Codex r1: 앞뒤 일부만 보면 중간이 바뀐 것을 놓침). cache_path = {id: [size, mtime_ns, sha, inode]} json:
    크기·mtime_ns·inode 가 같으면 다시 읽지 않음 (1000 clip × ≈ 10 MB 를 rank 마다 다시 읽지 않게; 부모가 미리 채움).
    use_cache=False = cache 를 믿지 않고 모두 다시 해시 (cache 는 새 값으로 갱신; 이어 하기·완료 확인 때, Codex r2)."""
    miss = [i for i in ids if not os.path.isfile(os.path.join(lat_dir, i + ".pt"))]
    if miss:
        raise SystemExit(f"[motive.finetune] latent 가 없음 {len(miss)}/{len(ids)} (예 {miss[:3]}) in {lat_dir}")
    cache = {}
    if cache_path and os.path.isfile(cache_path):
        try:
            cache = json.load(open(cache_path))
        except ValueError:
            cache = {}
    items, new = [], False
    for i in ids:
        q = os.path.join(lat_dir, i + ".pt"); st = os.stat(q)
        c = cache.get(i)
        if not (use_cache and c and len(c) == 4 and c[0] == st.st_size and c[1] == st.st_mtime_ns and c[3] == st.st_ino):
            c2 = [st.st_size, st.st_mtime_ns, _sha256(q), st.st_ino]
            new = new or c2 != c; c = cache[i] = c2
        items.append([i, c[0], c[2]])
    if new and cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        write_json(cache_path, cache)
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]


def ckpt_ident(ckpt):
    """Wan ckpt 의 transformer·scheduler 폴더 지문 = 파일마다 전체 sha256 (motive.common.dir_fp / content_sha; cache json 에 기억 → 첫 실행만
    ≈ 20 GB 를 읽음). wan.ckpt_fp (앞뒤 1 MiB) 는 중간이 바뀐 가중치를 못 잡음 (Codex r4)."""
    if not os.path.isdir(ckpt):
        return "missing"
    from utils_local.motive import common as MC
    subs = [x for x in ("transformer", "scheduler") if os.path.isdir(os.path.join(ckpt, x))]
    return MC.dir_fp(ckpt, subs) if subs else "missing"


def check_paths(a):
    """출력 경로 (Codex r3·r4): --out 은 ROOT/workdir 또는 ROOT/ckpt/lora_ckpt, --log_dir 은 ROOT/workdir 아래 (realpath). --out·--log_dir 아래에
    실제로 만드는 경로 (resume/, transformer/, lora.safetensors, lat cache, train_log.csv, rank log) 도 realpath 확인, 하위 symlink 금지.
    시작할 때와 저장 직전마다 부름."""
    from utils_local.motive.outpath import check_no_links, check_out
    check_out(a.out, "motive.finetune", allow_ckpt=True); check_out(a.log_dir, "motive.finetune")
    for top in (a.out, a.log_dir):
        check_no_links(top, "motive.finetune")
    for q in ("resume", "transformer", "transformer.tmp", "lora.safetensors", "done.json", "conf.json", "lat_sha_cache.json"):
        check_out(os.path.join(a.out, q), "motive.finetune", allow_ckpt=True)
    for q in ("train_log.csv", "rank_1.log"):
        check_out(os.path.join(a.log_dir, q), "motive.finetune")


def lat_cache_path(a):
    return os.path.join(a.out, "lat_sha_cache.json")


def factory_spec():
    return os.environ.get("MOTIVE_FT_FACTORY", "")


def load_model(ckpt, device):
    spec = factory_spec()
    if spec:
        mod, fn = spec.split(":")
        return getattr(importlib.import_module(mod), fn)(ckpt, device)
    return wan.load_transformer(ckpt, device)


def make_conf(a, ids, shift, use_cache=True):
    c = {"mode": a.mode, "lr": a.lr, "repeat": a.repeat, "global_batch": a.global_batch, "seed": a.seed, "max_steps": a.max_steps,
         "steps": n_steps(len(ids) * a.repeat, a.global_batch, a.max_steps), "shift": shift, "weight_decay": a.weight_decay,
         "betas": [0.9, 0.999], "eps": 1e-8, "grad_clip": 1.0, "optim": a.optim, "schedule": SCHEDULE,
         "n_ids": len(ids), "ids_sha": hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16],
         "lat": lat_ident(a.lat_dir, ids, lat_cache_path(a), use_cache), "lat_fp": "sha256(full file)", "ckpt": ckpt_ident(a.ckpt), "ckpt_fp": "common.dir_fp(transformer,scheduler) = 전체 sha256",
         "factory": factory_spec(), "save_dtype": a.save_dtype}
    if a.mode == "lora":
        c["rank"] = a.rank
    return json.loads(json.dumps(c))


def conf_diff(old, new):
    return {k: ((old or {}).get(k), v) for k, v in new.items() if (old or {}).get(k) != v}


def write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- 여러 process 띄우기 (부모)
def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


PATH_FLAGS = ("--ckpt", "--lat_dir", "--selected", "--out", "--log_dir")


def abs_argv(argv):
    """경로 인자 (PATH_FLAGS, '--x v' 와 '--x=v' 꼴) 를 부모의 cwd 기준 절대 경로로 (Codex r1: 자식이 어디서 돌아도 같은 파일)."""
    out, nxt = [], False
    for x in argv:
        if nxt:
            out.append(os.path.abspath(x) if x else x); nxt = False; continue
        f = x.split("=", 1)[0]
        if f in PATH_FLAGS and "=" in x:
            v = x.split("=", 1)[1]; out.append(f"{f}={os.path.abspath(v) if v else v}"); continue
        out.append(x); nxt = x in PATH_FLAGS
    return out


def launch(a, argv):
    """rank 마다 같은 module 을 subprocess 로 (env RANK·WORLD_SIZE·LOCAL_RANK·MASTER_*). rank 0 은 이 terminal, 나머지는 <log_dir>/rank_<r>.log.
    하나라도 실패하면 나머지를 TERM. 반환: 0 · 첫 실패 rc · 130 (신호)."""
    N = a.num_gpus
    ckpt_ident(a.ckpt)                                                      # ckpt 전체 sha256 cache 를 부모가 먼저 채움 (rank 마다 20 GB 를 읽지 않게)
    from utils_local.motive import common as MC
    MC.flush_sha_cache()
    if not resuming(a):                                                     # 이어 하기·완료 확인이면 rank 마다 cache 없이 다시 해시 (아래 main)
        lat_ident(a.lat_dir, read_selected(a.selected), lat_cache_path(a))  # 새 실행: latent sha256 cache 를 미리 채움 (rank 들은 읽기만)
    devs = None if a.device == "cpu" else MG.check_num_gpus(N)
    os.makedirs(a.log_dir, exist_ok=True)
    port = str(_free_port())
    env0 = dict(os.environ, WORLD_SIZE=str(N), MASTER_ADDR="127.0.0.1", MASTER_PORT=port, NUM_GPUS=str(N),
                PYTHONPATH=ROOT + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    if devs is not None:
        env0["CUDA_VISIBLE_DEVICES"] = ",".join(devs)
    procs, logs, stop = [], [], {"sig": 0}

    def kill_all():
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except ProcessLookupError:
                    pass
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

    def on_sig(signum, frame):
        stop["sig"] = signum; kill_all()
    for s in old:
        signal.signal(s, on_sig)
    try:
        for r in range(N):
            env = dict(env0, RANK=str(r), LOCAL_RANK=str(r))
            out = None
            if r:
                f = open(os.path.join(a.log_dir, f"rank_{r}.log"), "ab"); logs.append(f); out = f
            procs.append(subprocess.Popen([sys.executable, "-m", "utils_local.motive.finetune"] + abs_argv(argv), env=env,
                                          stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT if out else None,
                                          preexec_fn=MG.pdeathsig_preexec()))
        tag(f"rank {N} 개 띄움 (device {a.device}{'' if devs is None else ' gpu ' + ','.join(devs)}, port {port}); rank>0 log = {a.log_dir}/rank_<r>.log")
        bad = None
        while any(p.poll() is None for p in procs):
            time.sleep(0.5)
            for r, p in enumerate(procs):
                if p.poll() not in (None, 0) and bad is None:
                    bad = (r, p.returncode); kill_all()
    finally:
        kill_all()
        for p in procs:
            p.wait()
        for f in logs:
            f.close()
        for s, h in old.items():
            signal.signal(s, h)
    if stop["sig"]:
        tag("신호로 멈춤 (같은 명령으로 이어서)"); return 130
    rcs = [p.returncode for p in procs]
    if bad is None and any(rcs):
        bad = next((r, rc) for r, rc in enumerate(rcs) if rc)
    if bad:
        tag(f"rank {bad[0]} 실패 rc={bad[1]} (rc 들 {rcs}; log {a.log_dir}/rank_<r>.log)")
        return 130 if bad[1] < 0 or bad[1] in (130, 143) else bad[1]
    return 0


# ---------------------------------------------------------------- 분산·모델
class Dist:
    def __init__(self, device, need_pg=False):
        self.rank = int(os.environ.get("RANK", 0)); self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.local = int(os.environ.get("LOCAL_RANK", self.rank))
        if device == "cpu":
            self.dev = torch.device("cpu")
        else:
            self.dev = torch.device("cuda", self.local) if device in ("cuda", "cuda:0") or self.world > 1 else torch.device(device)
            torch.cuda.set_device(self.dev)
        self.on = self.world > 1 or need_pg                         # need_pg: full + cuda 는 N = 1 이어도 FSDP (world 1) → process group 필요
        if self.on:
            if self.world == 1 and "MASTER_PORT" not in os.environ:
                os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(_free_port()))
            import torch.distributed as dist
            dist.init_process_group("gloo" if self.dev.type == "cpu" else "nccl", rank=self.rank, world_size=self.world)

    def sum_(self, t):
        if self.on:
            import torch.distributed as dist
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t

    def barrier(self):
        if self.on:
            import torch.distributed as dist
            dist.barrier()

    def close(self):
        if self.on:
            import torch.distributed as dist
            dist.destroy_process_group()


def memory_guard(n_params, a, dist):
    """full + replicate 에서 GPU 하나에 fp32 master·grad·optimizer 가 다 들어갈지 (경고만)."""
    if dist.dev.type != "cuda":
        return
    per = 4 + 4 + (2 if a.optim == "adamw8bit" else 8)
    need = n_params * per / 2**30
    tot = torch.cuda.get_device_properties(dist.dev).total_memory / 2**30
    if need > 0.9 * tot:
        tag(f"경고: full replicate 의 param·grad·{a.optim} 상태 ≈ {need:.1f} GiB > GPU {tot:.0f} GiB 의 90 % → OOM 예상. "
            f"--num_gpus ≥ 4 (FSDP) 또는 --optim adamw8bit 를 쓸 것")


def use_fsdp(a):
    """full + cuda + adamw → N 과 무관하게 FSDP (N = 1 도 world 1 FSDP; 같은 MixedPrecision = N 과 무관한 정밀도, Codex r1).
    adamw8bit (bitsandbytes) 는 FSDP 와 함께 쓰지 않음 → replicate (fp32 param + autocast bf16; 정밀도가 FSDP 와 다름, 경고)."""
    return a.mode == "full" and a.device != "cpu" and a.optim == "adamw"


def build(a, dist):
    """→ (model (fsdp 면 wrap 된 것), tr (원 module), params (학습), strategy)."""
    strategy = "fsdp" if use_fsdp(a) else "replicate"
    tr = load_model(a.ckpt, "cpu")
    for p in tr.parameters():
        p.requires_grad_(False)
    if a.mode == "lora":
        torch.manual_seed(a.seed)                                   # LoRA 초기값 (lora_train 과 같음)
        names = wan.inject(tr, a.rank)
        tag(f"LoRA {len(names)} layer rank {a.rank}")
    else:
        tr = tr.float()                                             # fp32 master
        for p in tr.parameters():
            p.requires_grad_(True)
    if a.grad_ckpt and hasattr(tr, "enable_gradient_checkpointing"):
        tr.enable_gradient_checkpointing()
    n_train = sum(p.numel() for p in tr.parameters() if p.requires_grad)
    if strategy == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp.wrap import ModuleWrapPolicy
        blocks = getattr(tr, "blocks", None)
        policy = ModuleWrapPolicy({type(blocks[0])}) if blocks is not None and len(blocks) else None
        model = FSDP(tr, auto_wrap_policy=policy, sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=dist.dev, use_orig_params=True,
                     mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                                    cast_forward_inputs=False, cast_root_forward_inputs=False),   # timestep (1000σ) 는 fp32 그대로
                     limit_all_gathers=True)
    else:
        if a.mode == "full":
            memory_guard(n_train, a, dist)
        model = tr.to(dist.dev)
    params = [p for p in model.parameters() if p.requires_grad]
    tag(f"mode {a.mode} strategy {strategy} world {dist.world} 학습 param {n_train / 1e6:.2f} M")
    return model, tr, params, strategy


def make_opt(a, params, strategy):
    if a.optim == "adamw8bit":
        if strategy == "fsdp":
            raise SystemExit("[motive.finetune] --optim adamw8bit 는 FSDP 와 함께 쓰지 않음 (N = 1 full 용)")
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise SystemExit("[motive.finetune] --optim adamw8bit 는 bitsandbytes 가 필요함")
        return bnb.optim.AdamW8bit(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=a.weight_decay)
    return torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=a.weight_decay)


# ---------------------------------------------------------------- checkpoint
def ckpt_kind(a):
    return "dcp" if (a.mode == "full" and a.optim == "adamw") else "torch"


def resume_root(a):
    return os.path.join(a.out, "resume")


def resuming(a):
    """done.json 또는 완료된 resume checkpoint 가 있음 (= 옛 입력과 같은지 확인하는 실행)."""
    return os.path.exists(os.path.join(a.out, "done.json")) or bool(complete_ckpts(a))


def complete_ckpts(a):
    """[(step, 폴더)] resume.json 이 있는 것만, step 오름차순."""
    r = resume_root(a)
    out = []
    if os.path.isdir(r):
        for d in os.listdir(r):
            if d.startswith("step_") and d[5:].isdigit() and os.path.isfile(os.path.join(r, d, "resume.json")):
                out.append((int(d[5:]), os.path.join(r, d)))
    return sorted(out)


def trainable_state(tr, a):
    return wan.lora_state(tr) if a.mode == "lora" else {k: v.detach().cpu() for k, v in tr.state_dict().items()}


def save_ckpt(a, step, conf, model, tr, opt, dist):
    check_paths(a)                                                  # 학습 중에 symlink 가 생겼어도 밖에 쓰지 않음
    d = os.path.join(resume_root(a), f"step_{step}")
    if dist.rank == 0:
        if os.path.exists(d):
            shutil.rmtree(d)                                        # 끊겨서 반쯤 쓴 같은 step (resume.json 없음)
        os.makedirs(d)
    dist.barrier()
    if ckpt_kind(a) == "dcp":
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict
        msd, osd = get_state_dict(model, opt)
        dcp.save({"model": msd, "optim": osd}, checkpoint_id=d)
    elif dist.rank == 0:                                            # replicate: 모든 rank 가 같은 값 → rank 0 만
        torch.save({"model": trainable_state(tr, a), "optim": opt.state_dict(), "step": step}, os.path.join(d, "state.pt.tmp"))
        os.replace(os.path.join(d, "state.pt.tmp"), os.path.join(d, "state.pt"))
    dist.barrier()
    if dist.rank == 0:
        write_json(os.path.join(d, "resume.json"), {"step": step, "conf": conf, "kind": ckpt_kind(a)})
        for s, old in complete_ckpts(a)[:-max(1, a.keep_ckpt)]:
            shutil.rmtree(old, ignore_errors=True)
    dist.barrier()


def load_ckpt(a, d, model, tr, opt):
    if ckpt_kind(a) == "dcp":
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
        msd, osd = get_state_dict(model, opt)
        st = {"model": msd, "optim": osd}
        dcp.load(st, checkpoint_id=d)
        set_state_dict(model, opt, model_state_dict=st["model"], optim_state_dict=st["optim"])
    else:
        st = torch.load(os.path.join(d, "state.pt"), map_location="cpu", weights_only=False)
        miss = [k for k in trainable_state(tr, a) if k not in st["model"]]
        if miss:
            raise SystemExit(f"[motive.finetune] {d}: state 에 없는 key {miss[:3]}")
        tr.load_state_dict(st["model"], strict=False)
        opt.load_state_dict(st["optim"])


def save_final(a, conf, model, tr, strategy, dist, step):
    check_paths(a)
    if a.mode == "lora":
        if dist.rank == 0:
            wan.save_lora(tr, os.path.join(a.out, "lora.safetensors"), conf=conf, rank=a.rank, method="motive.finetune:lora")
    else:
        if strategy == "fsdp":
            from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
            sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        else:
            sd = {k: v.detach().cpu() for k, v in tr.state_dict().items()}
        if dist.rank == 0:
            from safetensors.torch import save_file
            dt = torch.bfloat16 if a.save_dtype == "bf16" else torch.float32
            sd = {k: (v.to(dt) if v.is_floating_point() else v).contiguous() for k, v in sd.items()}
            dst, tmp = os.path.join(a.out, "transformer"), os.path.join(a.out, "transformer.tmp")
            shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
            save_file(sd, os.path.join(tmp, "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
            cfg = os.path.join(a.ckpt, "transformer", "config.json")
            if os.path.isfile(cfg):
                shutil.copy(cfg, os.path.join(tmp, "config.json"))
            elif hasattr(tr, "config") and hasattr(tr.config, "items"):
                write_json(os.path.join(tmp, "config.json"), dict(tr.config))
            shutil.rmtree(dst, ignore_errors=True)
            os.replace(tmp, dst)
        dist.barrier()
    if dist.rank == 0:
        write_json(os.path.join(a.out, "done.json"), {"conf": conf, "step": step, "mode": a.mode,
                                                      "files_sha256": {f: _sha256(os.path.join(a.out, f)) for f in final_files(a)}})


def final_files(a):
    """최종 가중치 파일 (<out> 기준 상대 경로). done.json 의 files_sha256 에 기록·완료 판정 때 확인."""
    if a.mode == "lora":
        return ["lora.safetensors", "lora.safetensors.json"]
    fs = ["transformer/diffusion_pytorch_model.safetensors"]
    return fs + (["transformer/config.json"] if os.path.isfile(os.path.join(a.out, "transformer", "config.json")) else [])


def check_final(a, d):
    """done.json 의 files_sha256 과 실제 파일 비교 → 다른 (없는·바뀐) 파일 목록."""
    rec = d.get("files_sha256") or {}
    if not rec:
        return ["(done.json 에 files_sha256 없음)"]
    return [f for f, h in rec.items() if not os.path.isfile(os.path.join(a.out, f)) or _sha256(os.path.join(a.out, f)) != h]


# ---------------------------------------------------------------- 학습
def load_item(lat_dir, i):
    d = torch.load(os.path.join(lat_dir, i + ".pt"), map_location="cpu", weights_only=False)
    return d["latents"].float(), d["prompt_embeds"]


def sample_loss(model, x0, c, eps, sig, dev):
    """sample 하나 ([1, …]) 의 flow-matching loss (scalar, grad)."""
    x0, eps = x0[None].to(dev), eps[None].to(dev)
    s5 = sig.to(dev).view(-1, 1, 1, 1, 1)
    xt = (1 - s5) * x0 + s5 * eps
    target = eps - x0
    ts = wan.expand_timestep((sig * 1000).to(dev), xt)
    cuda = dev.type == "cuda"
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
        v = model(hidden_states=xt.to(torch.bfloat16 if cuda else torch.float32), timestep=ts,
                  encoder_hidden_states=c[None].to(dev, torch.bfloat16 if cuda else torch.float32), return_dict=False)[0].float()
    return ((v - target) ** 2).mean()


def trim_log(log, step0):
    if not os.path.exists(log):
        return
    if step0 == 0:
        os.replace(log, log + ".stale"); return
    with open(log, newline="") as f:
        rows = list(csv.reader(f))
    keep = [r for r in rows[1:] if r and r[0].isdigit() and int(r[0]) <= step0]
    if len(keep) != len(rows) - 1:
        with open(log + ".tmp", "w", newline="") as f:
            csv.writer(f).writerows(rows[:1] + keep)
        os.replace(log + ".tmp", log)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--lat_dir", required=True); ap.add_argument("--selected", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--log_dir", default="", help="없으면 --out")
    ap.add_argument("--mode", required=True, choices=["full", "lora"])
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--repeat", type=int, default=50)
    ap.add_argument("--global_batch", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=500); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--rank", type=int, default=16, help="lora 만"); ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--stop_after", type=int, default=0)
    ap.add_argument("--shift", type=float, default=0.0, help="> 0 이면 ckpt scheduler 의 flow_shift 대신")
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adamw8bit"])
    ap.add_argument("--save_dtype", default="bf16", choices=["bf16", "fp32"], help="full 의 transformer/ 저장 dtype")
    ap.add_argument("--keep_ckpt", type=int, default=1, help="남길 resume checkpoint 수 (full 5B 하나 ≈ 60 GB)")
    MG.add_args(ap)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    a.log_dir = a.log_dir or a.out
    check_paths(a)                                                  # 출력 경로·하위 symlink 확인 (Codex r3·r4)
    if a.repeat < 1 or a.global_batch < 1:
        raise SystemExit("[motive.finetune] --repeat ≥ 1, --global_batch ≥ 1")
    if a.num_gpus > 1 and "RANK" not in os.environ:
        return launch(a, argv)
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world != a.num_gpus:
        raise SystemExit(f"[motive.finetune] WORLD_SIZE {world} ≠ --num_gpus {a.num_gpus}")
    ids = read_selected(a.selected)
    shift = a.shift or wan.flow_shift(a.ckpt)
    conf = make_conf(a, ids, shift, use_cache=not resuming(a))      # 이어 하기·완료 확인 = cache 를 쓰지 않고 전체 다시 해시 (Codex r2)
    order = schedule(len(ids), a.repeat, a.seed)
    steps = conf["steps"]
    if len(order) >= SEED_MUL:
        raise SystemExit(f"[motive.finetune] 목록 길이 {len(order)} ≥ {SEED_MUL}: noise seed 가 다른 --seed 와 겹침")
    done = os.path.join(a.out, "done.json")
    if os.path.exists(done):
        dj = json.load(open(done)); old = dj.get("conf")
        if old != conf:
            raise SystemExit(f"[motive.finetune] {a.out} 에 다른 설정으로 끝난 결과가 있음: {conf_diff(old, conf)}")
        bad = check_final(a, dj)
        if bad:                                                     # 다시 학습하지 않고 멈춤 (Codex r3): 사람이 확인
            raise SystemExit(f"[motive.finetune] {a.out}: done.json 은 같은 conf 인데 최종 가중치가 없거나 sha256 이 다름 {bad} → 확인 뒤 done.json·가중치를 옮기고 다시")
        tag(f"이미 끝남: {a.out}"); return 0
    cks = complete_ckpts(a)
    if cks:
        rj = json.load(open(os.path.join(cks[-1][1], "resume.json")))
        if rj.get("conf") != conf:
            raise SystemExit(f"[motive.finetune] {cks[-1][1]} 의 conf 가 다름: {conf_diff(rj.get('conf'), conf)}")
    if a.mode == "full" and a.device != "cpu" and a.optim == "adamw8bit":
        tag("경고: --optim adamw8bit 는 replicate 경로 (fp32 param + autocast bf16) → FSDP (param bf16) 와 정밀도가 다름")
    dist = Dist(a.device, need_pg=use_fsdp(a))
    try:
        return train(a, conf, ids, order, steps, cks, dist)
    finally:
        dist.close()


def train(a, conf, ids, order, steps, cks, dist):
    model, tr, params, strategy = build(a, dist)
    opt = make_opt(a, params, strategy)
    step0 = 0
    if cks:
        load_ckpt(a, cks[-1][1], model, tr, opt); step0 = cks[-1][0]
        tag(f"{cks[-1][1]} 에서 이어감: step {step0} 다음부터")
    GB, N, r = a.global_batch, dist.world, dist.rank
    log = os.path.join(a.log_dir, "train_log.csv")
    fl = lw = bar = None
    if r == 0:
        os.makedirs(a.log_dir, exist_ok=True); os.makedirs(a.out, exist_ok=True)
        trim_log(log, step0)
        new = not os.path.exists(log)
        fl = open(log, "a", newline=""); lw = csv.writer(fl)
        if new:
            lw.writerow(LOG_COLS); fl.flush()
        write_json(os.path.join(a.out, "conf.json"), conf)
        from utils_local.common.progress import pbar
        bar = pbar(total=steps, initial=step0, desc="[motive.finetune]", unit="step")
        tag(f"clip {len(ids)} × repeat {a.repeat} = {len(order)} sample, GB {GB}, steps {steps}, N {N}, strategy {strategy}, shift {conf['shift']}")
    dev = dist.dev
    m = math.ceil(GB / N)                                           # rank 당 최대 micro-step (fsdp: 모든 rank 를 이 수로 맞춤)
    last_saved = step0
    try:
        for step in range(step0, steps):
            t0 = time.time()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            lo, hi = step * GB, min((step + 1) * GB, len(order))
            b = hi - lo
            mine = [lo + j for j in rank_positions(b, r, N)]
            work = [(g, 1.0) for g in mine]
            if strategy == "fsdp":
                work += [(lo, 0.0)] * (m - len(work))               # collective 수를 맞추는 dummy (weight 0)
            scale = (N if strategy == "fsdp" else 1) / b
            model.train()
            opt.zero_grad(set_to_none=True)
            lsum = torch.zeros((), dtype=torch.float64)
            for g, w in work:
                x0, c = load_item(a.lat_dir, ids[order[g]])
                eps, sig = sample_noise(a.seed, g, x0.shape, conf["shift"])
                L = sample_loss(model, x0, c, eps, sig, dev)
                (L * (w * scale)).backward()
                if w:
                    lsum += float(L.detach())
            if strategy == "replicate":
                for p in params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.sum_(p.grad)
            loss = float(dist.sum_(lsum.to(dev) if dev.type == "cuda" else lsum)) / b
            if strategy == "fsdp":
                gn = model.clip_grad_norm_(1.0)
            else:
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            gn = float(gn)
            if not (math.isfinite(loss) and math.isfinite(gn)):
                raise SystemExit(f"[motive.finetune] step {step + 1}: loss {loss} gnorm {gn} 가 유한하지 않음 → optimizer·checkpoint 를 건드리지 않고 멈춤")
            opt.step()
            peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0
            if r == 0:
                lw.writerow([step + 1, f"{loss:.6f}", f"{opt.param_groups[0]['lr']:.6g}", f"{gn:.4g}", f"{time.time() - t0:.2f}", f"{peak:.0f}"]); fl.flush()
                bar.update(1); bar.set_postfix(loss=f"{loss:.4f}", gn=f"{gn:.3g}")
            s1 = step + 1
            stop = a.stop_after and s1 == a.stop_after and s1 < steps
            if s1 < steps and ((a.save_every and s1 % a.save_every == 0) or stop):
                save_ckpt(a, s1, conf, model, tr, opt, dist); last_saved = s1
            if stop:
                if r == 0:
                    tag(f"--stop_after {a.stop_after}: checkpoint step {s1} 만 남기고 멈춤")
                return 0
        save_final(a, conf, model, tr, strategy, dist, steps)
        if r == 0:
            tag(f"[Done] {a.mode} {steps} step → {a.out} (마지막 resume checkpoint step {last_saved})")
        return 0
    finally:
        if fl is not None:
            fl.close()
        if bar is not None:
            bar.close()


def _cli():
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return main()
    except KeyboardInterrupt:
        tag("중단 (신호; 같은 명령으로 마지막 checkpoint 에서 이어서)")
        return 130


if __name__ == "__main__":
    raise SystemExit(_cli())
