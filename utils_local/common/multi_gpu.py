"""한 명령으로 GPU N 장 (2026-11-27; 폐쇄망 H100 80GB × 4). 모든 실험 (main·aux·idea) 공용.

계약 (main-table thread 와 같음):
  --num_gpus N (기본 = env NUM_GPUS 또는 1; shell 은 NUM_GPUS=4 만 export 하면 됨) = CUDA_VISIBLE_DEVICES 의 앞 N 장 (없으면 torch 가 보는 GPU 0..N-1). N > 보이는 수 → exit 2.
  항목 목록의 자리 k → worker k % N (utils_local/common/shard.py). GPU 마다 process 하나 = 모델 하나 (data parallel).
  --batch_size = GPU 당 batch (동시에 도는 수 = N × batch_size). 항목 seed 는 항목에만 달림 (N 과 무관).
  N = 1 이면 지금 code path 그대로 (이 모듈을 거치지 않음). 끝나면 부모가 shard 조각을 N = 1 과 같은 이름·같은 항목 기록으로 합침
  (도구마다 merge 함수). 이어 하기는 N 과 무관 (처음과 다른 N 으로 다시 돌려도 됨; 끊긴 항목은 끝난 것으로 치지 않음).
  진행: 부모가 막대 하나 (done_fn 으로 끝난 항목 수를 몇 초마다 셈; common/progress.py), 각 worker 의 log = <log_dir>/shard_<i>.log.

쓰는 법 (도구 main 안):
    from utils_local.common import multi_gpu as MG
    MG.add_args(ap)                                   # --num_gpus
    a = ap.parse_args(argv)
    if a.num_gpus > 1:
        rc = MG.run_on_gpus("utils_local.<pkg>.<module>", argv, a.num_gpus, log_dir, done_fn=lambda: <끝난 수>, total=<전체 수>, desc="…")
        return rc or <merge 함수>()                   # 모두 0 일 때만 합침 (빠진 항목이 있으면 merge 가 non-zero)
  worker 는 같은 모듈을 --num_gpus 1 --shard_id i --num_shards N 으로 다시 부른 것 (env SHARD_ID·NUM_SHARDS·CUDA_VISIBLE_DEVICES=그 GPU 하나).
  부모가 TERM·INT 를 받으면 worker process group 전부 TERM → 기다림 → 130. 부모가 KILL 로 죽으면 worker 는 PDEATHSIG TERM (Linux).
"""
import ctypes
import os
import signal
import subprocess
import sys
import time

DROP = ("--num_gpus", "--shard_id", "--num_shards")
SIG_RC = 130


def add_args(ap):
    from utils_local.common.shard import env_int
    def pos(v):
        n = int(v)
        if n < 1:
            print(f"[multi_gpu] --num_gpus 는 1 이상: {v}", file=sys.stderr, flush=True); raise SystemExit(2)
        return n
    d = env_int("NUM_GPUS", 1)
    if d < 1:
        print(f"[multi_gpu] env NUM_GPUS 는 1 이상: {d}", file=sys.stderr, flush=True); raise SystemExit(2)
    ap.add_argument("--num_gpus", type=pos, default=d,
                    help="GPU 수 N (기본 env NUM_GPUS 또는 1; CUDA_VISIBLE_DEVICES 의 앞 N 장; 항목 k → GPU k %% N, --batch_size 는 GPU 당). 1 = 지금 그대로")
    return ap


def _cuda_count():
    """CUDA 가 실제로 보는 장치 수 (torch 가 없거나 CUDA 가 없으면 None = 확인 못 함)."""
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        return None


def visible_devices():
    """CUDA_VISIBLE_DEVICES 의 장치 (중복·빈 값은 오류) — 실제 CUDA 장치 수가 그보다 적으면 그만큼만.
    시험 전용: env MG_TEST_DEVICES=3,3 이면 그 목록 그대로 (같은 GPU 에 worker 여럿; split·merge·seed 확인용, 실험에는 쓰지 않음)."""
    if os.environ.get("MG_TEST_DEVICES"):
        return [d.strip() for d in os.environ["MG_TEST_DEVICES"].split(",") if d.strip()]
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        c = None if os.environ.get("MG_SKIP_CUDA_CHECK") == "1" else _cuda_count()
        return [str(i) for i in range(c or 0)]
    devs = [d.strip() for d in cvd.split(",")]
    if devs == [""]:
        return []
    if any(d in ("", "-1") for d in devs) or len(set(devs)) != len(devs):
        print(f"[multi_gpu] CUDA_VISIBLE_DEVICES 에 빈 값·중복: {cvd!r}", file=sys.stderr, flush=True); raise SystemExit(2)
    if os.environ.get("MG_SKIP_CUDA_CHECK") == "1":               # 시험 (CPU): CUDA 를 부르지 않음
        return devs
    c = _cuda_count()
    return devs if c is None else devs[:c]


def check_num_gpus(n, devices=None):
    devs = visible_devices() if devices is None else devices
    if not isinstance(n, int) or n < 1:
        print(f"[multi_gpu] --num_gpus 는 1 이상: {n}", file=sys.stderr, flush=True); raise SystemExit(2)
    if n > len(devs):
        print(f"[multi_gpu] --num_gpus {n} > 보이는 GPU {len(devs)} 장 (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})", file=sys.stderr, flush=True)
        raise SystemExit(2)
    return devs[:n]


def child_argv(argv, i, n):
    """argv 에서 --num_gpus/--shard_id/--num_shards (값 포함, --x=v 꼴도) 를 빼고 worker 인자를 붙임."""
    out, skip = [], False
    for x in argv:
        if skip:
            skip = False; continue
        if x in DROP:
            skip = True; continue
        if any(x.startswith(d + "=") for d in DROP):
            continue
        out.append(x)
    return out + ["--num_gpus", "1", "--shard_id", str(i), "--num_shards", str(n)]


def strip_args(argv):
    """argv 에서 --num_gpus/--shard_id/--num_shards (값 포함) 를 뺌 (부모가 merge 를 자기 process 에서 부를 때)."""
    return child_argv(argv, 0, 1)[:-6]


def pdeathsig_preexec():
    """subprocess 의 preexec_fn: 이 process 가 죽으면 그 subprocess 도 TERM (worker 가 띄운 공식 평가 script 가 남지 않게)."""
    parent = os.getpid()

    def f():
        try:
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
        except OSError:
            pass
        if os.getppid() != parent:
            os._exit(1)
    return f


def device_ok(device):
    """--num_gpus > 1 의 worker 는 자기 GPU 하나만 봄 → --device cuda (= cuda:0). cpu 는 시험 (MG_SKIP_CUDA_CHECK=1) 에서만."""
    return device in ("cuda", "cuda:0") or (device == "cpu" and os.environ.get("MG_SKIP_CUDA_CHECK") == "1")


def _preexec_for(parent):
    def f():
        os.setsid()                                      # worker 마다 자기 process group (그 아래 자식까지 한 번에 TERM)
        try:
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG: 부모가 죽으면 TERM
        except OSError:
            pass
        if os.getppid() != parent:                       # 등록 전에 부모가 이미 죽었으면 바로 끝
            os._exit(1)
    return f


def run_on_gpus(module, argv, num_gpus, log_dir, done_fn=None, total=None, desc="", poll=5.0, python=None, devices=None):
    """module 을 GPU 마다 worker 로 띄우고 기다림. 반환: 0 (모두 0) · 첫 실패의 rc · 130 (신호). 실패한 worker 는 이름을 찍음."""
    devs = check_num_gpus(num_gpus, devices)
    os.makedirs(log_dir, exist_ok=True)
    procs, logs, stop = [], [], {"sig": 0}
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

    def kill_all():
        for p in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    def on_sig(signum, frame):
        stop["sig"] = signum; kill_all()
    for s in old:
        signal.signal(s, on_sig)
    bar = None
    try:
        for i, d in enumerate(devs):
            if stop["sig"]:
                break
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=d, SHARD_ID=str(i), NUM_SHARDS=str(num_gpus), NUM_GPUS="1")
            lp = os.path.join(log_dir, f"shard_{i}.log"); f = open(lp, "ab"); logs.append(f)
            cmd = [python or sys.executable, "-m", module] + child_argv(list(argv), i, num_gpus)
            procs.append(subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, preexec_fn=_preexec_for(os.getpid())))
            if stop["sig"]:                              # 띄우는 사이에 신호: 방금 띄운 것도 끔
                kill_all(); break
            print(f"[multi_gpu] worker {i}/{num_gpus} gpu {d} pid {procs[-1].pid} → {lp}", flush=True)
        if done_fn is not None and total is not None:
            from utils_local.common.shard import progress
            bar = progress(total, min(total, done_fn()), desc or module.rsplit(".", 1)[-1] + f" ×{num_gpus}gpu")
        t_last = time.time()
        while any(p.poll() is None for p in procs):
            time.sleep(0.5)
            if bar is not None and time.time() - t_last >= poll:
                bar.n = min(total, done_fn()); bar.refresh(); t_last = time.time()
        if bar is not None:
            bar.n = min(total, done_fn()); bar.refresh()
    finally:
        kill_all()
        for p in procs:
            p.wait()
        for f in logs:
            f.close()
        if bar is not None:
            bar.close()
        for s, h in old.items():
            signal.signal(s, h)
    rcs = [p.returncode for p in procs]
    for i, rc in enumerate(rcs):
        print(f"[multi_gpu] worker {i}/{num_gpus} gpu {devs[i]} rc={rc} log={os.path.join(log_dir, f'shard_{i}.log')}", flush=True)
    if stop["sig"] or len(procs) < num_gpus:
        print("[multi_gpu] 신호로 멈춤 (같은 명령으로 이어서)", flush=True); return SIG_RC
    bad = [(i, rc) for i, rc in enumerate(rcs) if rc != 0]
    if bad:
        print(f"[multi_gpu] 실패 worker: {', '.join(f'{i} (gpu {devs[i]}, rc {rc})' for i, rc in bad)}", flush=True)
        rc = bad[0][1]
        return SIG_RC if rc < 0 or rc in (130, 143) else rc
    return 0
