"""GPU sharing helpers (online server: other researchers come first).

  python -m utils_local.check.gpu_guard --checks 30 --interval 60 --max_used_mib 1024 [--quick 1]
      waits until the GPU is idle (memory.used < max_used_mib and no compute process) `checks` times in a row,
      exit 0 = idle, 3 = timeout, 4 = nvidia-smi not usable.
      --quick n: n checks are enough while the GPU has been idle from the first look on (a step that follows our own
      previous step at once); after one busy look the full `checks` count again.
other_compute_pids() is used by measure.py (--yield_gpu 1) between videos.
"""
import argparse
import os
import subprocess
import sys
import time


def _smi(args, gpu=None):
    cmd = ["nvidia-smi"] + (["-i", str(gpu)] if gpu is not None else []) + args
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip() or "nvidia-smi failed")
    return [l.strip() for l in r.stdout.splitlines() if l.strip()]


def memory_used_mib(gpu=None):
    return [int(v) for v in _smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"], gpu)]


def compute_pids(gpu=None):
    out = []
    for line in _smi(["--query-compute-apps=pid", "--format=csv,noheader,nounits"], gpu):
        try:
            out.append(int(line.split(",")[0]))
        except ValueError:
            pass
    return out


def other_compute_pids(own=None, gpu=None):
    """Compute processes on the GPU that are not ours. [] when nvidia-smi cannot be read."""
    own = set(own or [os.getpid()])
    try:
        return [p for p in compute_pids(gpu) if p not in own]
    except Exception:
        return []


def wait_idle(checks=30, interval=60.0, max_used_mib=1024, timeout_min=0.0, gpu=None, quick=0):
    t0 = time.time()
    streak = 0
    need = quick if quick > 0 else checks
    while True:
        try:
            used, pids = memory_used_mib(gpu), compute_pids(gpu)
        except Exception as e:
            print(f"[gpu_guard] nvidia-smi not usable: {e}", flush=True)
            return 4
        idle = max(used, default=0) < max_used_mib and not pids
        streak = streak + 1 if idle else 0
        if not idle:
            need = checks  # somebody was seen: the quick start is off
        print(f"[gpu_guard] {time.strftime('%H:%M:%S')} used={used} MiB compute_pids={pids} "
              f"idle {streak}/{need}", flush=True)
        if streak >= need:
            return 0
        if timeout_min and time.time() - t0 > timeout_min * 60:
            return 3
        time.sleep(interval)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", type=int, default=30)
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between checks")
    ap.add_argument("--max_used_mib", type=int, default=1024)
    ap.add_argument("--timeout_min", type=float, default=0.0, help="0 = wait forever")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--quick", type=int, default=0, help="checks that are enough while no busy look was seen (0 = off)")
    a = ap.parse_args(argv)
    return wait_idle(a.checks, a.interval, a.max_used_mib, a.timeout_min, a.gpu, a.quick)


if __name__ == "__main__":
    sys.exit(main())
