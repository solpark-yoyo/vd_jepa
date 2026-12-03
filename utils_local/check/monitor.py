"""Status of JEPA-SCORE runs, in the order of the ARIS /monitor-experiment skill (read-only, starts nothing).

  python -m utils_local.check.monitor --runs workdir/jepa_score [--log_lines 30]
  python -m utils_local.check.monitor --compare <run A> <run B>     # same videos, score difference
  python -m utils_local.check.monitor --runs workdir/jepa_score --merge_timing <out.csv>   # timing rows of all runs

  1. what is running  : screen / tmux sessions, our processes, GPU use, ARIS watchdog summary (when it runs)
  2. log tail         : last lines of the newest log of every run that is not completed
  3. result files     : one table row per run from progress*.json, scores*.jsonl, timing*.csv (raw numbers)
  4. flags            : machine-checkable problems only (non-finite score, failed, process gone, stalled, stopped,
                        out-of-memory retries, other GPU users, more than 1 singular value at the eps floor)
--runs takes run folders or parents (every folder below that holds a progress*.json or scores*.jsonl).
"""
import argparse
import csv
import glob
import json
import os
import socket
import statistics
import subprocess
import sys
import time

from utils_local.jepa_score.measure import read_jsonl

WATCHDOG = "/tmp/aris-watchdog"


def sh(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()
    except FileNotFoundError:
        return f"({cmd[0]} not installed)"
    except Exception as e:
        return f"({cmd[0]}: {e})"


def find_runs(paths):
    runs = []
    for p in paths:
        for dp, dns, fns in os.walk(p):
            dns[:] = [d for d in dns if d not in ("sv", "log", "topk")]
            if any(f.startswith(("progress", "scores")) and f.endswith((".json", ".jsonl")) for f in fns):
                runs.append(dp)
    return sorted(set(runs))


def read_run(run):
    scores = {}
    for p in sorted(glob.glob(os.path.join(run, "scores*.jsonl"))):
        for r in read_jsonl(p):
            scores[r["id"]] = r
    timing = {}
    for p in sorted(glob.glob(os.path.join(run, "timing*.csv"))):
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    row["total_s"], row["peak_vram_mib"] = float(row["total_s"]), float(row["peak_vram_mib"])
                except (TypeError, ValueError, KeyError):
                    continue
                timing[row["id"]] = row
    progress = []
    for p in sorted(glob.glob(os.path.join(run, "progress*.json"))):
        try:
            with open(p) as f:
                d = json.load(f)
            d["_age_s"] = time.time() - os.path.getmtime(p)
            d["_shard"] = os.path.basename(p) != "progress.json"
            progress.append(d)
        except (OSError, json.JSONDecodeError):
            pass
    logs = sorted(glob.glob(os.path.join(run, "log", "*.log")), key=os.path.getmtime)
    return {"run": run, "scores": scores, "timing": timing, "progress": progress, "log": logs[-1] if logs else None}


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def fmt(v, nd=1):
    return "-" if v is None else f"{v:.{nd}f}"


def summarize(d, base):
    sc = d["scores"]
    vals = [r["score"] for r in sc.values() if r.get("score") is not None]
    n_err = sum(1 for r in sc.values() if r.get("error"))
    n_bad = sum(1 for r in sc.values() if r.get("score") is None and not r.get("error"))
    clip = [r["n_clipped"] for r in sc.values() if r.get("n_clipped") is not None]
    ts = [t["total_s"] for t in d["timing"].values()]
    vr = [t["peak_vram_mib"] for t in d["timing"].values()]
    chunks = sorted({t.get("jac_chunk", "") for t in d["timing"].values()})
    pr = d["progress"]
    total = max(sum(p.get("total") or 0 for p in pr if p["_shard"]),  # shards add up; a one-process run has its own count
                max((p.get("total") or 0 for p in pr if not p["_shard"]), default=0)) or None
    status = ",".join(sorted({p.get("status", "?") for p in pr})) or "no progress file"
    eta = sum(p.get("eta_min") or 0 for p in pr if p.get("status") == "running") if pr else None
    age = min((p["_age_s"] for p in pr), default=None)
    flags = []
    if n_bad:
        flags.append(f"BAD  {n_bad} non-finite score(s)")
    if n_err:
        flags.append(f"WARN {n_err} unreadable video(s)")
    for p in pr:
        st = p.get("status")
        if st == "failed":
            flags.append(f"BAD  failed: {p.get('message', '')}")
        if st in ("paused", "stopped"):
            flags.append(f"WARN {st}: {p.get('message', '')}")
        if st == "running":
            if p.get("host") == socket.gethostname() and not alive(p.get("pid")):
                flags.append(f"BAD  process {p.get('pid')} is gone but the status is still running")
            elif p["_age_s"] > max(900.0, 5.0 * (p.get("mean_s") or 0.0)):
                flags.append(f"BAD  stalled: no progress update for {p['_age_s'] / 60:.1f} min")
    if len(chunks) > 1:
        flags.append(f"WARN jac_chunk changed during the run ({'/'.join(map(str, chunks))}): out-of-memory retry")
    if clip and max(clip) > 1:
        flags.append(f"WARN singular values below eps per video: {min(clip)}–{max(clip)} (0 or 1 is expected, see the "
                     f"note under the table; more than 1 means the eps floor shapes the score)")
    name = os.path.relpath(d["run"], base)
    row = [os.path.basename(d["run"]) if name == "." else name, status, f"{len(sc)}/{total if total is not None else '?'}",
           f"{fmt(statistics.mean(ts)) if ts else '-'} ({fmt(min(ts)) if ts else '-'}–{fmt(max(ts)) if ts else '-'})",
           fmt(max(vr), 0) if vr else "-",
           f"{fmt(min(vals), 2)} / {fmt(statistics.median(vals), 2)} / {fmt(max(vals), 2)}" if vals else "-",
           str(n_bad), f"{min(clip)}–{max(clip)}" if clip else "-", "/".join(map(str, chunks)) or "-", fmt(eta) if eta else "-",
           f"{age / 60:.1f} min" if age is not None else "-"]
    return row, flags


def compare(a, b):
    sa = {i: r["score"] for i, r in read_run(a)["scores"].items() if r.get("score") is not None}
    sb = {i: r["score"] for i, r in read_run(b)["scores"].items() if r.get("score") is not None}
    common = sorted(set(sa) & set(sb))
    print(f"[compare] {a}\n[compare] {b}\n[compare] common videos {len(common)}")
    if not common:
        return 1
    worst = max(common, key=lambda i: abs(sa[i] - sb[i]))
    for i in common:
        print(f"[compare] {i}  {sa[i]:.4f}  {sb[i]:.4f}  diff {sa[i] - sb[i]:+.4f}")
    print(f"[compare] max |diff| {abs(sa[worst] - sb[worst]):.4f} ({worst}), "
          f"relative {abs(sa[worst] - sb[worst]) / max(abs(sa[worst]), 1e-12):.2e}")
    return 0


def merge_timing(paths, out):
    """timing*.csv of every run under `paths` -> one csv (column `run` first, then the timing columns)."""
    roots = [os.path.abspath(p) for p in paths]
    base = roots[0] if len(roots) == 1 else os.path.commonpath(roots)
    rows = []
    for run in find_runs(paths):
        name = os.path.relpath(os.path.abspath(run), base)
        for p in sorted(glob.glob(os.path.join(run, "timing*.csv"))):
            with open(p, newline="") as f:
                rows += [{"run": os.path.basename(os.path.abspath(run)) if name == "." else name, **r}
                         for r in csv.DictReader(f) if r.get("id")]
    cols = ["run"] + list(dict.fromkeys(k for r in rows for k in r if k != "run"))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(out + ".tmp", out)
    print(f"[timing] {len(rows)} rows of {len({r['run'] for r in rows})} runs -> {out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["workdir/jepa_score"])
    ap.add_argument("--log_lines", type=int, default=30)
    ap.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--merge_timing", default="", metavar="OUT_CSV",
                    help="only write the timing rows (seconds, peak VRAM per video) of all runs into one csv")
    ap.add_argument("--fit_n", nargs=2, metavar=("RUN", "MINUTES"),
                    help="only print how many videos fit in MINUTES at the mean seconds per video of RUN ('unknown' without timing)")
    a = ap.parse_args(argv)
    if a.compare:
        return compare(*a.compare)
    if a.merge_timing:
        return merge_timing(a.runs, a.merge_timing)
    if a.fit_n:
        ts = [t["total_s"] for t in read_run(a.fit_n[0])["timing"].values()]
        print(max(1, int(float(a.fit_n[1]) * 60 / statistics.mean(ts))) if ts else "unknown")
        return 0

    print(f"# monitor  {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}  host {socket.gethostname()}\n")
    print("## 1. What is running\n")
    print("screen -ls:\n" + sh(["screen", "-ls"]) + "\n")
    print("tmux ls:\n" + sh(["tmux", "ls"]) + "\n")
    procs = [l for l in sh(["pgrep", "-af", "utils_local.jepa_score"]).splitlines() if "check.monitor" not in l]
    print("our processes (pgrep -af utils_local.jepa_score):\n" + ("\n".join(procs) or "(none)") + "\n")
    print("GPU:\n" + sh(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                         "--format=csv,noheader"]))
    apps = sh(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    print("GPU compute processes:\n" + (apps or "(none)") + "\n")
    summary = os.path.join(WATCHDOG, "status", "summary.txt")
    if os.path.exists(summary):
        with open(summary) as f:
            print("ARIS watchdog summary:\n" + f.read().strip())
        alerts = os.path.join(WATCHDOG, "alerts.log")
        if os.path.exists(alerts):
            with open(alerts) as f:
                print("ARIS watchdog alerts (last 5):\n" + "".join(f.readlines()[-5:]).strip())
        print()
    else:
        print("ARIS watchdog: no summary at " + summary + "\n")

    runs = [read_run(r) for r in find_runs(a.runs)]
    roots = [os.path.abspath(p) for p in a.runs]
    base = roots[0] if len(roots) == 1 else os.path.commonpath(roots)  # runs are named relative to what was asked for
    print("## 2. Log tail\n")
    shown = False
    for d in runs:
        if d["log"] and any(p.get("status") != "completed" for p in d["progress"]):
            shown = True
            with open(d["log"], errors="replace") as f:
                tail = f.readlines()[-a.log_lines:]
            print(f"{d['log']} (last {len(tail)} lines):\n```\n{''.join(tail).rstrip()}\n```\n")
    if not shown:
        print("(no run is in progress, paused or failed)\n")

    print("## 3. Result files\n")
    print("| run | status | done/total | s per video mean (min–max) | peak VRAM MiB (max) | score min / median / max "
          "| non-finite | sv below eps (min–max) | jac_chunk | ETA min | last update |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    all_flags = []
    for d in runs:
        d["run"] = os.path.abspath(d["run"])
        row, flags = summarize(d, base)
        print("| " + " | ".join(row) + " |")
        all_flags += [f"{f}  [{row[0]}]" for f in flags]
    if not runs:
        print("| (no run found) | | | | | | | | | | |")
    print("\nsv below eps: singular values under the eps floor per video. 0 or 1 is expected: the final LayerNorm of "
          "the encoder keeps one direction of the mean embedding constant, so one singular value of J is 0 up to "
          "float32 noise (it lands just under or just over eps).")
    print("\n## 4. Flags\n")
    ours = {l.split()[0] for l in procs if l.split()}
    others = [l for l in apps.splitlines() if l and not l.startswith("(") and l.split(",")[0].strip() not in ours]
    if others:
        all_flags.append("WARN other compute process(es) on the GPU: " + "; ".join(others))
    print("\n".join("- " + f for f in all_flags) if all_flags else "- OK  no flag")
    return 1 if any(f.startswith("BAD") for f in all_flags) else 0


if __name__ == "__main__":
    sys.exit(main())
