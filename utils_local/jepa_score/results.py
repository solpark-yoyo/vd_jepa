"""One json per milestone of the offline run (the aris_ps_v0 offline loop reports numbers from results/<MS>.json only).

  python -m utils_local.jepa_score.results <smoke|M0|M1|M2|M3> --out results/<MS>.json --exit_code <exit code of the milestone>
      [--runs_root workdir/jepa_score/videos=<DATA_NAME>/<model>] [--T_main 16] [--T_alt 8] [--fps 4] [--list <sample csv>]
      [--n_main 0] [--n_sub 200] [--chunk_alt 32] [--max_gpu_hours 48] [--budget results/budget.json] [--parts <json> ...]
      [--pytest_log <file>]

It measures nothing and starts nothing: it reads what the milestone left (run folders below --runs_root, their
analysis/ files, the json files given as --parts) and puts the numbers of the plan (refine-logs/EXPERIMENT_PLAN.md)
into one file. "status" tells whether the milestone ran through (done | failed, from --exit_code). Every criterion
has its value, its threshold and pass (null = not measured); a criterion that is not met is a result of the
experiment, not a failed run.

M0 also writes
  "gate"   : pass = the milestone ran through and no check of the code path failed (reference, data, finite scores).
             RUN.sh starts M1-M3 only after a passed gate. A reference that is not there is "not measured", not a failure.
  "budget" : the clip numbers of M1-M3 that fit into what is left of --max_gpu_hours, from the seconds per video
             measured here. The design (n_main : n_sub) is scaled by one factor so that the projection stays within
             95 % of the hours left. The same object goes to --budget (results/budget.json), which RUN.sh reads unless
             N_MAIN / N_SUB are given. Once a result file of M1, M2 or M3 lies beside it, that file is kept as it is
             ("kept" tells so): the hours used then hold the measurement the budget was made for, and a second M0
             would shrink the numbers of a design that is already running.
"gpu_hours" is the sum of the per-video seconds of the finished videos (loading the model and interrupted videos are
not in it). "design" holds the clip numbers as they are used: 0 (= all) is the length of the sample list.
"""
import argparse
import json
import math
import os
import platform
import re
import socket
import sys

import numpy as np

from utils_local.check import monitor
from .measure import read_list, utc, write_json

VARIANTS = ("reverse", "shuffle", "freeze", "hflip")
GATE = ("M0_ref_", "data", "finite")  # M0 criteria that stop M1-M3 when they fail (the others are results)
MARGIN = 0.95  # share of the GPU hours left that the projection of M1-M3 may take


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def run_stats(run):
    """Numbers of one run folder (None when the folder holds no run)."""
    if not os.path.isdir(run):
        return None
    d = monitor.read_run(run)
    sc, pr = d["scores"], d["progress"]
    vals = np.array([r["score"] for r in sc.values() if r.get("score") is not None], dtype=np.float64)
    ts = [t["total_s"] for t in d["timing"].values()]
    vr = [t["peak_vram_mib"] for t in d["timing"].values()]
    clip = [r["n_clipped"] for r in sc.values() if r.get("n_clipped") is not None]
    total = max(sum(p.get("total") or 0 for p in pr if p["_shard"]),
                max((p.get("total") or 0 for p in pr if not p["_shard"]), default=0)) or None
    q = (lambda p: float(np.percentile(vals, p))) if len(vals) else (lambda p: None)
    return {"run": run, "status": ",".join(sorted({p.get("status", "?") for p in pr})) or "no progress file",
            "n_listed": total, "n_scored": int(len(vals)), "n_unreadable": sum(1 for r in sc.values() if r.get("error")),
            "n_nonfinite": sum(1 for r in sc.values() if r.get("score") is None and not r.get("error")),
            "score": {"min": q(0), "q25": q(25), "median": q(50), "q75": q(75), "max": q(100),
                      "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None} if len(vals) else None,
            "sv_below_eps_max": max(clip) if clip else None,
            "seconds_per_video": {"mean": float(np.mean(ts)), "min": min(ts), "max": max(ts)} if ts else None,
            "peak_vram_mib_max": max(vr) if vr else None, "gpu_hours": sum(ts) / 3600.0,
            "jac_chunk": sorted({t.get("jac_chunk", "") for t in d["timing"].values()})}


def max_abs_diff(a, b):
    """Largest |score difference| over the videos two run folders share (None without a common video)."""
    if not (os.path.isdir(a) and os.path.isdir(b)):
        return None
    sa = {i: r["score"] for i, r in monitor.read_run(a)["scores"].items() if r.get("score") is not None}
    sb = {i: r["score"] for i, r in monitor.read_run(b)["scores"].items() if r.get("score") is not None}
    common = set(sa) & set(sb)
    return {"n": len(common), "max_abs_diff": max(abs(sa[i] - sb[i]) for i in common)} if common else None


def clips(n, n_list):
    """How many clips a limit of n takes from a list of n_list clips (0 = all; None when that cannot be told)."""
    return (n or None) if n_list is None else min(n or n_list, n_list)


def strict(obj):
    """The same object with every number that is not finite as None (NaN and Infinity are not json)."""
    if isinstance(obj, dict):
        return {k: strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [strict(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def crit(cid, text, value, ok):
    """One criterion. A value that is missing or not a number (e.g. a fit on too few clips) = not measured (pass None)."""
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return {"id": cid, "criterion": text, "value": None, "pass": None, "note": "computed, but not a number"}
    return {"id": cid, "criterion": text, "value": strict(value), "pass": None if value is None or ok is None else bool(ok)}


def pytest_counts(path):
    try:
        with open(path, errors="replace") as f:
            lines = [l for l in f if re.search(r"\b(passed|failed|error|errors|no tests ran)\b.* in [0-9.]+s", l)]
    except OSError:
        return None
    if not lines:
        return None
    out = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|deselected|errors?|xfailed|xpassed)", lines[-1])}
    return {"summary": lines[-1].strip(" =\n"), "passed": out.get("passed", 0), "failed": out.get("failed", 0),
            "skipped": out.get("skipped", 0), "errors": out.get("error", 0) + out.get("errors", 0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("milestone", choices=["smoke", "M0", "M1", "M2", "M3"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--exit_code", type=int, required=True, help="exit code of the milestone's commands (0 = ran through)")
    ap.add_argument("--runs_root", default="", help="folder that holds the run folders T=<T>_fps=<fps>...")
    ap.add_argument("--T_main", type=int, default=16)
    ap.add_argument("--T_alt", type=int, default=8)
    ap.add_argument("--fps", default="4")
    ap.add_argument("--list", default="", help="sample csv (its length is the number of clips of M1 when --n_main is 0)")
    ap.add_argument("--n_main", type=int, default=0)
    ap.add_argument("--n_sub", type=int, default=200)
    ap.add_argument("--chunk_alt", default="32", help="JAC_CHUNK of the second numeric run of M0 (folder ..._chunk<n>)")
    ap.add_argument("--max_gpu_hours", type=float, default=48.0, help="cap of the whole idea (M0: clip numbers that fit)")
    ap.add_argument("--budget", default="", help="M0: file that keeps the clip numbers that fit (RUN.sh reads it for M1-M3)")
    ap.add_argument("--parts", nargs="*", default=[], help="json files written by the milestone, kept under their file name")
    ap.add_argument("--pytest_log", default="", help="file with the pytest output (smoke)")
    a = ap.parse_args(argv)

    base = os.path.join(a.runs_root, f"T={a.T_main}_fps={a.fps}")
    alt = os.path.join(a.runs_root, f"T={a.T_alt}_fps={a.fps}")
    res = {"milestone": a.milestone, "status": "done" if a.exit_code == 0 else "failed", "exit_code": a.exit_code,
           "finished_utc": utc(), "host": socket.gethostname(), "python": platform.python_version(), "criteria": []}
    C = res["criteria"]
    parts = {os.path.splitext(os.path.basename(p))[0]: read_json(p) for p in a.parts}
    if parts:
        res["parts"] = parts
    if a.milestone != "smoke":
        n_list = len(read_list(a.list)) if a.list and os.path.exists(a.list) else None
        n_main, n_sub = clips(a.n_main, n_list), clips(a.n_sub, n_list)
        res["design"] = {**({"n_main": n_main} if a.milestone in ("M0", "M1") else {}),  # M1 measures n_main clips,
                         **({"n_sub": n_sub} if a.milestone != "M1" else {}),             # M2 and M3 the first n_sub
                         "T_main": a.T_main, "T_alt": a.T_alt, "fps": a.fps}
        every = {os.path.relpath(r, a.runs_root): run_stats(r) for r in monitor.find_runs([a.runs_root])} if a.runs_root else {}
        res["gpu_hours"] = {"all_run_folders": sum(r["gpu_hours"] for r in every.values() if r), "n_run_folders": len(every)}

    if a.milestone == "smoke":
        res["pytest"] = t = pytest_counts(a.pytest_log)
        C.append(crit("smoke", "unit tests: no failure and no error", t and t["failed"] + t["errors"],
                      t and t["failed"] + t["errors"] == 0 and t["passed"] > 0))

    if a.milestone == "M0":
        for name, p in parts.items():
            ref = (p or {}).get("reference")
            if name.startswith("M0_ref_") and ref is not None:
                C.append(crit(name, "this environment against the reference made online: frames and model input equal, "
                                    "embedding within the tolerance",
                              {"device": p.get("device"), **{k: ref.get(k) for k in (
                                  "frames_equal", "input_max_abs_diff", "embedding_max_abs_diff", "tolerance", "error") if k in ref}},
                              bool(ref.get("within")) and bool(ref.get("frames_equal"))))
        for kind in ("made", "clip0"):
            if not any(name.startswith(f"M0_ref_{kind}_") for name in parts):
                C.append({"id": f"M0_ref_{kind}", "criterion": "this environment against the reference made online", "value": None,
                          "pass": None, "note": f"no result: examples/assets/jepa_openvid/ref_{kind}.npz is not here (the comparison is then skipped) "
                                                "or the command failed (log)"})
        cen = parts.get("M0_census")
        if cen:
            ok = cen["n"] - cen["n_missing"] - cen["n_unreadable"]
            C.append(crit("data", "share of the clips of the sample list that are there and decode >= 0.99", {
                "n": cen["n"], "missing": cen["n_missing"], "unreadable": cen["n_unreadable"], "shorter_than_one_window": cen["n_short"],
                "more_than_8_bits": cen["n_ten_bit"], "share": ok / cen["n"] if cen["n"] else None},
                cen["n"] > 0 and ok / cen["n"] >= 0.99))
        res["runs"] = runs = every
        s_main = (run_stats(base) or {}).get("seconds_per_video")
        s_alt = (run_stats(alt) or {}).get("seconds_per_video")
        if s_main and s_alt and n_main and n_sub:
            sm, sa = s_main["mean"], s_alt["mean"]

            def hours(nm, ns):  # M1: nm clips at T_main; M2: 4 variants of ns clips; M3: ns clips at window=start and at T_alt
                h = {"M1": nm * sm / 3600, "M2": 4 * ns * sm / 3600, "M3": ns * (sm + sa) / 3600}
                return {**h, "total": sum(h.values())}
            full = hours(n_main, n_sub)
            res["projected_gpu_hours"] = {"n_main": n_main, "n_sub": n_sub, **full, "seconds_per_video_T_main": sm,
                                          "seconds_per_video_T_alt": sa}
            used = res["gpu_hours"]["all_run_folders"]
            f = max(0.0, min(1.0, MARGIN * (a.max_gpu_hours - used) / full["total"])) if full["total"] > 0 else 1.0
            fit = (n_main, n_sub) if f >= 1.0 else (int(n_main * f), int(n_sub * f))
            res["budget"] = {"cap_gpu_hours": a.max_gpu_hours, "used_gpu_hours": used, "fits": f >= 1.0, "scale": f,
                             "n_main": fit[0], "n_sub": fit[1], "projected_gpu_hours": hours(*fit)["total"], "made_utc": utc()}
        if a.budget:  # the file RUN.sh reads; it stays as it is once the measurement it was made for has started
            beside = os.path.dirname(os.path.abspath(a.budget))
            started = [m for m in ("M1", "M2", "M3") if os.path.exists(os.path.join(beside, f"{m}.json"))]
            old = read_json(a.budget)
            if old and started:
                res["budget"] = {**old, "kept": f"made {old.get('made_utc')}, not changed since {' '.join(started)} started"}
            elif "budget" in res:
                os.makedirs(beside, exist_ok=True)
                write_json(a.budget, strict(res["budget"]))
        res["numeric"] = {"jac_chunk": max_abs_diff(base, f"{base}_chunk{a.chunk_alt}")}
        below = [r["sv_below_eps_max"] for r in runs.values() if r and r["sv_below_eps_max"] is not None]
        C.append(crit("timing", f"seconds and peak VRAM per video measured at T={a.T_main} and T={a.T_alt}",
                      {"T_main": s_main, "T_alt": s_alt}, bool(s_main and s_alt)))
        C.append(crit("eps_floor", "singular values below eps per video <= 1", max(below) if below else None,
                      max(below) <= 1 if below else None))
        bad = sum((r or {}).get("n_nonfinite", 0) for r in runs.values())
        C.append(crit("finite", "no non-finite score", bad if runs else None, bad == 0))
        failed = [c["id"] for c in C if c["id"].startswith(GATE) and c["pass"] is False]
        res["gate"] = {"pass": a.exit_code == 0 and not failed, "failed": failed + ([] if a.exit_code == 0 else ["exit code"])}

    if a.milestone == "M1":
        st = run_stats(base)
        res["run"] = st
        res["analysis"] = {k: read_json(os.path.join(base, "analysis", f"{k}.json")) for k in ("nuisance", "floor")}
        if st:
            n_all = st["n_scored"] + st["n_unreadable"] + st["n_nonfinite"]
            C.append(crit("B1.success_rate", "share of the measured clips with a score >= 0.99",
                          st["n_scored"] / n_all if n_all else None, n_all and st["n_scored"] / n_all >= 0.99))
            C.append(crit("B1.finite", "no non-finite score", st["n_nonfinite"], st["n_nonfinite"] == 0))
            C.append(crit("B1.eps_floor", "singular values below eps per video <= 1", st["sv_below_eps_max"],
                          None if st["sv_below_eps_max"] is None else st["sv_below_eps_max"] <= 1))
            num = max_abs_diff(base, f"{base}_chunk{a.chunk_alt}")
            sd = (st["score"] or {}).get("sd")
            ratio = num["max_abs_diff"] / sd if num and sd else None
            C.append(crit("B2.numeric", "max |score difference| between JAC_CHUNK settings <= 1 % of the SD over clips "
                                        "(the M0 clips measured with both)", ratio, None if ratio is None else ratio <= 0.01))
        nu = res["analysis"]["nuisance"] or {}
        r2 = ((nu.get("cv_r2") or {}).get("pixel") or {}).get("cv_r2")
        rho = (nu.get("spearman") or {}).get("png_bpp")
        C.append(crit("B3.cv_r2_pixel", "5-fold CV R^2 of the rank fit on the pixel statistics < 0.5", r2,
                      None if r2 is None else r2 < 0.5))
        C.append(crit("B3.rho_png_bpp", "|Spearman rho(score, png_bpp)| < 0.7", rho, None if rho is None else abs(rho) < 0.7))

    if a.milestone == "M2":
        res["runs"] = {v: run_stats(f"{base}_tf={v}") for v in VARIANTS}
        res["analysis"] = {"pairs_summary": read_json(os.path.join(base, "analysis", "pairs_summary.json"))}
        tab = {t["variant"]: t for t in (res["analysis"]["pairs_summary"] or {}).get("variants", [])}
        rev, shu, ctl = tab.get("reverse"), tab.get("shuffle"), tab.get("hflip")
        C.append(crit("B4.reverse_share", "reverse: share of clips with delta < 0 >= 0.65 and the 95 % interval above 0.5",
                      rev and {"share": rev["share_neg"], "ci": rev["share_neg_ci"]},
                      rev and rev["share_neg"] >= 0.65 and rev["share_neg_ci"][0] > 0.5))
        C.append(crit("B4.shuffle_share", "shuffle: share of clips with delta < 0 >= 0.8", shu and shu["share_neg"],
                      shu and shu["share_neg"] >= 0.8))
        for name, t in (("reverse", rev), ("shuffle", shu)):
            C.append(crit(f"B4.{name}_over_control", f"{name}: median |delta| above the control's (hflip)",
                          t and ctl and {"median_abs_delta": t["median_abs_delta"], "control": ctl["median_abs_delta"]},
                          t and ctl and t["median_abs_delta"] > ctl["median_abs_delta"]))

    if a.milestone == "M3":
        win = f"{base}_win=start"
        res["runs"] = {"window=start": run_stats(win), f"T={a.T_alt}": run_stats(alt)}
        rel = {}
        try:
            with open(os.path.join(base, "analysis", "reliability.jsonl")) as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        rel[os.path.normpath(r["b"])] = r  # the last line of a comparison is the newest
        except (OSError, json.JSONDecodeError, KeyError):
            pass
        rw, rt = rel.get(os.path.normpath(win)), rel.get(os.path.normpath(alt))
        res["analysis"] = {"reliability_window": rw, "reliability_T": rt}
        C.append(crit("B2.window", "Spearman rho between window center and start >= 0.8", rw and rw["spearman"],
                      rw and rw["spearman"] >= 0.8))
        C.append(crit("B2.T", f"Spearman rho between T={a.T_main} and T={a.T_alt} >= 0.7", rt and rt["spearman"],
                      rt and rt["spearman"] >= 0.7))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_json(a.out, strict(res))
    met = [c["pass"] for c in C]
    print(f"[results] {a.milestone}: status {res['status']} (exit code {a.exit_code}); criteria met {met.count(True)}, "
          f"not met {met.count(False)}, not measured {met.count(None)} -> {a.out}")
    if "gate" in res:
        print(f"[results]   gate for M1-M3: {'pass' if res['gate']['pass'] else 'NOT passed ' + str(res['gate']['failed'])}")
    if "projected_gpu_hours" in res:
        pj = res["projected_gpu_hours"]
        print(f"[results]   GPU hours as measured now: M1 {pj['M1']:.2f} + M2 {pj['M2']:.2f} + M3 {pj['M3']:.2f} = {pj['total']:.2f} "
              f"for n_main {pj['n_main']}, n_sub {pj['n_sub']}")
    if "budget" in res:
        b = res["budget"]

        def g(key, spec):  # a kept file may have been written by hand
            return format(b[key], spec) if isinstance(b.get(key), (int, float)) else "?"
        print(f"[results]   clip numbers for M1-M3: cap {g('cap_gpu_hours', 'g')} GPU hours, used {g('used_gpu_hours', '.2f')} -> "
              + ("fits" if b.get("fits") else f"scaled by {g('scale', '.3f')}") + f": n_main {b.get('n_main')}, n_sub {b.get('n_sub')} "
              f"({g('projected_gpu_hours', '.2f')} h)" + (f"  [{b['kept']}]" if "kept" in b else ""))
    for c in C:
        print(f"[results]   {c['id']}: {'not measured' if c['pass'] is None else 'met' if c['pass'] else 'NOT met'}  "
              f"value {json.dumps(c['value'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
