"""Measure JEPA-SCORE (V-JEPA 2) of every video of a list, in batches, resumable.

  python -m utils_local.jepa_score.measure --data_root datasets/openvid/pilot_clips \
      --model_key ckpt/original_ckpt/vjepa2-vitl-fpc64-256 --out <out_dir> --T 16 --fps 4

Files in <out> (with --num_shards n > 1 every shard writes its own set, "_s{k}of{n}" added to the names):
  scores.jsonl   one line per video: id, score, n_clipped, sv_max, sv_min, emb_norm, frames (native indices in the
                 order the model got them), native_fps, transform, png_bpp, frame_diff, grad_mag, luma, ...
  timing.csv     one row per video: total_s (seconds for that video) and peak_vram_mib (peak GPU memory), stage times
  sv/<id>.npy    the K singular values of that video (float32)
  emb/<id>.npy   the mean token embedding of that video (float32 [K])
  progress.json  status (running / paused / stopped / completed / failed), done / total, mean seconds per video, ETA
  args.json      arguments and library versions of the last run
  condition.json what defines the measured value (model, T, fps, stride, window, transform, transform_seed, eps,
                 preprocess = how frames become RGB and how they are resized), written by the first run of the
                 folder; a later run under another condition stops instead of mixing scores. A folder without
                 "preprocess" was measured before v1.2: PyAV's default colours and the transformers video
                 processor, which both depend on the machine's library versions and CPU
  source.json    what the ids point at: data_root and model_key (relative to ROOT when inside it) and a fingerprint of the
                 checkpoint (sha256 of the config files and of the whole weights file). Kept apart from condition.json, whose
                 keys other code compares as a whole. A later run with another data_root, checkpoint path or checkpoint
                 content stops (exit 2). A folder written before it (2026-11-17) gets one on its next run, after its
                 args*.json is checked for the same data_root and model_key (the old checkpoint content cannot be checked).
Rerunning the same command skips the ids that already have a finite score in scores*.jsonl (an interrupted last line
is ignored; a "score": null line, from an unreadable video or a non-finite score, does not count as done and is tried again).
Exit code: 0 = all done (every id of this shard has a finite score), 3 = incomplete (the run went through the list but
some ids have no finite score: unreadable video or non-finite score; progress.json "missing" lists them, the same command
tries them again), 75 = paused (another GPU job appeared or RAM is short; run again later), 2 = refused (another
condition or source in this folder, or two ids that would share a sv/ emb/ file), else error (stopped = Ctrl-C or kill;
the videos already written stay, the same command goes on).
A list that names an id twice is measured once (first place kept).
"""
import argparse
import csv
import fcntl
import gc
import glob
import hashlib
import json
import math
import os
import platform
import signal
import socket
import sys
import time

import numpy as np
import torch

from utils_local.check import gpu_guard
from . import videos
from . import vjepa2_score as V

PAUSED = 75
INCOMPLETE = 3
TIMING_COLS = ["id", "total_s", "peak_vram_mib", "peak_vram_reserved_mib", "decode_s", "preprocess_s",
               "jacobian_s", "svd_s", "T", "n_tokens", "height", "width", "batch_size", "jac_chunk", "svd",
               "device", "gpu", "finished_utc"]


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                r["id"]
                rows.append(r)
            except (json.JSONDecodeError, KeyError, TypeError):  # partial last line from an interrupted run
                pass
    return rows


def is_finite_score(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def read_done(out_dir):
    """ids already measured with a finite score by any shard of this output folder ("score": null = not done)."""
    done = set()
    for p in glob.glob(os.path.join(out_dir, "scores*.jsonl")):
        done.update(r["id"] for r in read_jsonl(p) if is_finite_score(r.get("score")))
    return done


def end_with_newline(path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            tail = f.read(1)
        if tail != b"\n":  # interrupted mid-line: close that line before appending
            with open(path, "a") as f:
                f.write("\n")


def read_list(path, col="video"):
    with open(path, newline="") as f:
        return [row[col] for row in csv.DictReader(f)]


def mem_available_gib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1 << 20)
    except OSError:
        pass
    return None


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def sv_name(item_id):
    return item_id.replace(os.sep, "__").replace("/", "__") + ".npy"


def sv_collisions(ids):
    """{file name: [ids]} for ids that sv_name maps to one file (e.g. "a/b.mp4" and "a__b.mp4")."""
    by = {}
    for i in ids:
        by.setdefault(sv_name(i), []).append(i)
    return {k: v for k, v in by.items() if len(v) > 1}


def rel(path):
    """ROOT (the working directory) relative when inside it, else absolute (not tied to the folder name ori_vd_jepa_<N>)."""
    ap_ = os.path.abspath(path)
    r = os.path.relpath(ap_)
    return ap_ if r.startswith("..") else r


def file_sha(path, block=1 << 24):
    """sha256 of the whole file (first 16 hex). The ViT-L weights (1.3 GB) take about 3.5 s; a hash of only the ends
    would miss a change in the middle layers (2026-11-17 Codex r2)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()[:16]


def create_json_once(path, obj):
    """Write path only if it does not exist, atomically: a complete temp file is hard-linked into place (an interrupted
    write never leaves a half json there). -> True = written here, False = it was already there."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    except OSError:  # a file system without hard links: exclusive create (not atomic against a kill mid-write)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=1)
        return True
    finally:
        os.unlink(tmp)


def read_json_retry(path):
    for _ in range(20):  # an older writer (before create_json_once) may be writing it right now
        try:
            with open(path) as f:
                return json.load(f)
        except json.JSONDecodeError:
            time.sleep(0.1)
    raise SystemExit(f"Error: cannot read {path}")


def model_fingerprint(model_key):
    out = {}
    for fn in ("config.json", "video_preprocessor_config.json", "model.safetensors"):
        p = os.path.join(model_key, fn)
        out[fn] = file_sha(p) if os.path.isfile(p) else "missing"
    return out


def source_of(args):
    return {"data_root": rel(args.data_root), "model_key": rel(args.model_key), "model_fingerprint": model_fingerprint(args.model_key)}


def same_path(x, y):
    return bool(x) and bool(y) and os.path.realpath(x) == os.path.realpath(y)


def check_source(args):
    """One output folder = one data_root and one checkpoint (source.json). Returns the differing keys ({} = same).
    Call before this run writes its args*.json: a folder without source.json (written before 2026-11-17) is checked
    against the data_root / model_key of its earlier runs' args*.json, then gets its source.json."""
    src = source_of(args)
    path = os.path.join(args.out, "source.json")
    if not os.path.exists(path):
        diff = {}
        for ap_ in sorted(glob.glob(os.path.join(args.out, "args*.json"))):
            try:
                old = json.load(open(ap_))
            except (OSError, json.JSONDecodeError):
                continue
            for k in ("data_root", "model_key"):
                if old.get(k) and not same_path(old[k], getattr(args, k)):
                    diff[k] = (old[k], src[k])
        if diff:
            return diff
        if create_json_once(path, src):
            return {}
        # else another shard wrote it just now: compare with that one
    old = read_json_retry(path)
    return {k: (old.get(k), v) for k, v in src.items() if old.get(k) != v}


COND_KEYS = ("T", "fps", "stride", "window", "transform", "transform_seed", "eps")


def condition_of(args):
    """condition.json of a run with these arguments (what defines the measured value)."""
    c = {"model": os.path.basename(os.path.normpath(args.model_key)), **{k: getattr(args, k) for k in COND_KEYS},
         "preprocess": f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}"}
    return dict(c, train_T=args.train_T) if getattr(args, "train_T", 0) else c       # 기본값이면 옛 condition.json 과 같음


def check_condition(args):
    """One output folder = one measurement condition. The first process of the folder writes condition.json;
    every later one (resume, other shards) must match it. Returns the differing keys ({} = same)."""
    cond = condition_of(args)
    path = os.path.join(args.out, "condition.json")
    if create_json_once(path, cond):
        return {}
    old = read_json_retry(path)
    norm = lambda d, k: d.get(k, 0) if k == "train_T" else d.get(k)      # train_T 가 없는 옛 condition = 0
    return {k: (old.get(k), cond.get(k)) for k in set(old) | set(cond) if norm(old, k) != norm(cond, k)}


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder of video files")
    ap.add_argument("--list", default="", help="csv with a 'video' column (paths under data_root), measured in file order; "
                                               "empty = every video under data_root (sorted)")
    ap.add_argument("--model_key", required=True, help="local V-JEPA 2 checkpoint dir (HF format)")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--T", type=int, default=16, help="frames per clip (even; V-JEPA 2 pretraining main phase: 16)")
    ap.add_argument("--fps", type=float, default=4.0, help="sampling rate (V-JEPA 2 pretraining: 4)")
    ap.add_argument("--stride", type=int, default=0, help="> 0: fixed native-frame stride instead of --fps")
    ap.add_argument("--window", default="center", choices=["center", "start"], help="where the clip window sits in the video")
    ap.add_argument("--transform", default="none", choices=list(videos.TRANSFORMS),
                    help="change applied to the sampled frames: reverse / shuffle (time order), freeze (middle frame only), "
                         "hflip (mirror, control)")
    ap.add_argument("--transform_seed", type=int, default=0, help="seed of the shuffle order (with the video name)")
    ap.add_argument("--batch_size", type=int, default=1, help="videos per Jacobian batch (timing is per video only when 1)")
    ap.add_argument("--jac_chunk", type=int, default=8, help="output dims per vectorized backward (halved on GPU out-of-memory; 0 = one per backward)")
    ap.add_argument("--svd", default="auto", choices=["auto", "direct", "gram"],
                    help="direct = svdvals(J) in float32; gram = sqrt(eigvalsh(J J^T)) in float64; auto = direct up to 4 GiB of J")
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--limit", type=int, default=0, help="first n videos of the list (0 = all)")
    ap.add_argument("--train_T", type=int, default=0, help="> 0: CogVideoX 학습 frame (T 장, VideoREPA 공식 규칙) 안에서 --stride·--window 로 고름 (--fps 는 안 씀)")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1, help="split the list over processes / GPUs (item i goes to shard i %% n)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--yield_gpu", type=int, default=0, help="1 = stop with exit code 75 between videos when another compute process is on the GPU")
    ap.add_argument("--min_free_ram_gib", type=float, default=4.0, help="pause (75) when holding J on the CPU would leave less free RAM than this (0 = off)")
    ap.add_argument("--save_sv", type=int, default=1, help="1 = save the singular values of every video to <out>/sv/")
    ap.add_argument("--save_emb", type=int, default=1, help="1 = save the mean token embedding of every video to <out>/emb/")
    args = ap.parse_args(argv)
    if args.T != 1 and args.T % 2:
        ap.error("--T must be even (tubelet size 2) or 1")
    if not 0 <= args.shard_id < args.num_shards:
        ap.error("--shard_id must be in [0, num_shards)")
    return args


def run_lock(path):
    """Hold an exclusive lock on this output and shard until the process ends; None when another run holds it."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def main(argv=None):
    held = []  # the run lock, released when the run returns (the OS releases it on a kill)
    try:
        return run(argv, held)
    finally:
        for fd in held:
            os.close(fd)


def run(argv, held):
    args = parse(argv)
    if not os.path.isdir(args.data_root):  # a wrong path would else give an empty list and "completed"
        print(f"Error: --data_root {args.data_root} is not a folder", flush=True)
        return 2
    os.makedirs(args.out, exist_ok=True)
    diff = check_condition(args)
    if diff:
        print(f"Error: {args.out} holds scores of another condition (there, here): {diff}. Use another --out.", flush=True)
        return 2
    diff = check_source(args)
    if diff:
        print(f"Error: {args.out} holds scores of another data_root / checkpoint (there, here): {diff}. Use another --out.",
              flush=True)
        return 2
    sfx = f"_s{args.shard_id}of{args.num_shards}" if args.num_shards > 1 else ""
    lock_fd = run_lock(os.path.join(args.out, f".measure{sfx}.lock"))
    if lock_fd is None:
        print(f"Error: another run is measuring {args.out} (shard {args.shard_id}/{args.num_shards}). Wait for it to end.", flush=True)
        return 2
    held.append(lock_fd)
    score_path = os.path.join(args.out, f"scores{sfx}.jsonl")
    timing_path = os.path.join(args.out, f"timing{sfx}.csv")
    progress_path = os.path.join(args.out, f"progress{sfx}.json")
    write_json(os.path.join(args.out, f"args{sfx}.json"),
               {**vars(args), "python": platform.python_version(), "torch": torch.__version__,
                "cpu_capability": torch.backends.cpu.get_cpu_capability(), "host": socket.gethostname(),
                "started_utc": utc()})

    names = read_list(args.list) if args.list else videos.list_videos(args.data_root)
    if not names:
        print(f"Error: no video to measure ({'empty list ' + args.list if args.list else 'no video under ' + args.data_root})",
              flush=True)
        return 2
    n_listed = len(names)
    names = list(dict.fromkeys(names))  # an id named twice is measured once (its first place)
    if len(names) < n_listed:
        print(f"[measure] the list names {n_listed - len(names)} id(s) more than once: each is measured once", flush=True)
    if args.limit:
        names = names[:args.limit]
    mine = [n for i, n in enumerate(names) if i % args.num_shards == args.shard_id]
    done = read_done(args.out)
    clash = sv_collisions(set(names) | done)
    if clash:
        print(f"Error: these ids would share one sv/ emb/ file: {dict(list(clash.items())[:5])}. Rename the files.", flush=True)
        return 2
    todo = [n for n in mine if n not in done]
    n_before = len(mine) - len(todo)
    print(f"[measure] {n_before} done, {len(todo)} to do -> {score_path}", flush=True)

    state = {"status": "running", "run": os.path.abspath(args.out), "pid": os.getpid(), "host": socket.gethostname(),
             "started_utc": utc(), "updated_utc": utc(), "total": len(mine), "done": n_before, "done_this_run": 0,
             "mean_s": None, "eta_min": None, "last_id": None, "last_score": None, "n_nonfinite": 0, "n_error": 0,
             "T": args.T, "transform": args.transform, "batch_size": args.batch_size, "jac_chunk": args.jac_chunk,
             "message": ""}

    def progress(**kw):
        state.update(kw, updated_utc=utc())
        write_json(progress_path, state)

    def finish(t_run=None, n_run=0):
        """completed when every id of this shard has a finite score, else incomplete (exit 3)."""
        have = read_done(args.out)
        missing = [n for n in mine if n not in have]
        state["done"] = len(mine) - len(missing)
        if missing:
            msg = f"{len(missing)} of {len(mine)} ids have no finite score (unreadable or non-finite; run again to retry)"
            print(f"[measure] incomplete: {msg}: {missing[:5]}", flush=True)
            progress(status="incomplete", eta_min=0.0, missing=missing[:50], message=msg)
            return INCOMPLETE
        progress(status="completed", eta_min=0.0, missing=[])
        if t_run is not None:
            print(f"[Done] {score_path}  ({n_run} measured in this run, {(time.time() - t_run) / 60:.1f} min)", flush=True)
        return 0

    if not todo:
        return finish()

    def stop(code, status, message):
        print(f"[measure] {status}: {message}", flush=True)
        progress(status=status, message=message)
        return code

    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and args.yield_gpu:
        others = gpu_guard.other_compute_pids()
        if others:
            return stop(PAUSED, "paused", f"another compute process is on the GPU (pid {others})")
    progress()

    def on_term(signum, frame):  # kill <pid>: leave through the handlers below so progress.json says "stopped"
        raise SystemExit(128 + signum)
    old_term = signal.signal(signal.SIGTERM, on_term)

    try:
        model = V.load_vjepa2(args.model_key, device)
        processor = V.load_processor(args.model_key)
        cfg = model.config
        n_tok = max(1, args.T // cfg.tubelet_size) * (cfg.crop_size // cfg.patch_size) ** 2
        gpu_name = torch.cuda.get_device_name(device) if cuda else "cpu"
        print(f"[measure] model {args.model_key} crop {cfg.crop_size} K {cfg.hidden_size} T {args.T} tokens {n_tok} "
              f"fps {args.fps} stride {args.stride} window {args.window} transform {args.transform} device {gpu_name}",
              flush=True)

        end_with_newline(score_path)
        end_with_newline(timing_path)
        new_timing = not os.path.exists(timing_path) or os.path.getsize(timing_path) == 0
        for sub, on in (("sv", args.save_sv), ("emb", args.save_emb)):
            if on:
                os.makedirs(os.path.join(args.out, sub), exist_ok=True)
        chunk = args.jac_chunk
        t_run = time.time()
        n_run = n_fin = 0
        with open(score_path, "a") as fs, open(timing_path, "a", newline="") as ft:
            tw = csv.DictWriter(ft, fieldnames=TIMING_COLS)
            if new_timing:
                tw.writeheader()
                ft.flush()
            for s in range(0, len(todo), args.batch_size):
                if cuda and args.yield_gpu and s > 0:
                    others = gpu_guard.other_compute_pids()
                    if others:
                        return stop(PAUSED, "paused", f"another compute process is on the GPU (pid {others})")
                ids, clips, metas, bad = [], [], [], []
                for name in todo[s:s + args.batch_size]:
                    t0 = time.perf_counter()
                    try:
                        frames, meta = videos.read_clip(os.path.join(args.data_root, name), args.T, args.fps,
                                                        args.stride, args.window, train_T=args.train_T)
                        frames, order = videos.apply_transform(frames, args.transform, f"{args.transform_seed}:{name}")
                        meta["frames"] = [meta["frames"][i] for i in order]
                        t1 = time.perf_counter()
                        x1 = V.preprocess(processor, frames)
                        meta.update(decode_s=t1 - t0, preprocess_s=time.perf_counter() - t1)
                        meta["stats"] = videos.low_level_stats(V.unnormalize(processor, x1))  # not in the timing
                    except Exception as e:  # unreadable video: record it and go on
                        bad.append({"id": name, "score": None, "error": f"{type(e).__name__}: {e}"[:300]})
                        continue
                    ids.append(name)
                    clips.append(x1)
                    metas.append(meta)
                for rec in bad:
                    print(f"[measure] cannot read {rec['id']}: {rec['error']}", flush=True)
                    fs.write(json.dumps(rec) + "\n")
                fs.flush()
                state["n_error"] += len(bad)
                if not ids:
                    progress()
                    continue
                x = torch.stack(clips).to(device)  # [B, T, 3, H, W]
                del clips
                need = V.jacobian_bytes(model, x)
                if cuda and need > V.BIG_J_BYTES and args.min_free_ram_gib > 0:  # J of this batch will sit in RAM
                    free = mem_available_gib()
                    if free is not None and free - need / (1 << 30) < args.min_free_ram_gib:
                        return stop(PAUSED, "paused", f"RAM: J needs {need / (1 << 30):.1f} GiB, MemAvailable {free:.1f} GiB "
                                                      f"(keeps {args.min_free_ram_gib} GiB free)")
                while True:
                    oom = False
                    tm = {}
                    if cuda:
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.perf_counter()
                    try:
                        score, sv = V.jepa_score(model, x, chunk=chunk, eps=args.eps, svd=args.svd, info=tm)
                    except torch.cuda.OutOfMemoryError:
                        oom = True
                    if not oom:
                        break
                    gc.collect()
                    torch.cuda.empty_cache()
                    if args.yield_gpu:  # out of memory while another job is on the GPU: that job comes first, no retry
                        others = gpu_guard.other_compute_pids()
                        if others:
                            return stop(PAUSED, "paused", f"another compute process is on the GPU (pid {others})")
                    if chunk <= 1:
                        return stop(1, "failed", f"CUDA out of memory at jac_chunk={chunk} (T={args.T}, batch {len(ids)})")
                    chunk = max(1, chunk // 2)
                    print(f"[measure] CUDA out of memory -> retry with jac_chunk={chunk}", flush=True)
                compute_s = time.perf_counter() - t0
                peak = torch.cuda.max_memory_allocated(device) / (1 << 20) if cuda else 0.0
                peak_res = torch.cuda.max_memory_reserved(device) / (1 << 20) if cuda else 0.0
                score = score.double().cpu().numpy()
                sv = sv.float().cpu().numpy()
                emb = tm["embedding"].numpy()
                now = utc()
                for k, name in enumerate(ids):
                    m = metas[k]
                    val = float(score[k])
                    finite = math.isfinite(val)
                    state["n_nonfinite"] += 0 if finite else 1
                    for sub, on, arr in (("sv", args.save_sv, sv[k]), ("emb", args.save_emb, emb[k])):
                        if on:
                            p = os.path.join(args.out, sub, sv_name(name))
                            with open(f"{p}.{os.getpid()}.tmp", "wb") as f:
                                np.save(f, arr)
                            os.replace(f"{p}.{os.getpid()}.tmp", p)
                    total_s = m["decode_s"] + m["preprocess_s"] + compute_s / len(ids)
                    tw.writerow({"id": name, "total_s": f"{total_s:.3f}", "peak_vram_mib": f"{peak:.0f}",
                                 "peak_vram_reserved_mib": f"{peak_res:.0f}", "decode_s": f"{m['decode_s']:.3f}",
                                 "preprocess_s": f"{m['preprocess_s']:.3f}",
                                 "jacobian_s": f"{tm['jacobian_s'] / len(ids):.3f}", "svd_s": f"{tm['svd_s'] / len(ids):.3f}",
                                 "T": args.T, "n_tokens": n_tok, "height": m["height"], "width": m["width"],
                                 "batch_size": len(ids), "jac_chunk": chunk, "svd": tm["svd"], "device": str(device),
                                 "gpu": gpu_name, "finished_utc": now})
                    ft.flush()
                    fs.write(json.dumps({"id": name, "score": val if finite else None,
                                         "n_clipped": int((sv[k] < args.eps).sum()), "sv_max": float(sv[k].max()),
                                         "sv_min": float(sv[k].min()), "emb_norm": float(np.linalg.norm(emb[k])),
                                         "frames": m["frames"], "native_fps": m["native_fps"],
                                         "n_frames": m["n_frames"], "fstp": m["fstp"], "short": m["short"],
                                         "eof_filled": m["eof_filled"], "transform": args.transform, **m["stats"]}) + "\n")
                    fs.flush()
                    os.fsync(fs.fileno())
                    n_run += 1
                    n_fin += 1 if finite else 0
                    print(f"[measure] {state['done'] + n_fin}/{len(mine)}  {name}  score {val:.3f}  {total_s:.1f} s  "
                          f"peak {peak:.0f} MiB  chunk {chunk}", flush=True)
                del x, score, sv, emb
                mean_s = (time.time() - t_run) / n_run
                state["done"] += n_fin  # done = ids with a finite score (as read_done counts them)
                n_fin = 0
                left = len(todo) - s - len(ids) - len(bad)
                progress(done_this_run=n_run, mean_s=round(mean_s, 2),
                         eta_min=round(max(0, left) * mean_s / 60, 1), last_id=ids[-1], last_score=float(val) if finite else None,
                         jac_chunk=chunk)
        return finish(t_run, n_run)
    except (KeyboardInterrupt, SystemExit) as e:  # Ctrl-C / kill: the finished videos are kept, run again to go on
        progress(status="stopped", message=f"{type(e).__name__} {e}".strip())
        raise
    except BaseException as e:
        progress(status="failed", message=f"{type(e).__name__}: {e}"[:300])
        raise
    finally:
        signal.signal(signal.SIGTERM, old_term)


if __name__ == "__main__":
    sys.exit(main())
