"""The clips of a sample list, taken one by one out of the OpenVid-1M zip files on HF with HTTP range reads (never a whole zip).

  python -m utils_local.jepa_score.openvid_fetch --list datasets/openvid/jepa_sample/sample_seed=0.csv \
      --index datasets/openvid/zip_index.csv --out_dir datasets/openvid/jepa_sample [--n 0] [--workers 4]

Online server only (network, and utils_local/proxy/openvid_zip.py of the same ori folder). The range reads and the size and CRC32
check are that existing code (Remote, read_member), and the index is the one `python -m utils_local.proxy.openvid_fetch index` made
for the pilot clips (basename -> zip, member, offset, sizes, crc; zip_index.csv.json has the parts of each zip). Unlike that proxy
fetch, no clip is judged by the proxy's video rules (24 fps, 480x832, ...) or replaced by another clip: the sample has to stay the
random sample. A clip that cannot be decoded shows up in the census of M0.
  - the clips of the list in its order (column `video`), the first n (0 = all), --workers of them at the same time
  - each clip is written as <out_dir>/<video>.part and renamed after the size and CRC32 check, so a file with the final name is
    complete; the next run skips those (an interrupted download goes on with the same command); files are made read only
  - <log_dir>/fetch_log.csv gets one line per clip and run (status downloaded | present | failed, zip, member, bytes, seconds,
    sha256, error), <log_dir>/fetch_summary.json the counts of the last run. Exit 0 when all n clips are there, 1 otherwise.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import signal
import stat
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

LOG_COLS = ["rank", "video", "status", "zip", "member", "offset", "csize", "usize", "bytes_transferred", "sec", "sha256",
            "error", "finished_utc"]
STOP = threading.Event()
_local = threading.local()


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_list(path, n):
    """[(rank, video)] in the order of the list, the first n (0 = all)."""
    csv.field_size_limit(1 << 30)
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if "video" not in (rd.fieldnames or []):
            raise SystemExit(f"Error: no 'video' column in {path}")
        for i, row in enumerate(rd):
            v = (row.get("video") or "").strip()
            if not v:
                continue
            out.append((str(row.get("rank") or i), v))
            if 0 < n <= len(out):
                break
    return out


def read_index(path, basenames):
    """{basename: index row} for the wanted names only (the full index has about one million rows)."""
    want, out = set(basenames), {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            b = row.get("basename")
            if b in want and b not in out:
                out[b] = row
    return out


def proxy_reader(parts, new_session=None):
    """read(index row) -> (bytes, bytes transferred), with the existing range code utils_local/proxy/openvid_zip.py."""
    from utils_local.proxy import openvid_zip as oz
    if new_session is None:
        import requests
        new_session = requests.Session

    def read(e):
        s = getattr(_local, "session", None)
        if s is None:
            s = _local.session = new_session()   # one session per worker thread (keeps the connections)
        rem = oz.Remote([tuple(x) for x in parts[e["zip"]]], session=s)
        data = oz.read_member(rem, (int(e["offset"]), int(e["csize"]), int(e["method"]), int(e["usize"]), int(e["crc"])))
        return data, rem.bytes

    return read


def present(path, usize):
    try:
        return os.path.getsize(path) == int(usize)
    except (OSError, ValueError):
        return False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_one(rank, video, e, out_dir, read, retries, pause):
    """One clip -> a log row (None when the run was stopped before this clip began). Tries again after pause, 3 * pause, ...
    seconds (an HTTP status other than 206, e.g. 429, raises in the range code)."""
    if STOP.is_set():
        return None
    rec = {"rank": rank, "video": video, "zip": e["zip"], "member": e["member"], "offset": e["offset"], "csize": e["csize"],
           "usize": e["usize"]}
    t0, data, nbytes = time.time(), None, 0
    for k in range(retries + 1):
        try:
            data, nbytes = read(e)
            if len(data) != int(e["usize"]) or (zlib.crc32(data) & 0xFFFFFFFF) != int(e["crc"]):
                raise RuntimeError("size or CRC32 differs from the index")
            break
        except Exception as ex:  # noqa: BLE001  (network, HTTP status, zip data: all end as a failed row)
            data = None
            rec["error"] = f"{type(ex).__name__}: {ex}"[:300]
            if k == retries or STOP.wait(pause * 3 ** k):   # wait() is True when the run is being stopped
                break
    if data is None:
        rec.update(status="failed", sec=round(time.time() - t0, 2), finished_utc=utc())
        return rec
    dst = os.path.join(out_dir, video)
    tmp = dst + ".part"
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    try:
        os.remove(tmp)   # a .part of a run that was stopped (it may be read only already)
    except FileNotFoundError:
        pass
    with open(tmp, "wb") as f:
        f.write(data)
    os.chmod(tmp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.replace(tmp, dst)
    rec.update(status="downloaded", bytes_transferred=nbytes, sec=round(time.time() - t0, 2),
               sha256=hashlib.sha256(data).hexdigest(), error="", finished_utc=utc())
    return rec


def logged_ok(log_path):
    """Videos with a downloaded or present row in an existing log."""
    ok = set()
    if os.path.isfile(log_path):
        with open(log_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("status") in ("downloaded", "present"):
                    ok.add(row.get("video"))
    return ok


def main(argv=None, read=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", required=True, help="sample csv with a 'video' column (00_sample.sh)")
    ap.add_argument("--index", default="datasets/openvid/zip_index.csv", help="zip member index (+ <index>.json with the parts)")
    ap.add_argument("--out_dir", required=True, help="folder for the clips (<out_dir>/<video>)")
    ap.add_argument("--n", type=int, default=0, help="the first n clips of the list (0 = all)")
    ap.add_argument("--workers", type=int, default=4, help="clips downloaded at the same time")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--pause", type=float, default=10.0, help="seconds before the first retry (then x3)")
    ap.add_argument("--log_dir", default="research_log/jepa_openvid/fetch")
    ap.add_argument("--min_free_gib", type=float, default=5.0, help="space to keep free on the disk of out_dir")
    a = ap.parse_args(argv)
    STOP.clear()

    items = read_list(a.list, a.n)
    idx = read_index(a.index, [os.path.basename(v) for _, v in items])
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.log_dir, exist_ok=True)
    log_path = os.path.join(a.log_dir, "fetch_log.csv")
    done_before = logged_ok(log_path)
    new_log = not os.path.isfile(log_path) or os.path.getsize(log_path) == 0
    logf = open(log_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(logf, fieldnames=LOG_COLS, extrasaction="ignore")
    if new_log:
        w.writeheader()

    def write(rec):
        w.writerow(rec)
        logf.flush()

    t0 = time.time()
    todo, n_present, failed, missing_index = [], 0, [], []
    for rank, v in items:
        e = idx.get(os.path.basename(v))
        if e is None:
            missing_index.append(v)
            write({"rank": rank, "video": v, "status": "failed", "error": "not in the zip index", "finished_utc": utc()})
            continue
        dst = os.path.join(a.out_dir, v)
        if present(dst, e["usize"]):
            n_present += 1
            if v not in done_before:   # there, but not in the log (e.g. copied in): note it with its sha256
                write({"rank": rank, "video": v, "status": "present", "zip": e["zip"], "member": e["member"], "offset": e["offset"],
                       "csize": e["csize"], "usize": e["usize"], "sha256": sha256_file(dst), "error": "", "finished_utc": utc()})
            continue
        todo.append((rank, v, e))
    need = sum(int(e["usize"]) for _, _, e in todo)
    free = shutil.disk_usage(a.out_dir).free
    print(f"[fetch] list {len(items)} clips: there {n_present}, to download {len(todo)} ({need / 1e9:.2f} GB, disk free "
          f"{free / 1e9:.1f} GB), not in the index {len(missing_index)}; workers {a.workers}", flush=True)
    if todo and free - need < a.min_free_gib * 2 ** 30:
        logf.close()
        print(f"[fetch] Error: not enough disk space ({free / 1e9:.1f} GB free, {need / 1e9:.2f} GB needed, "
              f"--min_free_gib {a.min_free_gib})", file=sys.stderr)
        return 1

    if todo and read is None:
        read = proxy_reader(json.load(open(a.index + ".json"))["parts"])
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}

    def stop(signum, frame):   # finish the clips being downloaded, start no new one
        STOP.set()
        raise KeyboardInterrupt

    for s in old:
        signal.signal(s, stop)
    got = nbytes = 0
    stopped = False
    logged = set()

    def note(fut):
        nonlocal got, nbytes
        logged.add(fut)
        rec = fut.result()
        if rec is None:
            return
        write(rec)
        if rec["status"] == "downloaded":
            got += 1
            nbytes += int(rec.get("bytes_transferred") or 0)
        else:
            failed.append(rec["video"])
        print(f"[fetch] {len(logged)}/{len(todo)}  {rec['video']}  {rec['status']}  {int(rec['usize']) / 1e6:.1f} MB  {rec['sec']} s"
              + (f"  {rec['error']}" if rec.get("error") else ""), flush=True)

    ex = ThreadPoolExecutor(max_workers=max(1, a.workers))
    futs = []
    try:
        futs = [ex.submit(fetch_one, rank, v, e, a.out_dir, read, a.retries, a.pause) for rank, v, e in todo]
        for fut in as_completed(futs):
            note(fut)
    except KeyboardInterrupt:
        stopped = True
        STOP.set()
        print("[fetch] stopping: the clips being downloaded are finished, the rest is left for the next run", flush=True)
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        for s, h in old.items():
            signal.signal(s, h)
        for fut in futs:   # what finished while stopping is logged too
            if fut not in logged and fut.done() and not fut.cancelled():
                note(fut)
    logf.close()
    there = sum(1 for _, v in items if v not in missing_index and present(os.path.join(a.out_dir, v), idx[os.path.basename(v)]["usize"]))
    summ = {"list": a.list, "out_dir": a.out_dir, "n_requested": len(items), "n_there": there, "downloaded_now": got,
            "failed_now": failed, "not_in_index": missing_index, "bytes_transferred_now": nbytes,
            "sec": round(time.time() - t0, 1), "stopped": stopped, "finished_utc": utc()}
    with open(os.path.join(a.log_dir, "fetch_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(f"[fetch] {there}/{len(items)} clips there (downloaded now {got}, {nbytes / 1e9:.2f} GB in {summ['sec']} s; failed "
          f"{len(failed)}, not in the index {len(missing_index)}{', stopped' if stopped else ''}) -> {a.out_dir}", flush=True)
    if there < len(items):
        print("[fetch] not complete: run the same command again (clips that are there are skipped)", flush=True)
    return 0 if there == len(items) else (130 if stopped else 1)


if __name__ == "__main__":
    sys.exit(main())
