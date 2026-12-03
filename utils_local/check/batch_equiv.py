"""batch 1 실행과 batch N (또는 shard) 실행의 출력이 같은지 (2026-11-27; shells/offline/exp_add/infer_batch/batch_n_matches_batch1.sh 가 부름).

  python -m utils_local.check.batch_equiv gen   --a <gen out A> --b <gen out B> [--tol 0.05]     latents/*.pt (같은 이름) 최대 |차| / max|A|, list.csv 같음
  python -m utils_local.check.batch_equiv jsonl --a <파일 또는 폴더> --b … --keys score,sv_max [--tol 1e-3]   id 마다 숫자 key 의 상대 차 (폴더면 scores*.jsonl)
  python -m utils_local.check.batch_equiv csv   --a <per_video.csv> --b … --id video --keys sa,pc [--tol 1e-3]
출력: 한 줄 json (n, 최대 차, 넘은 것 예) → --out 에도 (tmp → rename). rc 0 = 모두 tol 안, 1 = 넘음, 2 = 비교할 것이 없거나 목록이 다름.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys


def _rel(a, b):
    d = abs(a - b)
    return d / max(abs(a), abs(b), 1e-12) if d else 0.0


def cmp_gen(a, b):
    import torch
    rows_a = [r for r in csv.DictReader(open(os.path.join(a, "list.csv"), newline=""))]
    want = [os.path.splitext(os.path.basename(r["video"]))[0] + ".pt" for r in rows_a]          # list.csv 의 항목마다 latent 가 있어야
    la, lb = (sorted(os.listdir(os.path.join(x, "latents"))) for x in (a, b))
    miss = [f for f in want if f not in la or f not in lb]
    if not want or miss:
        return {"error": f"list.csv 항목의 latent 가 없음 ({len(miss)}/{len(want)}, 예 {miss[:3]})"}, None
    ids = lambda p: [(r["prompt_id"], r["seed"], r["prompt"], os.path.basename(r["video"])) for r in csv.DictReader(open(os.path.join(p, "list.csv"), newline=""))]
    la_csv, lb_csv = ids(a), ids(b)                                   # 같은 (prompt, seed) 목록 (video 열은 영상 폴더 자리라 다름)
    worst, rows = 0.0, []
    for f in want:
        x, y = (torch.load(os.path.join(d, "latents", f), map_location="cpu").float() for d in (a, b))
        if x.shape != y.shape or not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            return {"error": f"{f}: shape {tuple(x.shape)} vs {tuple(y.shape)} 또는 유한하지 않음"}, None
        r = float((x - y).abs().max() / x.abs().max().clamp_min(1e-12))
        rows.append((f, r)); worst = max(worst, r)
    return {"n": len(want), "max_rel": worst, "list_same": la_csv == lb_csv, "worst": sorted(rows, key=lambda t: -t[1])[:3]}, worst


def _uniq(rows, key, what):
    out = {}
    for r in rows:
        if r.get(key) in out:
            raise SystemExit(f"[batch_equiv] {what}: 같은 id 가 두 번 ({r.get(key)}) → 비교하지 않음")
        out[r.get(key)] = r
    return out


def _jsonl_rows(p):
    from utils_local.common.shard import read_jsonl
    files = sorted(glob.glob(os.path.join(p, "scores*.jsonl"))) if os.path.isdir(p) else [p]
    rows = [r for f in files for r in read_jsonl(f) if "id" in r]
    by = {}
    for r in rows:                                                    # measure: 점수 없는 줄 뒤에 다시 잰 줄이 있을 수 있음 → id 마다 마지막 유효 줄
        if r.get("score", 0) is not None:
            by[r["id"]] = r
    miss = sorted({r["id"] for r in rows} - set(by))
    if miss:
        raise SystemExit(f"[batch_equiv] {p}: 유효한 점수가 없는 id {len(miss)} 개 (예 {miss[:3]})")
    return by


def cmp_rows(ra, rb, keys):
    if not ra or set(ra) != set(rb):
        return {"error": f"id 목록이 다름 ({len(ra)} vs {len(rb)})"}, None
    worst, bad = 0.0, []
    for i in ra:
        for k in keys:
            x, y = ra[i].get(k), rb[i].get(k)
            try:
                x, y = float(x), float(y)
            except (TypeError, ValueError):
                return {"error": f"{i}.{k} 가 숫자가 아님 ({x!r}, {y!r})"}, None
            if not (math.isfinite(x) and math.isfinite(y)):
                return {"error": f"{i}.{k} 가 유한하지 않음"}, None
            r = _rel(x, y); worst = max(worst, r); bad.append((i, k, x, y, r))
    return {"n": len(ra), "keys": keys, "max_rel": worst, "worst": sorted(bad, key=lambda t: -t[4])[:3]}, worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["gen", "jsonl", "csv"]); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--keys", default="score"); ap.add_argument("--id", default="video"); ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    keys = [k for k in a.keys.split(",") if k]
    if a.kind == "gen":
        res, worst = cmp_gen(a.a, a.b); tol = 0.05 if a.tol is None else a.tol
    elif a.kind == "jsonl":
        res, worst = cmp_rows(_jsonl_rows(a.a), _jsonl_rows(a.b), keys); tol = 1e-3 if a.tol is None else a.tol
    else:
        rd = lambda p: _uniq(list(csv.DictReader(open(p, newline=""))), a.id, p)
        res, worst = cmp_rows(rd(a.a), rd(a.b), keys); tol = 1e-3 if a.tol is None else a.tol
    res.update(kind=a.kind, a=a.a, b=a.b, tol=tol)
    rc = 2 if worst is None else (0 if worst <= tol and res.get("list_same", True) else 1)
    res["pass"] = rc == 0
    line = json.dumps(res, ensure_ascii=False)
    print(line, flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out + ".tmp", "w") as f:
            f.write(line + "\n")
        os.replace(a.out + ".tmp", a.out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
