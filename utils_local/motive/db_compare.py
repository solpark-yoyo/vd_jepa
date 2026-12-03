"""[motive] 고른 학습 DB 끼리 비교 (CPU): arm 의 selected.csv 들이 얼마나 겹치고 어떤 clip 을 골랐는지.

  python -m utils_local.motive.db_compare --sel motive=<…/selection/selected.csv> --sel voe_surprise=<…> [--sel …] \
      --pool_list <lists/pool_valid.csv> --csv <OpenVid csv> [--flow_dir <flow/<mode>>] [--n_boot 10000] [--seed 0] --out_dir <_data/…/record/db_compare/<…>>
출력 (<out_dir>, tmp → rename):
  db_compare.json  jaccard (모든 arm 쌍: |A∩B| / |A∪B|, 교집합 수), arm 마다 (그리고 pool 전체) n · flow 크기 평균 (<flow_dir>/<id>.npz 의 mag_mean;
                   flow.py) · OpenVid 'motion score' · 'aesthetic score' 평균 + bootstrap 95% CI (clip 재표집, arm_eval.boot).
  db_compare.md    같은 내용 표.
selected.csv 의 id 는 모두 pool_list 에 있어야 함 (아니면 멈춤). pool 의 video 열 (lists.py 가 OpenVid csv 의 video 값을 그대로 적은 것) 을
  **전체 상대 경로 그대로** OpenVid csv 의 video 와 대조 (basename 으로 줄이지 않음: 하위 폴더 영상이 다른 줄에 붙지 않게, Codex r2).
  같은 video 가 여러 줄이면 아래 행 고르기 규칙. 없는 clip 은 n_missing 에 셈.
  행 고르기 규칙은 lists.iter_rows 하나를 같이 씀: 같은 video 의 여러 줄 중 **조건 (video_root 에 파일 있음·seconds ≥ min_seconds) 을 통과한 첫 줄**
  (video_root·min_seconds 는 pool_list 옆 lists.json 의 args, 또는 --video_root·--min_seconds).
진행: OpenVid csv 읽기·arm 마다 계산에 tqdm (common.progress.pbar). 이어 하기: db_compare.md 를 먼저 쓰고, 그 sha256 과 fingerprint (입력 파일
  sha256 — selected·pool·OpenVid csv — + flow mag_mean 값 + n_boot·seed + 행 고르기 인자) 를 넣은 db_compare.json 을 마지막에 씀 (완료 표시).
  둘 다 같으면 다시 계산하지 않음 (다르면 새로 계산해 덮어씀: 파생 결과라 안전). 출력은 ROOT/workdir 아래만 (Codex r4).
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import sys

import numpy as np

from utils_local.phyco.arm_eval import boot

csv.field_size_limit(1 << 30)
SCORES = (("motion_score", "motion score"), ("aesthetic_score", "aesthetic score"))


def read_ids(path, what):
    if not os.path.isfile(path):
        raise SystemExit(f"[db_compare] {what}: 파일 없음 ({path})")
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if rows and "id" not in rows[0]:
        raise SystemExit(f"[db_compare] {what}: id 열 없음 ({path})")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"[db_compare] {what}: id 가 겹침 ({path})")
    return ids, rows


def sha_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_openvid(path, videos, video_root, min_seconds):
    """videos (OpenVid csv 의 video 값 그대로, 상대 경로) 의 motion·aesthetic score. 행 고르기 = lists.iter_rows (파일 있음·seconds ≥ min_seconds 를
    통과한 첫 행; lists 가 목록을 만들 때와 같은 행, Codex r3)."""
    from utils_local.common.progress import pbar
    from utils_local.motive.lists import iter_rows
    out = {}
    with pbar(desc="[db_compare] OpenVid csv", unit="row") as bar:
        tick = lambda k: bar.update(10000) if k and k % 10000 == 0 else None
        for r in iter_rows(path, video_root, min_seconds, on_row=tick):
            v = r.get("video", "")
            if v in videos and v not in out:
                vals = {}
                for k, col in SCORES:
                    try:
                        x = float(r[col])
                    except (KeyError, ValueError, TypeError):
                        x = float("nan")
                    vals[k] = x if math.isfinite(x) else None
                out[v] = vals
    return out


def flow_mag(flow_dir, i):
    p = os.path.join(flow_dir, f"{i}.npz")
    if not os.path.isfile(p):
        return None
    with np.load(p) as z:
        x = float(z["mag_mean"])
    return x if math.isfinite(x) else None


def stats(vals, n_boot, seed):
    v = [x for x in vals if x is not None]
    return {"mean": float(np.mean(v)) if v else None, "ci95": boot(v, n_boot, seed), "n": len(v), "n_missing": len(vals) - len(v)}


def lists_args(pool_list, video_root, min_seconds):
    """video_root·min_seconds: 인자로 주지 않으면 pool_list 옆 lists.json 의 args (lists 가 쓴 값)."""
    lj = os.path.join(os.path.dirname(os.path.abspath(pool_list)), "lists.json")
    L = (json.load(open(lj, encoding="utf-8")).get("args") or {}) if os.path.isfile(lj) else {}
    vr = video_root or L.get("video_root"); ms = min_seconds if min_seconds is not None else L.get("min_seconds")
    if not vr or ms is None:
        raise SystemExit(f"[db_compare] video_root·min_seconds 를 알 수 없음 ({lj} 없음) → --video_root·--min_seconds 를 줌")
    return vr, float(ms)


def build(sels, pool_list, csv_path, flow_dir, n_boot, seed, video_root=None, min_seconds=None):
    pool_ids, pool_rows = read_ids(pool_list, "pool")
    video = {r["id"]: r.get("video", "") for r in pool_rows}
    sets = {}
    for name, p in sels.items():
        ids, _ = read_ids(p, name)
        bad = [i for i in ids if i not in video]
        if bad:
            raise SystemExit(f"[db_compare] {name}: pool 에 없는 id {len(bad)} (예 {bad[:3]})")
        sets[name] = ids
    ov = read_openvid(csv_path, set(video.values()), *lists_args(pool_list, video_root, min_seconds))
    groups = dict(sets, pool=pool_ids)
    res = {"pool_list": os.path.abspath(pool_list), "csv": os.path.abspath(csv_path), "flow_dir": os.path.abspath(flow_dir) if flow_dir else None,
           "n_boot": n_boot, "seed": seed, "arms": {}, "jaccard": {}}
    from utils_local.common.progress import pbar
    mags = {i: flow_mag(flow_dir, i) for i in pool_ids} if flow_dir else {}
    for name, ids in pbar(list(groups.items()), desc="[db_compare] arm", unit="arm"):
        row = {"n": len(ids)}
        if flow_dir:
            row["flow_mag_mean"] = stats([mags[i] for i in ids], n_boot, seed)
        for k, _ in SCORES:
            row[k] = stats([ov.get(video[i], {}).get(k) for i in ids], n_boot, seed)
        res["arms"][name] = row
    for a, b in itertools.combinations(sets, 2):
        A, B = set(sets[a]), set(sets[b])
        res["jaccard"][f"{a}|{b}"] = {"jaccard": len(A & B) / len(A | B) if A | B else None, "inter": len(A & B), "n_a": len(A), "n_b": len(B)}
    return res


def to_md(res):
    f = lambda s: "—" if s["mean"] is None else f"{s['mean']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]" + (f" (없음 {s['n_missing']})" if s["n_missing"] else "")
    cols = (["flow_mag_mean"] if res["flow_dir"] else []) + [k for k, _ in SCORES]
    head = {"flow_mag_mean": "flow 크기 평균 (mag_mean)", "motion_score": "OpenVid motion score", "aesthetic_score": "OpenVid aesthetic score"}
    lines = ["| DB | n | " + " | ".join(head[c] for c in cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for name, r in res["arms"].items():
        lines.append(f"| {name} | {r['n']} | " + " | ".join(f(r[c]) for c in cols) + " |")
    lines += ["", f"평균 [clip 재표집 bootstrap 95% CI, {res['n_boot']} 회, seed {res['seed']}]. pool = 선택 전 전체.", "",
              "| 쌍 | Jaccard | 교집합 | n_a | n_b |", "|---|---:|---:|---:|---:|"]
    for k, j in res["jaccard"].items():
        jac = "—" if j["jaccard"] is None else f"{j['jaccard']:.3f}"
        lines.append(f"| {k.replace('|', ' vs ')} | {jac} | {j['inter']} | {j['n_a']} | {j['n_b']} |")
    return "\n".join(lines) + "\n"


def fingerprint(sels, a):
    """입력 지문: selected·pool·OpenVid csv 의 sha256, flow mag_mean 값 (pool 전부), n_boot·seed."""
    ids, _ = read_ids(a.pool_list, "pool")
    for n, p in sels.items():
        read_ids(p, n)                                        # 없는 파일·id 열 없음 → 여기서 멈춤
    mags = [[i, flow_mag(a.flow_dir, i)] for i in ids] if a.flow_dir else None
    d = {"sels": {n: sha_file(p) for n, p in sels.items()}, "pool": sha_file(a.pool_list), "csv": sha_file(a.csv),
         "flow": hashlib.sha256(json.dumps(mags).encode()).hexdigest() if mags is not None else None, "n_boot": a.n_boot, "seed": a.seed,
         "rows": [os.path.abspath(x) if isinstance(x, str) else x for x in lists_args(a.pool_list, a.video_root, a.min_seconds)], "v": 3}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", action="append", required=True, help="<arm>=<selected.csv>")
    ap.add_argument("--pool_list", required=True); ap.add_argument("--csv", required=True); ap.add_argument("--flow_dir", default="")
    ap.add_argument("--n_boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--video_root", default="", help="없으면 pool_list 옆 lists.json 의 args.video_root")
    ap.add_argument("--min_seconds", type=float, default=None, help="없으면 lists.json 의 args.min_seconds")
    a = ap.parse_args(argv)
    from utils_local.motive.outpath import check_out
    check_out(a.out_dir, "db_compare")
    sels = {}
    for s in a.sel:
        n, sep, p = s.partition("=")
        if not sep or not n or not p or n in sels or n == "pool":
            raise SystemExit(f"[db_compare] --sel 은 <arm>=<selected.csv> (arm 이름은 한 번, 'pool' 은 못 씀): {s}")
        sels[n] = p
    fp = fingerprint(sels, a)
    jp = os.path.join(a.out_dir, "db_compare.json")
    if os.path.isfile(jp) and os.path.isfile(os.path.join(a.out_dir, "db_compare.md")):
        try:
            old = json.load(open(jp, encoding="utf-8"))
        except ValueError:
            old = {}
        if old.get("fingerprint") == fp and old.get("md_sha256") == sha_file(os.path.join(a.out_dir, "db_compare.md")):
            print(f"[db_compare] 이미 끝남 (같은 입력, fingerprint {fp}): {a.out_dir}", flush=True); return 0
    res = build(sels, a.pool_list, a.csv, a.flow_dir, a.n_boot, a.seed, a.video_root, a.min_seconds)
    res["fingerprint"] = fp
    os.makedirs(a.out_dir, exist_ok=True)

    def put(fn, txt):
        p = os.path.join(a.out_dir, fn)
        with open(f"{p}.tmp.{os.getpid()}", "w", encoding="utf-8") as f:
            f.write(txt)
        os.replace(f"{p}.tmp.{os.getpid()}", p)
    put("db_compare.md", to_md(res))                          # md 먼저, 그 sha 를 넣은 json (완료 표시) 을 마지막에 (Codex r3)
    res["md_sha256"] = sha_file(os.path.join(a.out_dir, "db_compare.md"))
    put("db_compare.json", json.dumps(res, indent=1, ensure_ascii=False))
    print(to_md(res), end="")
    print(f"[Done] db_compare -> {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
