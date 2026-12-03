"""[motive] base (FT 없음) 의 두 생성 설정 (예 480×832 대 352×640) 비교 (CPU, 2026-12-02).

  python -m utils_local.motive.res_compare table  --base_dir <…/motive/base> --settings vpfirst50_seed0_480x832x81_fps16_nfe50,vpfirst50_seed0_352x640x81_fps16_nfe50 \
      [--vbench_sub iq=longer] [--n_boot 10000] [--seed 0] [--broken_labels <csv>] [--out_dir <dir>]
  python -m utils_local.motive.res_compare sheets --base_dir … --settings A,B [--batch_size 4]
table  → <motive>/_tables/res_compare/<A>_vs_<B>/<hash>/res_compare.{md,json} (hash = vbench_sub·n_boot·seed·labels·입력 파일 sha; --out_dir 로 바꾸면
  그 폴더에 다른 설정·입력의 표가 있을 때 멈춤; json 의 conf 에 기록):
  VideoPhy SA·PC (≥0.5), VideoPhy-2 SA·PC (≥4) 비율 + 영상 bootstrap 95% CI, 짝 Δ (A − B; 같은 video 이름 + 같은 caption) 의 CI·부호 검정 p,
  Dynamic degree (두 설정 모두 dynamic_degree.jsonl 이 있을 때, 같은 방식), VBench (vbench.json 의 차원 점수; 한쪽만 있으면 —, Δ 는 CI 없는 값 차이).
  읽기·비율·bootstrap·p = motive.table 의 함수 그대로. 영상 집합·caption 이 다르거나 점수가 범위 밖 (VideoPhy-2 파싱 실패 0) 이면 멈춤.
  짝의 뜻: 같은 prompt·같은 seed 번호. 해상도가 다르면 latent 모양이 달라 초기 noise 는 같지 않음. VBench·Dynamic degree 값은 해상도에 따라 달라질 수 있음.
sheets → <base>/record/res_compare/<A>_vs_<B>/sheets/<NN>_<prompt 앞부분>_<video>.jpg: 영상마다 고른 간격 frame 5 장, 위 = A, 아래 = B. 이어 하기 = 두 영상의
  크기·sha256 과 caption 이 sheets.jsonl 의 기록과 같고 jpg 가 있으면 건너뜀. --batch_size = 동시에 만드는 장 수.
깨짐은 사람이 판정 (자동 판정 없음): broken_labels.csv (video, setting, broken, note; 기본 <base>/record/res_compare/<A>_vs_<B>/broken_labels.csv) 가 있으면
  table 이 설정마다 broken 1 의 수·표시한 수·아직 안 한 수 (broken 칸이 빈 줄 포함) 를 셈. 모르는 영상·설정, 겹친 줄, 0/1 밖의 값은 멈춤.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

from utils_local.motive import table as TB
from utils_local.motive.outpath import check_out
from utils_local.phyco.arm_eval import boot

N_FRAMES = 5


def paths(a):
    A, B = a.settings
    base = os.path.abspath(a.base_dir); tag = f"{A}_vs_{B}"
    return {"base": base, "out": a.out_dir or os.path.join(os.path.dirname(base), "_tables", "res_compare", tag),
            "record": os.path.join(base, "record", "res_compare", tag)}


def manifests(a, P):
    m = {s: TB.read_manifest(os.path.join(P["base"], "record", s, "captions.csv"), s) for s in a.settings}
    x, y = (m[s] for s in a.settings)
    if set(x) != set(y):
        raise SystemExit(f"[res_compare] 두 설정의 영상 집합이 다름 ({len(set(x) ^ set(y))} 개, 예 {sorted(set(x) ^ set(y))[:3]})")
    diff = [v for v in x if x[v] != y[v]]
    if diff:
        raise SystemExit(f"[res_compare] 같은 이름 영상의 caption 이 다름 (예 {diff[:3]})")
    return x                                                           # video → caption


def scores(a, P, vids):
    """→ {지표: {설정: [영상 순 값]}} (없는 원천은 뺌)."""
    d = {}
    for s in a.settings:
        E = os.path.join(P["base"], "eval")
        src = {"vp": TB.read_strict_vp(os.path.join(E, "videophy", s, "videophy_per_video.csv"), f"{s} vp"),
               "vp2": TB.read_strict_vp(os.path.join(E, "videophy2", s, "videophy2_per_video.csv"), f"{s} vp2")}
        p = os.path.join(E, "dynamic_degree", s, "dynamic_degree.jsonl")
        if os.path.isfile(p):
            src["dd"] = TB.read_dd(p, f"{s} dd")
        for k, x in src.items():
            if set(x) != set(vids):
                raise SystemExit(f"[res_compare] {s} {k}: 영상 집합이 manifest 와 다름 ({len(set(x) ^ set(vids))} 개)")
            lo, hi = TB.RANGE.get(k, (0, 1))
            bad = [v for v, sc in x.items() if not all(lo <= z <= hi for z in sc)]
            if bad:
                raise SystemExit(f"[res_compare] {s} {k}: 범위 밖 점수 {len(bad)} 개 (예 {bad[:3]}) → 다시 평가")
        d[s] = src
    out = {}
    for key, k, col, f, head in TB.MAIN + [m for m in TB.AUX if m[0] == "dd"]:
        if all(k in d[s] for s in a.settings):
            out[key] = (head, {s: [f(d[s][k][v][col]) for v in vids] for s in a.settings})
    return out


def read_vbench(a, P):
    r = {}
    for s in a.settings:
        p = os.path.join(P["base"], "eval", "vbench", s, a.vbench_sub, "vbench.json")
        r[s] = {k: float(x["score"]) for k, x in json.load(open(p))["dims"].items()} if os.path.isfile(p) else None
        bad = {k: v for k, v in (r[s] or {}).items() if not (math.isfinite(v) and 0 <= v <= 1)}
        if bad:
            raise SystemExit(f"[res_compare] {s} VBench: 유한하지 않거나 0–1 밖의 점수 {bad} ({p})")
    return r


def read_broken(path, a, vids):
    """설정마다 {broken, labeled, unlabeled}; 파일이 없으면 None."""
    if not os.path.isfile(path):
        return None
    lab = {}
    for n, r in enumerate(csv.DictReader(open(path, newline="", encoding="utf-8-sig")), 2):
        try:
            v, s, b = os.path.basename(r["video"].strip()), r["setting"].strip(), r["broken"].strip()
        except (KeyError, AttributeError):
            raise SystemExit(f"[res_compare] {path}:{n}: video·setting·broken 열이 필요함")
        if v not in vids or s not in a.settings or b not in ("", "0", "1") or (v, s) in lab:
            raise SystemExit(f"[res_compare] {path}:{n}: 모르는 영상·설정, 0/1 밖의 값, 또는 겹친 줄 ({v}, {s}, {b!r})")
        lab[(v, s)] = b
    return {s: {"broken": sum(lab.get((v, s)) == "1" for v in vids), "labeled": sum(lab.get((v, s)) in ("0", "1") for v in vids),
                "unlabeled": sum(lab.get((v, s), "") == "" for v in vids)} for s in a.settings}


def table_conf(a, P, labels):
    """결과를 바꾸는 설정 + 입력 파일 sha256 (없는 파일 = None)."""
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None
    rel = [f"record/{s}/captions.csv" for s in a.settings]
    for s in a.settings:
        rel += [f"eval/videophy/{s}/videophy_per_video.csv", f"eval/videophy2/{s}/videophy2_per_video.csv", f"eval/dynamic_degree/{s}/dynamic_degree.jsonl",
                f"eval/vbench/{s}/{a.vbench_sub}/vbench.json"]
    return {"settings": a.settings, "vbench_sub": a.vbench_sub, "n_boot": a.n_boot, "seed": a.seed, "labels": sha(labels),
            "inputs": {r: sha(os.path.join(P["base"], r)) for r in rel}}


def cmd_table(a):
    P = paths(a); A, B = a.settings
    labels = a.broken_labels or os.path.join(P["record"], "broken_labels.csv")
    conf = table_conf(a, P, labels)
    if not a.out_dir:                                                  # 설정·입력이 다르면 다른 폴더 (옛 표를 덮지 않음)
        P["out"] = os.path.join(P["out"], hashlib.sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()[:10])
    check_out(P["out"], "res_compare")
    old = os.path.join(P["out"], "res_compare.json")
    if os.path.isfile(old) and json.load(open(old)).get("conf") != conf:
        raise SystemExit(f"[res_compare] {old} 는 다른 설정·입력의 표 → 다른 --out_dir")
    cap = manifests(a, P); vids = sorted(cap)
    res = {"conf": conf, "settings": [A, B], "n": len(vids), "n_boot": a.n_boot, "seed": a.seed, "metrics": {}, "vbench": read_vbench(a, P)}
    md = [f"| 지표 | {A} | {B} | Δ (A − B) [95% CI] | p |", "|---|---:|---:|---|---:|"]
    f2 = lambda x, c: f"{x:.2f} [{c[0]:.2f}, {c[1]:.2f}]"
    for key, (head, v) in scores(a, P, vids).items():
        pr = TB.paired(v[A], v[B], a.n_boot, a.seed)
        m = {s: {"mean": float(np.mean(v[s])), "ci95": boot(v[s], a.n_boot, a.seed)} for s in (A, B)}
        res["metrics"][key] = dict(m, diff=pr)
        md.append(f"| {head} | {f2(m[A]['mean'], m[A]['ci95'])} | {f2(m[B]['mean'], m[B]['ci95'])} | {pr['diff']:+.2f} [{pr['ci95'][0]:+.2f}, {pr['ci95'][1]:+.2f}] | {pr['p']:.3g} |")
    vb = res["vbench"]
    for k in sorted({k for x in vb.values() if x for k in x}):
        x, y = ((vb[s] or {}).get(k) for s in (A, B))
        md.append(f"| VBench {k} | {'—' if x is None else f'{x:.3f}'} | {'—' if y is None else f'{y:.3f}'} | {'—' if None in (x, y) else f'{x - y:+.3f}'} | — |")
    br = read_broken(labels, a, vids); res["broken"] = br
    if br:
        md.append("| 깨진 영상 (사람 표시) | " + " | ".join(f"{br[s]['broken']}/{br[s]['labeled']} (안 한 것 {br[s]['unlabeled']})" for s in (A, B)) + " | — | — |")
    md += ["", f"영상 {len(vids)} 개 (base, FT 없음). [영상 bootstrap 95% CI, {a.n_boot} 회, seed {a.seed}], p = 부호 검정 (양쪽, 동점 제외). VideoPhy ≥ 0.5, VideoPhy-2 ≥ 4 비율.",
           "짝 = 같은 prompt·같은 seed 번호 (해상도가 달라 초기 noise 는 다름). VBench·Dynamic degree 는 해상도에 따라 값이 달라질 수 있음 (VBench Δ 는 CI 없음)."]
    os.makedirs(P["out"], exist_ok=True)
    TB.write(os.path.join(P["out"], "res_compare.json"), json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False))
    TB.write(os.path.join(P["out"], "res_compare.md"), "\n".join(md) + "\n")
    print("\n".join(md)); print(f"[Done] res_compare table -> {P['out']}", flush=True)
    return 0


def read_frames(path, n=N_FRAMES):
    """고른 간격 n 장 (첫·끝 frame 포함) PIL RGB."""
    import av
    with av.open(path) as c:
        fr = [f for f in c.decode(video=0)]
    if not fr:
        raise SystemExit(f"[res_compare] frame 이 없음: {path}")
    return [fr[int(round(i))].to_image() for i in np.linspace(0, len(fr) - 1, n)]


def slug(c, n=60):
    return re.sub(r"[^A-Za-z0-9]+", "_", c).strip("_")[:n].strip("_") or "prompt"


def sheet(rows, title, path, cell=320):
    """rows = [(설정 이름, frames)] 위에서 아래로."""
    from PIL import Image, ImageDraw
    ims = [(s, [f.resize((cell, round(cell * f.height / f.width))) for f in fr]) for s, fr in rows]
    W = cell * max(len(f) for _, f in ims); H = 18 + sum(16 + f[0].height for _, f in ims)
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.text((4, 3), title.encode("ascii", "replace").decode()[:W // 6], fill="black")
    y = 18
    for s, fr in ims:
        d.text((4, y + 2), s, fill="black"); y += 16
        for k, f in enumerate(fr):
            im.paste(f, (k * cell, y))
        y += fr[0].height
    tmp = f"{path}.tmp.{os.getpid()}.jpg"; im.save(tmp, quality=90); os.replace(tmp, path)


def cmd_sheets(a):
    from concurrent.futures import ThreadPoolExecutor
    from utils_local.common.progress import pbar
    from utils_local.motive.common import file_sha
    P = paths(a); D = os.path.join(P["record"], "sheets"); check_out(D, "res_compare")
    cap = manifests(a, P); os.makedirs(D, exist_ok=True)
    log = os.path.join(P["record"], "sheets.jsonl"); done = {}
    if os.path.isfile(log):
        with open(log, "rb+") as f:                                    # 끊긴 마지막 줄을 잘라 냄 (이어 쓸 줄이 붙지 않게)
            data = f.read(); f.truncate(data.rfind(b"\n") + 1)
        for l in open(log, encoding="utf-8"):
            x = json.loads(l); done[x["video"]] = x
    jobs = []
    for k, v in enumerate(sorted(cap)):
        fs = [os.path.join(P["base"], "results", s, v) for s in a.settings]
        miss = [f for f in fs if not os.path.isfile(f)]
        if miss:
            raise SystemExit(f"[res_compare] 영상 없음: {miss[0]}")
        rec = {"video": v, "file": f"{k:02d}_{slug(cap[v])}_{os.path.splitext(v)[0]}.jpg", "caption": cap[v],
               "src": {s: [os.path.getsize(f), file_sha(f)] for s, f in zip(a.settings, fs)}}
        if done.get(v) != rec or not os.path.isfile(os.path.join(D, rec["file"])):
            jobs.append((rec, fs))

    def one(job):
        rec, fs = job
        sheet([(s, read_frames(f)) for s, f in zip(a.settings, fs)], rec["caption"], os.path.join(D, rec["file"]))
        return rec
    with ThreadPoolExecutor(max(1, a.batch_size)) as ex, open(log, "a", encoding="utf-8") as f, \
            pbar(total=len(cap), initial=len(cap) - len(jobs), desc="[res_compare] contact sheet", unit="장") as bar:
        for rec in ex.map(one, jobs):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush(); bar.update(1)
    print(f"[Done] res_compare sheets: {len(cap)} 장 ({len(jobs)} 새로) -> {D}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t, s = sub.add_parser("table"), sub.add_parser("sheets")
    for p in (t, s):
        p.add_argument("--base_dir", required=True); p.add_argument("--settings", required=True, help="A,B (record·eval·results 아래 설정 폴더 이름)")
        p.add_argument("--out_dir", default="")
    t.add_argument("--vbench_sub", default="iq=longer"); t.add_argument("--n_boot", type=int, default=10000); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--broken_labels", default=""); s.add_argument("--batch_size", type=int, default=4)
    a = ap.parse_args(argv); a.settings = a.settings.split(",")
    if len(a.settings) != 2 or a.settings[0] == a.settings[1] or any(not re.match(r"^[A-Za-z0-9][\w.=-]*$", x) for x in a.settings):
        raise SystemExit("[res_compare] --settings 는 서로 다른 설정 폴더 이름 둘: A,B")
    return cmd_table(a) if a.cmd == "table" else cmd_sheets(a)


if __name__ == "__main__":
    sys.exit(main())
