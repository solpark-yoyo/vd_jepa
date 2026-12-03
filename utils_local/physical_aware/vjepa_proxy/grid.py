"""proxy 마다 상·하위 5 % grid 영상 (CPU) — 2026-11-28 v4 형식 (상관 thread 임시 code 를 옮김).

한 파일 = 묶음 4 개 (위→아래): PC · ours (Full VJS) · WMReward · 그 proxy. 묶음마다 왼쪽 이름 띠, 줄 2 개 (Top 5 % 회색 · Bottom 5 % 붉은 띠),
줄마다 1~k 위 영상 (k = round(5 % × n), 최소 1), 영상 아래 검은 띠에 prompt 두 줄. 순위는 (값, 영상 이름) 순 (동점은 이름 순).
모든 칸은 같은 4 초 clip (db100 record/<db>/clips; 점수를 잰 구간) 을 frame 수 비례로 맞춰 96 frame · 24 fps 로 그림 (길이 다른 clip 은 frame index 비례).
입력: <exp>/eval/<db>/proxy_scores.csv (table 이 씀), <db100>/record/<db>/{list.csv, clips/}.
출력: <exp>/results/videos/<db 접두>_all_top_bottom_<proxy>.mp4 (+ 같은 이름 .json = 고른 영상 목록, .jpg = 40 번째 frame).
  db 접두: openvid → openvid, gen → gen. 이어 하기: .json 의 고른 목록·형식 판이 같고 mp4 가 있으면 건너뜀 (값이 바뀌면 다시 그림).

  python -m utils_local.physical_aware.vjepa_proxy.grid --db100 <db100> --exp <exp> [--dbs openvid,gen] [--proxies all|k1,k2] [--frac 0.05]
"""
import argparse
import json
import os
import re
import sys
import textwrap

import numpy as np

from utils_local.physical_aware.proxy_pc_spearman import _atomic, _rows

FMT_VER = "v4.1"
W, H, CB, L1, L2, GAP, SEP, T, FPS = 288, 162, 34, 150, 140, 4, 14, 96, 24
BASE = [("pc", "PC"), ("full_vjs", "ours (Full VJS)"), ("wmreward", "WMReward")]


def short(c):
    c = re.sub(r"^(The video (features|captures|shows|is)|In the video,)\s*", "", (c or "").strip()).strip()
    return c[:1].upper() + c[1:]


def capband(cap):
    import cv2
    ls = textwrap.wrap(short(cap), width=46); lines = ls[:2]
    if len(ls) > 2:
        lines[-1] = lines[-1][:43] + "..."
    b = np.full((CB, W, 3), 18, np.uint8)
    for i, l in enumerate(lines):
        cv2.putText(b, l, (5, 13 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
    return b


def center(img, txt, scale):
    """가운데 정렬. 폭을 넘으면 낱말 단위로 줄을 나누고 (최대 3 줄) 그래도 넘으면 글자를 줄임."""
    import cv2
    F = cv2.FONT_HERSHEY_SIMPLEX; h, w = img.shape[:2]
    lines = [txt]
    if cv2.getTextSize(txt, F, scale, 2)[0][0] > w - 8 and " " in txt:
        ws = txt.split(" "); lines = [ws[0]]
        for x in ws[1:]:
            if cv2.getTextSize(lines[-1] + " " + x, F, scale, 2)[0][0] <= w - 8:
                lines[-1] += " " + x
            else:
                lines.append(x)
        lines = lines[:3]
    while scale > 0.3 and max(cv2.getTextSize(l, F, scale, 2)[0][0] for l in lines) > w - 8:
        scale -= 0.05
    th = cv2.getTextSize("Ag", F, scale, 2)[0][1]; lh = int(th * 1.8); y0 = (h - lh * (len(lines) - 1)) // 2 + th // 2
    for i, l in enumerate(lines):
        tw = cv2.getTextSize(l, F, scale, 2)[0][0]
        cv2.putText(img, l, ((w - tw) // 2, y0 + i * lh), F, scale, (255, 255, 255), 2)


def frames(path):
    import cv2
    c = cv2.VideoCapture(path); fs = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        fs.append(cv2.resize(f, (W, H)))
    c.release()
    if not fs:
        raise SystemExit(f"[vjepa_grid] 영상을 못 읽음: {path}")
    return fs


def top_bottom(videos, vals, k):
    """(값 내림차순, 이름) 의 앞 k = Top, (값 오름차순, 이름) 의 앞 k = Bottom."""
    o = sorted(range(len(videos)), key=lambda i: (-vals[i], videos[i]))
    u = sorted(range(len(videos)), key=lambda i: (vals[i], videos[i]))
    return [videos[i] for i in o[:k]], [videos[i] for i in u[:k]]


def ascii_label(s):
    """cv2 Hershey 글꼴은 ASCII 만 → ASCII 가 아니면 None (key 를 씀)."""
    return s if all(ord(ch) < 128 for ch in s) else None


def render(out, groups, clips, caps, k, frac=0.05):
    import av
    import cv2
    cache = {}
    def fr(v):
        if v not in cache:
            cache[v] = frames(os.path.join(clips, os.path.basename(v)))
        return cache[v]
    bands = {v: capband(caps.get(v, "")) for _, g in groups for side in g for v in side}
    RH = H + CB; Wt = L1 + L2 + k * W; Ht = len(groups) * (2 * RH + GAP) + (len(groups) - 1) * SEP
    tmp = out + f".tmp.{os.getpid()}.mp4"
    o = av.open(tmp, "w"); st = o.add_stream("libx264", rate=FPS); st.width, st.height = Wt, Ht + (Ht % 2); st.pix_fmt = "yuv420p"; st.options = {"crf": "25"}
    jpg = None
    for tt in range(T):
        blocks = []
        for gi, (name, g) in enumerate(groups):
            rws = []
            for si, vids in enumerate(g):
                im = [np.vstack([fr(v)[min(len(fr(v)) - 1, int(tt * len(fr(v)) / T))], bands[v]]) for v in vids]
                im += [np.zeros((RH, W, 3), np.uint8)] * (k - len(im))
                lab = np.full((RH, L2, 3), (70, 70, 70) if si == 0 else (40, 40, 120), np.uint8)
                pct = f"{frac * 100:g}%"; center(lab, f"Top {pct}" if si == 0 else f"Bottom {pct}", 0.65)
                rws.append(np.hstack([lab] + im))
                if si == 0:
                    rws.append(np.full((GAP, L2 + k * W, 3), 30, np.uint8))
            right = np.vstack(rws); left = np.full((right.shape[0], L1, 3), (60, 45, 20), np.uint8); center(left, name, 0.8)
            blocks.append(np.hstack([left, right]))
            if gi < len(groups) - 1:
                blocks.append(np.full((SEP, Wt, 3), 255, np.uint8))
        f = np.vstack(blocks)
        if f.shape[0] % 2:
            f = np.vstack([f, np.zeros((1, Wt, 3), np.uint8)])
        if tt == 40:
            jpg = f.copy()
        for p in st.encode(av.VideoFrame.from_ndarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), format="rgb24")):
            o.mux(p)
    for p in st.encode():
        o.mux(p)
    o.close()
    os.replace(tmp, out)
    jt = out[:-4] + f".tmp.{os.getpid()}.jpg"; cv2.imwrite(jt, jpg); os.replace(jt, out[:-4] + ".jpg")


def main(argv=None):
    from utils_local.physical_aware.vjepa_proxy import plugins as PL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db100", required=True); ap.add_argument("--exp", required=True)
    ap.add_argument("--dbs", default="openvid,gen"); ap.add_argument("--proxies", default="all"); ap.add_argument("--frac", type=float, default=0.05)
    a = ap.parse_args(argv)
    from utils_local.physical_aware.vjepa_proxy.extract import check_in_workdir
    check_in_workdir(a.exp)
    from tqdm import tqdm
    jobs = []
    for db in [d for d in a.dbs.split(",") if d]:
        sc = _rows(os.path.join(a.exp, "eval", db, "proxy_scores.csv"))
        have = [c for c in sc[0] if c not in ("video", "pc")]
        keys = [k for k in have if k not in ("full_vjs", "wmreward")] if a.proxies == "all" else [k for k in a.proxies.split(",") if k]
        miss = [k for k in keys if k not in have]
        if miss:
            raise SystemExit(f"[vjepa_grid] {db}: proxy_scores.csv 에 없는 proxy {miss} (table 을 먼저)")
        caps = {r["video"]: r.get("caption", "") for r in _rows(os.path.join(a.db100, "record", db, "list.csv"))}
        videos = [r["video"] for r in sc]; k = max(1, int(round(a.frac * len(videos))))
        val = lambda c: [float(r[c]) for r in sc]
        for key in keys:
            name = ascii_label(PL.REGISTRY[key]["en"]) if key in PL.REGISTRY else None
            groups = [(lab, top_bottom(videos, val(c), k)) for c, lab in BASE] + [(name or key, top_bottom(videos, val(key), k))]
            jobs.append((db, key, groups, caps, k))
    for db, key, groups, caps, k in tqdm(jobs, desc="grid mp4", unit="file"):
        out = os.path.join(a.exp, "results", "videos", f"{db}_all_top_bottom_{key}.mp4")
        clips = os.path.join(a.db100, "record", db, "clips")
        used = sorted({v for _, g in groups for side in g for v in side})
        meta = {"fmt": FMT_VER, "frac": a.frac, "k": k, "groups": [[n, list(g[0]), list(g[1])] for n, g in groups],
                "inputs": {v: [caps.get(v, ""), os.path.getsize(os.path.join(clips, os.path.basename(v))),
                               int(os.path.getmtime(os.path.join(clips, os.path.basename(v))))] for v in used}}
        mp = out[:-4] + ".json"
        if all(os.path.exists(x) for x in (out, mp, out[:-4] + ".jpg")) and json.load(open(mp, encoding="utf-8")) == meta:
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        render(out, groups, clips, caps, k, a.frac)
        _atomic(mp, lambda f: json.dump(meta, f, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
