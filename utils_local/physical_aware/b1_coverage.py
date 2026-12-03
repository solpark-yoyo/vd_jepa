"""B1 사건 시점 점검 (CPU): 같은 scene 의 짝 (k_Possible, k_Impossible) 은 위반 전까지 같은 장면이므로,
두 video 의 frame 차가 처음 바닥보다 뚜렷이 커지는 시점 (divergence frame) 을 위반 시점의 대리값으로 쓴다.
그 시점이 측정 window (utils_local.jepa_score.videos.clip_indices, T·fps·window 가 measure 와 같음) 안에 드는지 적는다.
  출력 csv: scene, pair, possible, impossible, n_frames_p/_i, div_frame (-1 = 뚜렷한 차 없음), win_first/last_p/_i,
            in_window (두 window 모두 안), after_window (두 window 모두 뒤)
  사용: python -m utils_local.physical_aware.b1_coverage --list B1_list.csv --data_root <IntPhys2/<split>> --out cov.csv [--T 16 --fps 4]
  이어 하기: 같은 (scene, pair, 타당 video, 위반 video) 의 유효한 줄은 다시 재지 않음. <out>_condition.json (T·fps·window·thr·data_root)
  이 다르면 멈춤, 끊긴 줄은 지우고 그 짝만 다시 잼. <out>_summary.json 은 지금 목록의 짝만 셈 (v2)."""
import argparse, csv, json, os, sys

import numpy as np

from utils_local.jepa_score import videos
from utils_local.jepa_score.measure import rel

HEADER = ["scene", "pair", "possible", "impossible", "n_frames_p", "n_frames_i", "div_frame",
          "win_first_p", "win_last_p", "win_first_i", "win_last_i", "in_window", "after_window"]


def gray_frames(path, size=128):
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        return np.stack([f.to_ndarray(width=size, height=size, format="gray").astype(np.int16) for f in c.decode(s)])


def first_divergence(a, b, thr, base_frames=60):
    """두 render 는 처음부터 조금 다르다 (Debug 확인: 128² 회색 평균 절대 차 1–2.5). 처음 base_frames 의 중앙값을
    바닥으로 두고, 그보다 max(thr, 0.5 × 바닥) 이상 커지는 첫 frame 을 위반 시점으로 본다 (-1 = 끝까지 그 안)."""
    n = min(len(a), len(b))
    d = np.abs(a[:n] - b[:n]).mean(axis=(1, 2))
    base = float(np.median(d[:base_frames]))
    hit = np.nonzero(d > base + max(thr, 0.5 * base))[0]
    hit = hit[hit >= base_frames]
    return int(hit[0]) if len(hit) else -1


COV_VERSION = 2  # 2026-11-17: 조건 sidecar·불완전 줄 제거·현재 목록 짝만 요약 (값 계산은 v1 과 같음)
INT_COLS = ("n_frames_p", "n_frames_i", "div_frame", "win_first_p", "win_last_p", "win_first_i", "win_last_i", "in_window", "after_window")


def cov_condition(a):
    """coverage 값을 정하는 것 (같은 --out 에 다른 조건을 섞지 않음). data_root 는 ROOT (cwd) 기준 상대 경로 (안이면)."""
    return {"T": a.T, "fps": float(a.fps), "window": a.window, "thr": float(a.thr), "base_frames": 60, "gray_size": 128,
            "data_root": rel(a.data_root)}


def valid_row(r):
    """끊긴 줄 (열이 모자라거나 숫자가 아님) 은 False."""
    if r is None or any(r.get(c) in (None, "") for c in HEADER):
        return False
    try:
        v = {c: int(r[c]) for c in INT_COLS}
    except (TypeError, ValueError):
        return False
    return v["in_window"] in (0, 1) and v["after_window"] in (0, 1)


def read_valid(path):
    """→ (유효 줄 목록, 버린 줄 수). 첫 줄 (header) 이 HEADER 가 아니면 SystemExit."""
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != HEADER:
            sys.exit(f"[b1_coverage] {path} 는 옛 형식 (열 {len(rd.fieldnames or [])} 개): 지우고 다시 만들기 (파생 파일, 다시 만들어도 같음)")
        rows = list(rd)
    good = [r for r in rows if valid_row(r)]
    return good, len(rows) - len(good)


def write_rows(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER); w.writeheader(); w.writerows({c: r[c] for c in HEADER} for r in rows)
    os.replace(tmp, path)


def write_json_atomic(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="b1_list 출력 (video, label, scene, condition, difficulty, pair)")
    ap.add_argument("--data_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=16); ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--window", default="center"); ap.add_argument("--thr", type=float, default=1.0, help="바닥 위로 더 커져야 하는 최소 폭 (128² 회색 평균 절대 차, 0–255)")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.list)))
    base = os.path.splitext(a.out)[0]
    cond_path = base + "_condition.json"
    cond = cov_condition(a)
    have = {}
    if os.path.exists(a.out):  # 이어 하기: 같은 조건 (sidecar) 의 유효한 줄만, 끊긴 줄은 지우고 그 짝을 다시 잼
        if os.path.exists(cond_path):
            old = json.load(open(cond_path))
            diff = {k: (old.get(k), v) for k, v in cond.items() if old.get(k) != v}
            if diff:
                sys.exit(f"[b1_coverage] {a.out} 는 다른 조건으로 만든 것 (그곳, 여기): {diff}. 다른 --out 을 쓰거나 지우고 다시 (파생 파일)")
        good, bad = read_valid(a.out)
        if not os.path.exists(cond_path):  # v1 (sidecar 전) 파일: 그 조건을 확인할 수 없음 → 쓰지 않고 지금 조건으로 다시 잼 (CPU, 짝당 수 초)
            print(f"[b1_coverage] {cond_path} 없음 (v1 파일): 조건을 확인할 수 없어 줄 {len(good)} 개를 버리고 다시 잼", flush=True)
            good, bad = [], 1
        if bad:
            print(f"[b1_coverage] 불완전한 줄 {bad} 개를 지우고 그 짝을 다시 잼", flush=True)
            write_rows(a.out, good)
        have = {(r["scene"], r["pair"], r["possible"], r["impossible"]): r for r in good}
    write_json_atomic(cond_path, cond)
    groups = {}
    for r in rows:
        groups.setdefault((r["scene"], r.get("pair", "")), {})[r["label"]] = r["video"]
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    if not new:
        with open(a.out, "rb") as f:   # 개행 직전에 끊긴 마지막 줄 뒤에 바로 붙이지 않음
            f.seek(-1, os.SEEK_END); tail = f.read(1)
        if tail not in (b"\n", b"\r"):
            with open(a.out, "a") as f:
                f.write("\n")
    cur = []
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        for (sc, pr), g in groups.items():
            if "1" not in g or "0" not in g:
                continue
            key = (sc, pr, g["1"], g["0"])
            if key in have:
                cur.append(have[key]); continue
            p, q = (os.path.join(a.data_root, g[k]) for k in ("1", "0"))
            fp, fq = gray_frames(p), gray_frames(q)
            # 두 video 의 길이가 다를 수 있음 (Main 635–938 frame) → window 를 각각 구해 둘 다 안일 때만 in_window
            wins = []
            for v in (p, q):
                info = videos.probe(v)
                idx, _, _ = videos.clip_indices(info["n_frames"], info["fps"], a.T, a.fps, 0, a.window)
                wins.append((info["n_frames"], int(idx[0]), int(idx[-1])))
            dv = first_divergence(fp, fq, a.thr)
            inw = dv >= 0 and all(lo <= dv <= hi for _, lo, hi in wins)
            aft = dv >= 0 and all(dv > hi for _, _, hi in wins)
            vals = [sc, pr, g["1"], g["0"], wins[0][0], wins[1][0], dv, wins[0][1], wins[0][2], wins[1][1], wins[1][2],
                    int(inw), int(aft)]
            w.writerow(vals); f.flush(); os.fsync(f.fileno())
            cur.append(dict(zip(HEADER, map(str, vals))))
    # 요약 = 지금 목록의 짝만 (같은 csv 에 다른 목록의 짝이 남아 있어도 세지 않음)
    n = len(cur); inw = sum(r["in_window"] == "1" for r in cur); aft = sum(r["after_window"] == "1" for r in cur)
    same = sum(r["div_frame"] == "-1" for r in cur)
    summ = {"pairs": n, "in_window": inw, "after_window": aft, "other": n - inw - aft - same, "never_diverge": same,
            "version": COV_VERSION, "list": rel(a.list)}
    write_json_atomic(base + "_summary.json", summ)
    print(f"[b1_coverage] 짝 {n}: 추정 위반 시점이 두 window 안 {inw}, 두 window 뒤 {aft}, 그 밖 {summ['other']}, 뚜렷한 차 없음 {same}")


if __name__ == "__main__":
    main()
