"""B11 Part 2: 생성 영상 (Wan; IntPhys 2 는 쓰지 않음) 에 합성 물리 위반을 넣은 영상 만들기 (CPU, batch·이어 하기).

  python -m utils_local.physical_aware.b11_violate --list record/orig/gen/list.csv --src_root record/orig/gen \
      --n_src 5 --types reverse,freeze,teleport,vanish --frac 0.3333 --results_dir results --record_dir record [--batch_size 4]

원본 고르기: list.csv 의 prompt (나온 순서) 가운데 고르게 n_src 개 (index round(i·P/n)), 각 prompt 의 가장 작은 seed 영상 하나.
  n_src 0 = 모든 영상. 고른 목록 = <record_dir>/viol_src.csv.
위반 (T = 영상 frame 수, k = round(frac·T), a = (T − k) // 2; 모두 원본 frame 의 재배열·복사, 길이 T 그대로):
  reverse   frame 순서를 거꾸로 (T−1, …, 0)
  freeze    a 에서 k frame 동안 멈췄다가 이어서 감 (0..a, a×k, a+1..T−1−k): 움직임이 잠깐 멈춤, 끊김 없음
  teleport  가운데 k frame 을 빼고 (0..a−1, a+k..T−1) 끝 frame 을 k 번 반복: 가운데에서 순간 이동
  vanish    frame T//2 부터 frame 마다, 그 frame 의 움직임 (앞·뒤 frame 과의 luma 차) 이 가장 큰 (H/3 × W/3) 상자 ∪ T//2 의 상자를
            OpenCV Telea 로 메움 (움직이는 물체가 중간에 사라지고 그 자리는 주변 배경처럼; 물체를 따라감)
  identity  바꾸지 않고 다시 쓰기만 (재부호화 영향 확인용, 선택)
출력: <results_dir>/<type>/<stem>.mp4 (libx264 crf 0 yuv444p = 거의 무손실, 원본 decode frame 과 최대 2 level 차; 원본과 같은 fps),
  <record_dir>/<type>/{list.csv (video, prompt_id, seed, prompt, src), captions.csv (video, caption)}, <record_dir>/viol_conf.json.
이어 하기: mp4 가 있으면 건너뜀 (tmp → rename 이라 있는 mp4 는 다 쓴 것). viol_conf.json (type·frac·code 판·원본마다 경로·prompt_id·seed·
  prompt·mp4 sha) 이 이번 값과 다르면 멈춤 (exit 2, 섞지 않음); conf 가 없는데 results 에 위반 mp4 가 이미 있어도 멈춤 (Codex r1).
  원본 basename 이 겹치면 멈춤. 영상을 쓸 때마다 viol_log.csv 에 한 줄 (끊겨도 남음). --batch_size = 한 번에 decode·처리하는 원본 수.
"""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

from utils_local.jepa_score import videos as V

TYPES = ("reverse", "freeze", "teleport", "vanish", "identity")
MIN_MOTION = 2.0   # vanish: 상자 평균 luma 차 (0–255, 앞·뒤 합) 가 이보다 작으면 움직임 없음으로 보고 이전 상자 유지


def frame_index(kind, T, frac):
    """위반 type 의 frame index (길이 T). vanish·identity 는 0..T−1. k = round(frac·T) 를 [1, T−1] 로 자름 (T ≥ 2)."""
    if T < 2:
        raise ValueError(f"frame 수 {T} < 2")
    k = min(T - 1, max(1, int(round(frac * T)))); a = (T - k) // 2
    if kind == "reverse":
        idx = list(range(T - 1, -1, -1))
    elif kind == "freeze":
        idx = list(range(0, a + 1)) + [a] * k + list(range(a + 1, T - k))
    elif kind == "teleport":
        idx = list(range(0, a)) + list(range(a + k, T)) + [T - 1] * k
    elif kind in ("vanish", "identity"):
        idx = list(range(T))
    else:
        raise ValueError(kind)
    assert len(idx) == T and min(idx) >= 0 and max(idx) <= T - 1, (kind, T, idx)
    return idx


def _box_argmax(m, h, w):
    """2D 지도 m 에서 (h × w) 상자 합이 가장 큰 (y0, x0, 상자 평균)."""
    S = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]        # [H−h+1, W−w+1], box[y0,x0] = 상자 합
    y0, x0 = np.unravel_index(int(np.argmax(box)), box.shape)
    return int(y0), int(x0), float(box[y0, x0]) / (h * w)


def motion_boxes(frames, t0):
    """frames uint8 [T,H,W,3] → t ≥ t0 마다 (H//3 × W//3) 상자 목록: 그 frame 의 움직임 (앞·뒤 이웃 frame 과의 luma 차 합) 이 가장 큰 상자.
    물체가 움직이면 frame 마다 그 자리를 따라감 (고정 상자는 물체가 상자를 벗어나면 사라지지 않음, Codex r1)."""
    T, H, W, _ = frames.shape
    h, w = max(1, H // 3), max(1, W // 3)
    y = frames.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    d = np.abs(np.diff(y, axis=0))                                    # [T−1, H, W], d[t] = |y[t+1] − y[t]|
    out, prev = {}, None
    for t in range(t0, T):
        m = np.zeros((H, W), np.float32)
        if t >= 1:
            m += d[t - 1]
        if t < T - 1:
            m += d[t]
        y0, x0, mean = _box_argmax(m, h, w)
        if prev is not None and mean < MIN_MOTION:   # 물체가 멈춤 → 마지막 위치 유지 (멈춘 물체가 다시 나타나지 않게, Codex r2)
            y0, x0 = prev
        prev = (y0, x0); out[t] = (y0, x0, h, w)
    return out


def vanish(frames):
    """frame T//2 부터 움직이는 물체 자리 (그 frame 의 움직임 상자 ∪ T//2 의 상자) 를 OpenCV Telea 로 메움 (frame 마다)."""
    import cv2
    T = frames.shape[0]; t0 = T // 2
    boxes = motion_boxes(frames, t0)
    out = frames.copy()
    for t in range(t0, T):
        mask = np.zeros(frames.shape[1:3], np.uint8)
        for (y0, x0, h, w) in {boxes[t0], boxes[t]}:
            mask[y0:y0 + h, x0:x0 + w] = 255
        out[t] = cv2.inpaint(np.ascontiguousarray(frames[t]), mask, 5, cv2.INPAINT_TELEA)
    return out, {"t0": t0, "boxes": {int(t): list(b) for t, b in boxes.items()}}


def make(kind, frames, frac):
    if kind == "vanish":
        return vanish(frames)
    idx = frame_index(kind, frames.shape[0], frac)
    return frames[idx], {"index": idx}


def write_mp4(path, frames, fps):
    """uint8 [T,H,W,3] → mp4 (libx264 crf 0, yuv444p; fps 는 유리수로 보존, 예 29.97 → 30000/1001). tmp → os.replace."""
    import av
    from fractions import Fraction
    rate = Fraction(fps).limit_denominator(1001) if fps and fps > 0 else Fraction(24)
    tmp = path + ".tmp.mp4"
    with av.open(tmp, "w") as c:
        s = c.add_stream("libx264", rate=rate)
        s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], "yuv444p"
        s.options = {"crf": "0"}
        for fr in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    os.replace(tmp, path)


def read_all(path):
    info = V.probe(path)
    fr = V.read_frames(path, list(range(info["n_frames"]))).permute(0, 2, 3, 1).numpy()
    return fr, info


def pick_sources(rows, n_src):
    """rows = list.csv 의 줄 (video, prompt_id, seed, prompt). n_src 0 = 전부; 아니면 prompt 를 고르게 n_src 개, 각 prompt 의 가장 작은 seed."""
    if n_src <= 0:
        return rows
    pids = list(dict.fromkeys(r["prompt_id"] for r in rows))
    if n_src > len(pids):
        raise SystemExit(f"[b11_violate] n_src {n_src} > prompt 수 {len(pids)}")
    sel = sorted({int(round(i * len(pids) / n_src)) % len(pids) for i in range(n_src)})
    out = []
    for i in sel:
        g = [r for r in rows if r["prompt_id"] == pids[i]]
        out.append(min(g, key=lambda r: int(r["seed"])))
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def _write_csv(path, header, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True); ap.add_argument("--src_root", required=True, help="list.csv 의 video 경로 기준 폴더")
    ap.add_argument("--n_src", type=int, default=0); ap.add_argument("--types", default="reverse,freeze,teleport,vanish")
    ap.add_argument("--frac", type=float, default=1 / 3); ap.add_argument("--results_dir", required=True); ap.add_argument("--record_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=4)
    a = ap.parse_args(argv)
    types = [t for t in a.types.split(",") if t]
    bad = [t for t in types if t not in TYPES]
    if bad or not types or len(set(types)) != len(types):
        raise SystemExit(f"[b11_violate] type 이 잘못됨: {a.types} (가능: {TYPES})")
    if not 0 < a.frac < 1:
        raise SystemExit("[b11_violate] --frac 는 (0, 1)")
    rows = list(csv.DictReader(open(a.list, newline="")))
    src = pick_sources(rows, a.n_src)
    bases = [os.path.basename(r["video"]) for r in src]
    if len(set(bases)) != len(bases):
        raise SystemExit("[b11_violate] 원본 파일 이름 (basename) 이 겹침 → 위반 mp4 가 덮어씌워짐")
    for r in src:
        if not os.path.exists(os.path.join(a.src_root, r["video"])):
            raise SystemExit(f"[b11_violate] 원본 없음: {r['video']}")
    os.makedirs(a.record_dir, exist_ok=True)
    conf = {"types": types, "frac": a.frac, "results_dir": os.path.abspath(a.results_dir), "min_motion": MIN_MOTION, "writer": "libx264 crf0 yuv444p rational fps", "version": 2,
            "vanish": "per-frame motion box H/3xW/3 from t0=T//2, union box(t0), cv2 Telea r5 per frame",
            "src": {os.path.basename(r["video"]): {"video": r["video"], "prompt_id": r["prompt_id"], "seed": str(r["seed"]), "prompt": r["prompt"],
                                                  "sha": sha(os.path.join(a.src_root, r["video"]))} for r in src}}
    cp = os.path.join(a.record_dir, "viol_conf.json")
    if not os.path.exists(cp) and any(fn.endswith(".mp4") for t in types if os.path.isdir(os.path.join(a.results_dir, t))
                                      for fn in os.listdir(os.path.join(a.results_dir, t))):
        print(f"[b11_violate] {cp} 없이 {a.results_dir} 에 위반 mp4 가 있음 → 어느 설정인지 몰라 멈춤", file=sys.stderr); sys.exit(2)
    if os.path.exists(cp):
        old = json.load(open(cp))
        if old != conf:
            print(f"[b11_violate] {cp} 가 이번 설정과 다름 → 섞지 않고 멈춤", file=sys.stderr); sys.exit(2)
    else:
        tmp = cp + ".tmp"; json.dump(conf, open(tmp, "w"), indent=1); os.replace(tmp, cp)
    _write_csv(os.path.join(a.record_dir, "viol_src.csv"), ["video", "prompt_id", "seed", "prompt"],
               [[r["video"], r["prompt_id"], r["seed"], r["prompt"]] for r in src])
    for t in types:
        os.makedirs(os.path.join(a.results_dir, t), exist_ok=True); os.makedirs(os.path.join(a.record_dir, t), exist_ok=True)
        lst, cap = [], []
        for r in src:
            b = os.path.basename(r["video"])
            lst.append([b, r["prompt_id"], r["seed"], r["prompt"], r["video"]]); cap.append([b, r["prompt"]])
        _write_csv(os.path.join(a.record_dir, t, "list.csv"), ["video", "prompt_id", "seed", "prompt", "src"], lst)
        _write_csv(os.path.join(a.record_dir, t, "captions.csv"), ["video", "caption"], cap)
    todo = [r for r in src if any(not os.path.exists(os.path.join(a.results_dir, t, os.path.basename(r["video"]))) for t in types)]
    print(f"[b11_violate] 원본 {len(src)} × type {types} — 남은 원본 {len(todo)} (batch {a.batch_size})", flush=True)
    lp = os.path.join(a.record_dir, "viol_log.csv")
    if not os.path.exists(lp):
        _write_csv(lp, ["type", "video", "meta"], [])
    for i in range(0, len(todo), max(1, a.batch_size)):
        for r in todo[i:i + max(1, a.batch_size)]:
            fr, info = read_all(os.path.join(a.src_root, r["video"]))
            b = os.path.basename(r["video"])
            for t in types:
                out = os.path.join(a.results_dir, t, b)
                if os.path.exists(out):
                    continue
                v, meta = make(t, fr, a.frac)
                write_mp4(out, v, info["fps"])
                with open(lp, "a", newline="") as f:
                    csv.writer(f).writerow([t, b, json.dumps(meta)])
        print(f"[b11_violate] {min(i + a.batch_size, len(todo))}/{len(todo)}", flush=True)
    print("[b11_violate] 끝", flush=True)


if __name__ == "__main__":
    main()
