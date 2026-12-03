"""[motive] VideoPhy-2 파싱 실패 (점수 0, 또는 1–5 밖) 영상만 다시 평가하는 wrapper (Codex r3) — videophy_eval 은 고치지 않음.

  python -m utils_local.motive.vp2_retry [--max_retry 2] -- <utils_local.physbench.videophy_eval 인자 그대로 (--bench videophy2 … --eval_dir … --record_dir …)>
하는 것: videophy_eval 을 그대로 부름 → <eval_dir>/videophy2_per_video.csv 에서 sa·pc 가 1–5 밖인 (영상, task) 를 찾음 →
  <record_dir>/videophy2_{sa,pc}.csv (와 shard_s*of*/ 의 같은 파일) 에서 그 영상·task 의 줄을 모두 지움 (Codex r5: 옛 유효 줄이 남으면
  videophy_eval 이 재평가를 건너뜀 → 지운 뒤 다시 잰 마지막 회차 점수만 per_video·표에 들어감) (지운 줄은 videophy2_retry_removed.csv 에 남김)
  → 같은 명령으로 다시 (videophy_eval 은 유효 점수가 없는 영상만 다시 잼; 실패 영상만 모여 batch 구성이 달라짐). 최대 --max_retry 번.
  그래도 남으면 목록을 찍고 <record_dir>/videophy2_retry.json 에 남김 (exit 0; 표 (motive.table) 가 그 영상 목록을 알리며 멈춤).
--bench videophy (VideoPhy 1) 이면 그냥 한 번 부름.
"""
import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys

EVAL_MODULE = "utils_local.physbench.videophy_eval"
LO, HI = 1.0, 5.0


def bad_videos(per_video):
    """{task: set(video 파일 이름)} — 점수가 1–5 밖 (0 = 공식 inference 의 파싱 실패 기본값) 이거나 읽을 수 없음."""
    out = {"sa": set(), "pc": set()}
    if not os.path.isfile(per_video):
        return out
    for r in csv.DictReader(open(per_video, newline="")):
        for t in ("sa", "pc"):
            try:
                x = float(r[t])
            except (KeyError, TypeError, ValueError):
                x = float("nan")
            if not (math.isfinite(x) and LO <= x <= HI):
                out[t].add(os.path.basename(r["video"]))
    return out


def invalidate(record_dir, bad):
    """record csv (pandas to_csv: index, videopath, caption, score) 에서 bad 영상의 1–5 밖 줄을 지움 → 지운 수."""
    n = 0
    dirs = [record_dir] + sorted(glob.glob(os.path.join(glob.escape(record_dir), "shard_s*of*")))
    log = os.path.join(record_dir, "videophy2_retry_removed.csv")
    for d in dirs:
        for t in ("sa", "pc"):
            p = os.path.join(d, f"videophy2_{t}.csv")
            if not bad[t] or not os.path.isfile(p):
                continue
            keep, drop = [], []
            for r in csv.reader(open(p, newline="")):      # 실패 영상의 그 task 줄은 점수와 무관하게 모두 (옛 유효 줄이 남아 재평가를 건너뛰지 않게; Codex r5)
                hit = len(r) > 3 and r[1] != "videopath" and os.path.basename(r[1]) in bad[t]
                (drop if hit else keep).append(r)
            if drop:
                tmp = f"{p}.tmp.{os.getpid()}"
                with open(tmp, "w", newline="") as f:
                    csv.writer(f).writerows(keep)
                os.replace(tmp, p)
                with open(log, "a", newline="") as f:
                    csv.writer(f).writerows([[d, t] + r for r in drop])
                n += len(drop)
    return n


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("[vp2_retry] 꼴: vp2_retry [--max_retry 2] -- <videophy_eval 인자>")
    k = argv.index("--")
    ap = argparse.ArgumentParser(); ap.add_argument("--max_retry", type=int, default=2); ap.add_argument("--eval_module", default=EVAL_MODULE)
    a = ap.parse_args(argv[:k]); rest = argv[k + 1:]
    sp = argparse.ArgumentParser(add_help=False)
    sp.add_argument("--bench", required=True); sp.add_argument("--eval_dir", required=True); sp.add_argument("--record_dir", required=True)
    e, _ = sp.parse_known_args(rest)
    from utils_local.motive.outpath import check_out
    check_out(e.record_dir, "vp2_retry"); check_out(e.eval_dir, "vp2_retry")   # record csv 를 고치므로 ROOT/workdir·ckpt 아래만 (Codex r4)
    cmd = [sys.executable, "-m", a.eval_module] + rest
    rc = subprocess.call(cmd)
    if rc or e.bench != "videophy2":
        return rc
    hist = []
    for attempt in range(a.max_retry + 1):
        bad = bad_videos(os.path.join(e.eval_dir, "videophy2_per_video.csv"))
        nb = sorted(bad["sa"] | bad["pc"])
        hist.append({"attempt": attempt, "bad_sa": sorted(bad["sa"]), "bad_pc": sorted(bad["pc"])})
        if not nb or attempt == a.max_retry:
            break
        n = invalidate(e.record_dir, bad)
        print(f"[vp2_retry] 파싱 실패 영상 {len(nb)} 개 (예 {nb[:3]}) → record 줄 {n} 개 지우고 다시 평가 ({attempt + 1}/{a.max_retry})", flush=True)
        rc = subprocess.call(cmd)
        if rc:
            return rc
    left = hist[-1]["bad_sa"] + [v for v in hist[-1]["bad_pc"] if v not in hist[-1]["bad_sa"]]
    os.makedirs(e.record_dir, exist_ok=True)
    tmp = os.path.join(e.record_dir, f"videophy2_retry.json.tmp.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump({"max_retry": a.max_retry, "history": hist, "still_bad": left}, f, indent=1)
    os.replace(tmp, os.path.join(e.record_dir, "videophy2_retry.json"))
    if left:
        print(f"[vp2_retry] {a.max_retry} 번 다시 평가해도 파싱 실패 {len(left)} 개: {left} → 표 (motive.table) 는 이 영상들 때문에 멈춤", flush=True)
    else:
        print("[vp2_retry] 파싱 실패 없음", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
