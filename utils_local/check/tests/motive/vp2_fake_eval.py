"""vp2_retry 시험용 가짜 videophy_eval (CPU): record csv 에 유효 점수 (0–5; videophy_eval 과 같이 0 도 유효) 가 없는 영상만 '평가'.
영상 이름에 hard → 늘 0 (파싱 실패), flaky → 첫 평가만 0, 그 밖 → 4."""
import argparse
import csv
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    for k in ("--bench", "--videos", "--captions", "--eval_dir", "--record_dir", "--ckpt", "--batch_size", "--num_gpus"):
        ap.add_argument(k, default="")
    a = ap.parse_args()
    os.makedirs(a.record_dir, exist_ok=True); os.makedirs(a.eval_dir, exist_ok=True)
    caps = [(os.path.join(a.videos, r["video"]), r["caption"]) for r in csv.DictReader(open(a.captions))]
    cp = os.path.join(a.record_dir, "fake_calls.json")
    calls = json.load(open(cp)) if os.path.exists(cp) else {}
    score = {}
    for t in ("sa", "pc"):
        p = os.path.join(a.record_dir, f"videophy2_{t}.csv")
        rows = list(csv.reader(open(p))) if os.path.exists(p) else [["", "videopath", "caption", "score"]]
        have = {r[1]: float(r[3]) for r in rows[1:]}
        for vp, c in caps:
            if vp not in have:
                n = calls.get(f"{t}:{vp}", 0) + 1; calls[f"{t}:{vp}"] = n
                name = os.path.basename(vp)
                x = 0.0 if ("hard" in name or ("flaky" in name and n == 1)) else 4.0
                rows.append([str(len(rows)), vp, c, str(x)]); have[vp] = x
        csv.writer(open(p, "w", newline="")).writerows(rows)
        score[t] = have
    json.dump(calls, open(cp, "w"))
    with open(os.path.join(a.eval_dir, "videophy2_per_video.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
        for vp, c in caps:
            w.writerow([os.path.basename(vp), c, score["sa"][vp], score["pc"][vp]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
