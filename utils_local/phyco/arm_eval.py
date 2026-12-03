"""[phyco] arm 평가 보조 (CPU).
  captions : gen.py 의 list.csv (video, prompt_id, seed, prompt) → videophy_eval 의 captions.csv (video = 파일 이름, caption)
  table    : arm 마다 VideoPhy (sa·pc 확률) · VideoPhy-2 (sa·pc 1–5) per-video csv → 표 (md·json)
             열: VideoPhy SA·PC (≥ 0.5 비율), VideoPhy-2 SA·PC 평균 (+ ≥ 4 비율), 각 arm − base 의 짝 차이 (같은 video 이름 = 같은 prompt·seed):
             bootstrap 95% CI (영상 재표집, --n_boot, seed 고정) + 부호 검정 p (양쪽, 동점 제외).
  python -m utils_local.phyco.arm_eval captions --list <gen out>/list.csv --out <record>/captions.csv
  python -m utils_local.phyco.arm_eval table --arm base=<vp.csv>,<vp2.csv> --arm sft=… --base base --out_dir <dir>
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np


def captions(a):
    rows = list(csv.DictReader(open(a.list, newline="")))
    if not rows:
        raise SystemExit(f"[arm_eval] 빈 list: {a.list}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption"])
        for r in rows:
            w.writerow([os.path.basename(r["video"]), r["prompt"]])
    os.replace(a.out + ".tmp", a.out)
    print(f"[Done] captions -> {a.out} ({len(rows)})")
    return 0


def read_vp(path):
    if not path or not os.path.isfile(path):
        return None
    out = {}
    for r in csv.DictReader(open(path, newline="")):
        try:
            sa, pc = float(r["sa"]), float(r["pc"])
        except (KeyError, ValueError):
            continue
        if math.isfinite(sa) and math.isfinite(pc):
            out[r["video"]] = (sa, pc)
    return out


def sign_p(d):
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return 1.0
    k = sum(x > 0 for x in d)
    from scipy.stats import binomtest
    return float(binomtest(k, n, 0.5).pvalue)


def boot(d, n_boot, seed):
    d = np.asarray(d, float)
    if len(d) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


METRICS_J = ("judge_r",)
METRICS = [("vp_sa", 0, 0, lambda v: float(v >= 0.5)), ("vp_pc", 0, 1, lambda v: float(v >= 0.5)),
           ("vp2_sa", 1, 0, float), ("vp2_pc", 1, 1, float), ("vp2_pc4", 1, 1, lambda v: float(v >= 4))]


def table(a):
    arms = {}
    for spec in a.arm:
        name, files = spec.split("=", 1)
        vp, vp2 = (files.split(",") + [""])[:2]
        arms[name] = (read_vp(vp), read_vp(vp2))
        if arms[name][0] is None:
            raise SystemExit(f"[arm_eval] {name}: VideoPhy csv 없음 ({vp})")
    if a.base not in arms:
        raise SystemExit(f"[arm_eval] base arm {a.base} 없음")
    for name, (vp, vp2) in arms.items():
        if vp2 is None:
            raise SystemExit(f"[arm_eval] {name}: VideoPhy-2 csv 없음")
    if a.expect:
        vids = sorted(os.path.basename(r["video"]) for r in csv.DictReader(open(a.expect, newline="")))
    else:
        vids = sorted(arms[a.base][0])
    for name, (vp, vp2) in arms.items():
        for bench, d in (("VideoPhy", vp), ("VideoPhy-2", vp2)):
            miss = [v for v in vids if v not in d]
            if miss:
                raise SystemExit(f"[arm_eval] {name} {bench}: 점수 없는·유한하지 않은 영상 {len(miss)} (예 {miss[:3]})")
    if not vids:
        raise SystemExit("[arm_eval] 영상이 없음")
    judge = {}
    for spec in a.judge:
        name, p = spec.split("=", 1)
        d, conds = {}, set()
        mj = os.path.join(os.path.dirname(p), "metrics.json")       # judge_eval 이 끝나며 쓴 cond = 지금 설정 (그 cond 의 유한한 점수만)
        want = json.load(open(mj)).get("cond") if os.path.isfile(mj) else None
        if want is None:
            raise SystemExit(f"[arm_eval] {name}: judge metrics.json (cond) 없음 — judge 단계를 먼저")
        for line in open(p):
            if line.endswith("\n"):
                x = json.loads(line)
                if x.get("cond") == want and isinstance(x.get("r"), (int, float)) and math.isfinite(x["r"]):
                    d[os.path.basename(x["id"])] = float(x["r"])
        miss = [v for v in vids if v not in d]
        if miss:
            raise SystemExit(f"[arm_eval] {name} judge 점수 없는 영상 {len(miss)}")
        judge[name] = d
    res = {"n_videos": len(vids), "arms": {}}
    for name, src in arms.items():
        row = {}
        for key, si, col, f in METRICS:
            d = src[si]
            if d is None or any(v not in d for v in vids):
                row[key] = None; continue
            vals = [f(d[v][col]) for v in vids]
            row[key] = float(np.mean(vals))
            if name != a.base:
                bd = arms[a.base][si]
                if bd is not None and all(v in bd for v in vids):
                    diff = [x - f(bd[v][col]) for x, v in zip(vals, vids)]
                    row[key + "_diff"] = float(np.mean(diff)); row[key + "_ci"] = boot(diff, a.n_boot, a.seed); row[key + "_p"] = sign_p(diff)
        if name in judge:
            jv = [judge[name][v] for v in vids]; row["judge_r"] = float(np.mean(jv))
            if name != a.base and a.base in judge:
                diff = [x - judge[a.base][v] for x, v in zip(jv, vids)]
                row["judge_r_diff"] = float(np.mean(diff)); row["judge_r_ci"] = boot(diff, a.n_boot, a.seed); row["judge_r_p"] = sign_p(diff)
        res["arms"][name] = row
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "table.json.tmp"), "w") as f:
        json.dump(res, f, indent=1)
    os.replace(os.path.join(a.out_dir, "table.json.tmp"), os.path.join(a.out_dir, "table.json"))
    fmt = lambda x: "—" if x is None else f"{x:.3f}"
    lines = [f"n = {len(vids)} 영상 (같은 prompt·seed). 차이 = arm − {a.base}, [bootstrap 95% CI], p = 부호 검정 (양쪽).", "",
             "| arm | VideoPhy SA | VideoPhy PC | VideoPhy-2 SA | VideoPhy-2 PC | VideoPhy-2 PC≥4 | judge r (학습 reward) |", "|---|---|---|---|---|---|---|"]
    for name, row in res["arms"].items():
        cells = []
        for key in [m[0] for m in METRICS] + list(METRICS_J):
            c = fmt(row.get(key))
            if key + "_diff" in row:
                ci = row[key + "_ci"]; p = row[key + "_p"]
                c += f" ({row[key + '_diff']:+.3f} [{fmt(ci[0])}, {fmt(ci[1])}], p={p:.3g}{'*' if p < 0.05 else ''})"
            cells.append(c)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    open(os.path.join(a.out_dir, "table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[Done] table -> {a.out_dir}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("captions"); c.add_argument("--list", required=True); c.add_argument("--out", required=True)
    t = sub.add_parser("table"); t.add_argument("--arm", action="append", required=True); t.add_argument("--base", default="base")
    t.add_argument("--expect", default="", help="captions.csv: 이 영상 전부가 모든 arm·평가에 있어야 함 (없으면 멈춤)")
    t.add_argument("--judge", action="append", default=[], help="arm=<judge_eval scores.jsonl> (reward hacking 점검: judge r 평균·차이)")
    t.add_argument("--out_dir", required=True); t.add_argument("--n_boot", type=int, default=10000); t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rp = os.path.realpath(a.out if a.cmd == "captions" else a.out_dir)
    allow = [os.path.realpath("workdir")] + [os.path.realpath(d) for d in os.environ.get("PHYCO_EXTRA_OUT", "").split(":") if d]   # 시험용 tmp 만
    if not any((rp + os.sep).startswith(x + os.sep) for x in allow):
        raise SystemExit(f"[arm_eval] 출력은 workdir/ 아래만: {rp}")
    return captions(a) if a.cmd == "captions" else table(a)


if __name__ == "__main__":
    sys.exit(main())
