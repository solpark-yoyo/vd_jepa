"""LoRA 학습 loss 곡선 (CPU, PIL; matplotlib 없음): train_log.csv → loss_curve.png + loss_curve.json (train_log.csv 옆).

  python -m utils_local.jepa_reward.plot_loss --log <lora 폴더 또는 train_log.csv> [--log …] [--arm 이름 …] \
      [--id B5 --name "VJS LoRA 영상 PGML 평가"] [--copy_to <TODO 결과 폴더>] [--force]
  - train.py (B3·B4·B5 reward-weighted flow matching): subplot = loss (가중), loss_unweighted, σ (step 마다 무작위; loss 가 σ 에 크게 따라 흔들림)
  - draft.py (B3b·B5 vjs_draft, DRaFT): subplot = loss = −S_k (근사 VJS 를 올리는 학습 → 작을수록 좋음), grad norm (clip 전)
  - aux.py (B3c, base + λ·VJS): subplot = total, base, vjs = −S_k, λ
  - lora_train/train.py (B9, 열 terms): subplot = total, base, 보조 항 (vjs = −S_k 또는 trd = VideoREPA TRD), λ (보조 항 없으면 base, σ)
  - 모든 loss 는 "작을수록 좋음" 쪽 (그림 제목에 적음). 점 = step 별 raw, 선 = 이동 평균 (--win, 기본 5).
  - json: loss 열마다 steps, first10_mean (처음 10 %, 적어도 1 step), last10_mean, decreased (step < 5 면 null = 판단 불가), spearman_step.
  - --copy_to: png·json 을 그 폴더에 loss_curve[_<arm>].{png,json} 로 복사. png 가 train_log 보다 새 것이면 다시 그리지 않음 (--force 로 다시).
  - train.py·draft.py 는 step 마다 이 plot 을 불러 train_log 옆 그림을 갱신 (학습 중에도 볼 수 있음)."""
import argparse
import csv
import json
import os
import shutil

from PIL import Image, ImageDraw, ImageFont

MIN_STEPS = 5


def font(size):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(p, size) if os.path.exists(p) else ImageFont.load_default()


def moving(xs, win):
    return [sum(xs[max(0, i - win + 1): i + 1]) / len(xs[max(0, i - win + 1): i + 1]) for i in range(len(xs))]


def spearman(x, y):
    if len(x) < 3:
        return None
    def rank(v):                                           # 동점은 평균 순위 (상수 열 → 분산 0 → None)
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); k = 0
        while k < len(o):
            m = k
            while m + 1 < len(o) and v[o[m + 1]] == v[o[k]]:
                m += 1
            for j in range(k, m + 1):
                r[o[j]] = (k + m) / 2
            k = m + 1
        return r
    rx, ry = rank(x), rank(y); n = len(x); mx, my = sum(rx) / n, sum(ry) / n
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / den if den else None


def mean_of(cell):
    v = [float(x) for x in str(cell).split()]
    return sum(v) / len(v)


def read(log):
    rows = list(csv.DictReader(open(log)))
    steps = [int(r["step"]) for r in rows]
    if rows and "terms" in rows[0]:                        # lora_train (B9: base · aprx_vjs_loss · repa · vjs_rw · vjs_draft)
        names = rows[0]["terms"].split()
        aux = names[1] if len(names) > 1 else None
        lab = {"vjs": "vjs = −S_k (근사 VJS)", "trd": "trd = VideoREPA TRD loss"}
        ls = {"base (flow matching)": [float(r["base"]) for r in rows]}
        if aux:
            ls = {f"total = base + λ·{aux}": [float(r["total"]) for r in rows], **ls,
                  lab.get(aux, aux): [float(r["aux"]) for r in rows]}
        low = {"λ": [float(r["lambda"]) for r in rows]} if aux else {"σ (step 마다 무작위)": [mean_of(r["sigma"]) for r in rows]}
        return "lora_train", steps, ls, low
    if rows and "lambda" in rows[0]:                       # aux.py (B3c: base + λ·VJS)
        return "aux", steps, {"total = base + λ·vjs": [float(r["total"]) for r in rows], "base (flow matching)": [float(r["base"]) for r in rows],
                              "vjs = −S_k": [float(r["vjs"]) for r in rows]}, {"λ (grad-norm 비율)": [float(r["lambda"]) for r in rows]}
    if rows and "S_k" in rows[0]:                          # draft.py: 실제 목적 = −sign·S_k (sign 은 train_conf.json, 없으면 +1)
        sign = 1.0
        cp = os.path.join(os.path.dirname(log), "train_conf.json")
        if os.path.exists(cp):
            sign = float(json.load(open(cp)).get("sign", 1.0))
        lab = "loss = −S_k (DRaFT)" if sign == 1.0 else f"loss = −sign·S_k (DRaFT, sign {sign:g})"
        return "draft", steps, {lab: [-sign * mean_of(r["S_k"]) for r in rows]}, {"grad norm (clip 전)": [float(r["grad_norm"]) for r in rows]}
    return "train", steps, {"loss (가중, reward-weighted)": [float(r["loss"]) for r in rows],
                            "loss_unweighted": [float(r["loss_unweighted"]) for r in rows]}, {"σ (step 마다 무작위)": [mean_of(r["sigma"]) for r in rows]}


def summarize(steps, ys):
    n = len(ys); k = max(1, n // 10)
    first, last = sum(ys[:k]) / k, sum(ys[-k:]) / k
    return {"steps": n, "first10_mean": first, "last10_mean": last,
            "decreased": (last < first) if n >= MIN_STEPS else None, "spearman_step": spearman(steps, ys)}


def panel(dr, box, steps, ys, color, win, title):
    x0, y0, x1, y1 = box; pad = 34
    dr.rectangle(box, outline=(205, 205, 205))
    dr.text((x0 + 8, y0 + 5), title, fill=(25, 25, 25), font=font(13))
    lo, hi = min(ys), max(ys)
    if hi == lo:
        hi, lo = hi + 1e-6, lo - 1e-6
    X = lambda s: x0 + pad + (s - steps[0]) / max(1, steps[-1] - steps[0]) * (x1 - x0 - 2 * pad)
    Y = lambda v: y1 - pad + 6 - (v - lo) / (hi - lo) * (y1 - y0 - 2 * pad - 14)
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        dr.line([(x0 + pad, Y(v)), (x1 - pad, Y(v))], fill=(236, 236, 236))
        dr.text((x0 + 2, Y(v) - 6), f"{v:.3g}", fill=(95, 95, 95), font=font(10))
    dr.text((x0 + pad, y1 - 15), f"step {steps[0]}", fill=(95, 95, 95), font=font(10))
    dr.text((x1 - pad - 52, y1 - 15), f"step {steps[-1]}", fill=(95, 95, 95), font=font(10))
    for s, v in zip(steps, ys):
        dr.ellipse([X(s) - 2.5, Y(v) - 2.5, X(s) + 2.5, Y(v) + 2.5], fill=color)
    if len(ys) > 1:
        dr.line([(X(s), Y(v)) for s, v in zip(steps, moving(ys, win))], fill=color, width=2)


def plot(log, arm="", tid="", name="", win=5, force=False):
    log = log if log.endswith(".csv") else os.path.join(log, "train_log.csv")
    if not os.path.exists(log):
        return None
    out = os.path.join(os.path.dirname(log), "loss_curve")
    tc = os.path.join(os.path.dirname(log), "train_conf.json")
    newest = max(os.path.getmtime(log), os.path.getmtime(tc) if os.path.exists(tc) else 0)
    if not force and os.path.exists(out + ".png") and os.path.exists(out + ".json") and os.path.getmtime(out + ".png") >= newest:
        return out, json.load(open(out + ".json"))
    kind, steps, losses, lower = read(log)
    if not steps:
        return None
    subs = [(k, v, [(36, 87, 197), (200, 110, 30), (60, 150, 80)][i % 3]) for i, (k, v) in enumerate(losses.items())] + \
           [(k, v, (120, 120, 120)) for k, v in lower.items()]
    W, ph = 900, 210; H = 46 + ph * len(subs) + 10
    im = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(im)
    head = (f"{tid}: {name} · " if tid else "") + (f"arm {arm} · " if arm else "") + f"{ {'draft': 'DRaFT', 'aux': 'base + λ·VJS LoRA', 'lora_train': 'B9 lora_train'}.get(kind, 'reward-weighted LoRA')} · {len(steps)} step"
    dr.text((10, 6), head, fill=(0, 0, 0), font=font(14))
    note = "loss 는 작을수록 좋음 (DRaFT: loss = −S_k)" + (f" · step {len(steps)} 개: 수 적음, 판단 불가" if len(steps) < MIN_STEPS else "") + \
           f" · 점 = raw, 선 = 이동 평균 {win}"
    dr.text((10, 26), note, fill=(150, 40, 30) if len(steps) < MIN_STEPS else (80, 80, 80), font=font(11))
    for j, (k, ys, c) in enumerate(subs):
        panel(dr, (10, 46 + ph * j, W - 10, 46 + ph * (j + 1) - 6), steps, ys, c, win, k)
    im.save(out + ".png")
    res = {"todo": tid, "name": name, "arm": arm, "kind": kind, "log": log, "direction": "lower is better",
           "losses": {k: summarize(steps, v) for k, v in losses.items()}}
    main_key = next(iter(losses))
    res["loss_decreased"] = res["losses"][main_key]["decreased"]
    json.dump(res, open(out + ".json", "w"), ensure_ascii=False, indent=1)
    return out, res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True); ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--id", default=""); ap.add_argument("--name", default=""); ap.add_argument("--copy_to", default="")
    ap.add_argument("--win", type=int, default=5); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for i, lg in enumerate(a.log):
        arm = a.arm[i] if i < len(a.arm) else ""
        r = plot(lg, arm, a.id, a.name, a.win, a.force)
        if not r:
            print(f"[plot_loss] {lg}: train_log 없음, 건너뜀"); continue
        out, res = r
        if a.copy_to:
            os.makedirs(a.copy_to, exist_ok=True)
            for ext in (".png", ".json"):
                shutil.copy2(out + ext, os.path.join(a.copy_to, f"loss_curve{'_' + arm if arm else ''}{ext}"))
        k, s = next(iter(res["losses"].items()))
        d = {True: "감소", False: "감소 안 함", None: "판단 불가 (step 적음)"}[s["decreased"]]
        print(f"[plot_loss] {out}.png ({arm or '-'}): {k} {s['first10_mean']:.4g} → {s['last10_mean']:.4g}, {s['steps']} step, {d}")


if __name__ == "__main__":
    main()
