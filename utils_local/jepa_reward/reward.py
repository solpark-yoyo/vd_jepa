"""reward → 학습 가중치 (CPU). prompt 안에서 비교 (prompt 마다 쉬운·어려운 장면이 섞여 score 크기가 달라서).

  B3 (--mode score):        r = JEPA-SCORE(v)
  B4 (--mode contrastive):  r = JEPA-SCORE(v) − JEPA-SCORE(shuffle(v))   (같은 video 의 frame 순서를 섞은 판 = 물리 위반 짝)
  z = prompt 안 표준화 (video 가 하나면 0), w = softmax(sign · z / beta) × (prompt 안 video 수)  → prompt 안 평균 1.
  sign: B2 의 reward_sign (예 판정일 때 +1/−1). B2 가 '예' 가 아니면 1 로 두고 기록만 (설계 가정: score 가 클수록 좋다).
출력 csv: video, prompt_id, seed, score, score_shuffle, reward, z, weight  (+ 같은 이름 .json 요약)."""
import argparse
import csv
import json
import math
import os


def read_scores(path):
    out = {}
    if not path or not os.path.exists(path):
        return out
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        v = r.get("score")
        if v is not None and math.isfinite(v):
            out[r["id"]] = float(v)
    return out


def softmax_n(logits):
    """len·softmax. 보통은 exp 를 그대로 (2026-11-17 전 판과 bit 까지 같아 weights_sha·끝난 LoRA 의 conf 가 그대로),
    넘치면 (OverflowError·inf) 최댓값을 뺀 안정판 (수학적으로 같은 값)."""
    try:
        e = [math.exp(x) for x in logits]
        s = sum(e)
        w = [len(logits) * x / s for x in e]
        if not (math.isfinite(s) and s > 0 and all(math.isfinite(x) for x in w)):
            raise OverflowError
        return w
    except OverflowError:                                  # n·x 가 넘치는 경우까지 (Codex r2)
        m = max(logits)
        e = [math.exp(x - m) for x in logits]
        s = sum(e)
        w = [len(logits) * (x / s) for x in e]
    if not all(math.isfinite(x) for x in w):
        raise SystemExit(f"[reward] 가중치가 유한하지 않음: {w[:5]}")
    return w


def check_beta(beta, sign):
    if not (math.isfinite(beta) and beta > 0):
        raise SystemExit(f"[reward] beta 는 유한한 양수여야 함: {beta}")
    if not math.isfinite(sign):
        raise SystemExit(f"[reward] sign 이 유한하지 않음: {sign}")


def weights(rows, beta=1.0, sign=1.0):
    check_beta(beta, sign)
    by = {}
    for r in rows:
        by.setdefault(r["prompt_id"], []).append(r)
    for g in by.values():
        rs = [r["reward"] for r in g]
        m = sum(rs) / len(rs)
        sd = math.sqrt(sum((x - m) ** 2 for x in rs) / len(rs))
        for r in g:
            r["z"] = (r["reward"] - m) / sd if sd > 0 else 0.0
        for r, x in zip(g, softmax_n([sign * r["z"] / beta for r in g])):
            r["weight"] = x
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="gen 의 list.csv"); ap.add_argument("--scores", required=True)
    ap.add_argument("--scores_shuffle", default="", help="contrastive: --transform shuffle 로 잰 scores.jsonl")
    ap.add_argument("--mode", default="score", choices=["score", "contrastive"]); ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--sign", type=float, default=1.0); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sc, sh = read_scores(a.scores), read_scores(a.scores_shuffle)
    rows, miss = [], []
    for r in csv.DictReader(open(a.list)):
        v = r["video"]
        if v not in sc or (a.mode == "contrastive" and v not in sh):
            miss.append(v); continue
        rew = sc[v] - sh[v] if a.mode == "contrastive" else sc[v]
        rows.append({"video": v, "prompt_id": r["prompt_id"], "seed": r["seed"], "score": sc[v], "score_shuffle": sh.get(v, ""),
                     "reward": rew})
    if miss:
        raise SystemExit(f"[reward] score 없는 video {len(miss)} 개 (측정을 마저): {miss[:3]}")
    weights(rows, a.beta, a.sign)
    cols = ["video", "prompt_id", "seed", "score", "score_shuffle", "reward", "z", "weight"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    summ = {"mode": a.mode, "beta": a.beta, "sign": a.sign, "n": len(rows),
            "weight_min": min(r["weight"] for r in rows), "weight_max": max(r["weight"] for r in rows)}
    json.dump(summ, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(f"[reward] {a.mode}: video {len(rows)}, weight {summ['weight_min']:.3f}–{summ['weight_max']:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
