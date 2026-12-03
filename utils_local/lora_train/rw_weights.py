"""B9 vjs_rw · vjs_rw_contrastive 의 학습 가중치 (CPU). 학습 data = 실제 OpenVid clip latent (aux_data) 이므로 reward 도 그 clip 자체의 정확 VJS.

  ① list:    python -m utils_local.lora_train.rw_weights list --data <aux_data 폴더> --clips <clip csv> --group all --out <rw>/list.csv
             → video (clip csv 의 path, ROOT 기준), stem, prompt_id  (학습 stem 순서 = manifest)
  ② (shell)  jepa_score.measure --data_root ROOT --list <rw>/list.csv --window start --T JT --stride JSTRIDE [--transform shuffle]
             (window start: aux_data 가 쓰는 앞 T frame 안에서 잼 = LoRA 가 보는 frame 과 같은 구간)
  ③ weights: python -m utils_local.lora_train.rw_weights weights --list <rw>/list.csv --scores <jsonl> [--scores_shuffle <jsonl>]
             --mode score|contrastive --beta 1 --sign 1 --out <rw>/weights_<mode>.csv
             → stem, video, prompt_id, score, score_shuffle, reward, z, weight (+ .json 요약); 쓰기는 tmp → rename.
가중치 꼴 = B3·B4 (jepa_reward/reward.weights 를 그대로 부름): r = VJS(v) (score) 또는 VJS(v) − VJS(shuffle v) (contrastive),
  z = 그룹 안 표준화 (그룹에 clip 하나면 0), w = n_g · softmax_g(sign·z/β).
그룹 (--group): all (기본) = 학습 clip 전체가 한 그룹 / caption = 같은 caption 끼리. OpenVid clip 은 caption 이 clip 마다 달라
  caption 그룹이면 모든 그룹이 clip 하나 → z = 0 → w = 1 (= base 와 같음). 그래서 B9 는 all.
clip csv 의 path·caption 은 manifest 의 src (aux_data 의 원 clip 지문) 와 같아야 함. 점수가 없는 학습 clip 이 하나라도 있으면 멈춤 (측정을 마저). 이어 하기: 측정은 measure 가 video 단위로, 이 단계는 결정적이라 매번 다시 씀."""
import argparse
import csv
import hashlib
import json
import os

from utils_local.jepa_reward.reward import read_scores, weights as reward_weights


def _write_csv(path, cols, rows):
    tmp = f"{path}.tmp.{os.getpid()}"            # 여러 method 가 동시에 써도 임시 파일이 겹치지 않게
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def make_list(data, clips, group, out):
    man = json.load(open(os.path.join(data, "manifest.json")))
    stems = man["stems"]
    if not stems:
        raise SystemExit(f"[rw_weights] {data} 에 학습 clip 이 없음")
    src = man.get("src") or {}
    by = {}
    for r in csv.DictReader(open(clips)):
        by.setdefault(os.path.splitext(os.path.basename(r["path"]))[0], []).append(r)
    rows = []
    for s in stems:
        rs = by.get(s, [])
        if len(rs) != 1:
            raise SystemExit(f"[rw_weights] stem {s}: clip csv 에 {len(rs)} 줄 (하나여야 함)")
        cap = rs[0].get("caption", "")
        fp = src.get(s)                                       # aux_data 가 latent 를 만든 원 clip 과 같은지 (Codex r1: 같은 stem 의 다른 clip 방지)
        if not fp or fp.get("path") != rs[0]["path"] or fp.get("caption_sha") != hashlib.sha256(cap.encode()).hexdigest()[:16]:
            raise SystemExit(f"[rw_weights] stem {s}: clip csv 의 path·caption 이 manifest src 와 다름 ({fp} vs {rs[0]['path']})")
        pid = "all" if group == "all" else "cap_" + hashlib.sha256(cap.encode()).hexdigest()[:12]
        rows.append({"video": rs[0]["path"], "stem": s, "prompt_id": pid})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    _write_csv(out, ["video", "stem", "prompt_id"], rows)
    print(f"[rw_weights] list: clip {len(rows)} (group {group}) -> {out}")
    return rows


def _cond(scores):
    p = os.path.join(os.path.dirname(os.path.abspath(scores)), "condition.json")
    return json.load(open(p)) if os.path.exists(p) else None


def check_measure(scores, scores_shuffle, mode):
    """측정 조건 (jepa_score.measure 의 condition.json) 확인: score 는 transform none, shuffle 은 transform shuffle, 나머지는 같아야 함 (Codex r2)."""
    c = _cond(scores)
    if c is not None and c.get("transform", "none") != "none":
        raise SystemExit(f"[rw_weights] {scores}: transform {c.get('transform')} (none 이어야 함)")
    if mode != "contrastive":
        return
    if os.path.abspath(scores) == os.path.abspath(scores_shuffle):
        raise SystemExit("[rw_weights] --scores 와 --scores_shuffle 이 같은 파일")
    h = _cond(scores_shuffle)
    if h is not None and h.get("transform") != "shuffle":
        raise SystemExit(f"[rw_weights] {scores_shuffle}: transform {h.get('transform')} (shuffle 이어야 함)")
    if c is not None and h is not None:
        diff = {k: (c.get(k), h.get(k)) for k in set(c) | set(h) if k not in ("transform", "transform_seed") and c.get(k) != h.get(k)}
        if diff:
            raise SystemExit(f"[rw_weights] score·shuffle 측정 조건이 다름: {diff}")


def make_weights(lst, scores, scores_shuffle, mode, beta, sign, out):
    check_measure(scores, scores_shuffle, mode)
    sc, sh = read_scores(scores), read_scores(scores_shuffle)
    rows, miss = [], []
    for r in csv.DictReader(open(lst)):
        v = r["video"]
        if v not in sc or (mode == "contrastive" and v not in sh):
            miss.append(v); continue
        rew = sc[v] - sh[v] if mode == "contrastive" else sc[v]
        rows.append({"stem": r["stem"], "video": v, "prompt_id": r["prompt_id"], "score": sc[v], "score_shuffle": sh.get(v, ""), "reward": rew})
    if miss or not rows:
        raise SystemExit(f"[rw_weights] 점수 없는 학습 clip {len(miss)} 개 (측정을 마저): {miss[:3]}")
    reward_weights(rows, beta, sign)
    cols = ["stem", "video", "prompt_id", "score", "score_shuffle", "reward", "z", "weight"]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    _write_csv(out, cols, rows)
    summ = {"mode": mode, "beta": beta, "sign": sign, "n": len(rows), "groups": len({r["prompt_id"] for r in rows}),
            "weight_min": min(r["weight"] for r in rows), "weight_max": max(r["weight"] for r in rows),
            "weights": {r["stem"]: r["weight"] for r in rows}}
    jp = os.path.splitext(out)[0] + ".json"
    tmp = f"{jp}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(summ, f, indent=1)
    os.replace(tmp, jp)
    print(f"[rw_weights] {mode}: clip {len(rows)}, 그룹 {summ['groups']}, weight {summ['weight_min']:.3f}–{summ['weight_max']:.3f} -> {out}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("list")
    a1.add_argument("--data", required=True); a1.add_argument("--clips", required=True)
    a1.add_argument("--group", default="all", choices=["all", "caption"]); a1.add_argument("--out", required=True)
    a2 = sp.add_parser("weights")
    a2.add_argument("--list", required=True); a2.add_argument("--scores", required=True); a2.add_argument("--scores_shuffle", default="")
    a2.add_argument("--mode", default="score", choices=["score", "contrastive"]); a2.add_argument("--beta", type=float, default=1.0)
    a2.add_argument("--sign", type=float, default=1.0); a2.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        make_list(a.data, a.clips, a.group, a.out)
    else:
        if a.mode == "contrastive" and not a.scores_shuffle:
            raise SystemExit("[rw_weights] contrastive 는 --scores_shuffle 이 필요")
        make_weights(a.list, a.scores, a.scores_shuffle, a.mode, a.beta, a.sign, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
