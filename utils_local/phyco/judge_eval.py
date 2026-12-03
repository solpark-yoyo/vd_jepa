"""[phyco] judge 점수 매기기 + 지표. 두 쓰임:
  (a) items 평가: --items <items.jsonl> --split eval → 항목마다 r = ζ_yes − ζ_no → <out>/scores.jsonl, <out>/metrics.json
      지표 (source/kind 마다): acc (r > 0 ↔ label 1), AUC, n; vp2 pc (+pc_mid) 는 r 와 human PC 의 Spearman ρ. 모두 bootstrap 95% CI
      (--n_boot, group 단위 재표집, seed 고정).
  (b) 영상 폴더 점수: --video_dir <dir> (*.mp4) → 영상마다 PC_QUESTION 의 r → <out>/scores.jsonl (S2 reward hacking 점검·BoN 용).
  --lora 없으면 zero-shot (base Qwen2.5-VL).
batch: --batch_size 개 영상을 한 forward. 이어 하기: scores.jsonl 에 있는 id (같은 cond) 는 건너뜀. 끊긴 마지막 줄은 버림.
--num_gpus N: 항목 자리 k → shard (k // batch_size) % N (common/shard.py; batch 구성이 N = 1 과 같음), 끝나면 merge_jsonl.
  bf16 판정은 batch 모양에 조금 달라질 수 있어 batch 를 통째로 한 shard 에 둠 → N 과 무관하게 같은 값.
cond (scores.jsonl 줄마다 "cond"): ckpt 지문·lora 지문·n_frames·rh·rw + 줄마다 "fp" (영상 내용·질문·aug·label) — 다르면 같은 id 라도
  다시 매김 (섞지 않게 --out 을 나누는 것이 원칙). 이어 쓰기 전 끊긴 마지막 줄은 잘라 냄.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

from utils_local.common import shard as SH
from utils_local.phyco import qwen_judge as QJ
from utils_local.phyco.judge_train import apply_aug


def lora_fp(p):
    """peft adapter 폴더 지문: adapter_config.json + 가중치 (safetensors 또는 bin). 없으면 멈춤 (다른 adapter 와 섞이지 않게)."""
    if not p:
        return "none"
    from utils_local.jepa_reward.wan import file_fp
    cfg = os.path.join(p, "adapter_config.json")
    w = [os.path.join(p, f) for f in ("adapter_model.safetensors", "adapter_model.bin") if os.path.isfile(os.path.join(p, f))]
    if not (os.path.isfile(cfg) and w):
        raise SystemExit(f"[judge] LoRA adapter 폴더가 아님 (adapter_config.json·adapter_model.* 필요): {p}")
    return hashlib.sha256(json.dumps([file_fp(cfg), file_fp(w[0]), os.path.basename(w[0])]).encode()).hexdigest()[:16]


def item_fp(x):
    """항목 지문: 영상 (qwen_judge.vid_fp) + 질문·aug·label·pc·group·source·kind → 같은 id 의 입력·메타가 바뀌면 다시 매김."""
    return hashlib.sha256(json.dumps([QJ.vid_fp(x["video"]), x["question"], x.get("aug", "none"), x.get("label"), x.get("pc"),
                                      x.get("group"), x.get("source"), x.get("kind")]).encode()).hexdigest()[:16]


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); allv = np.concatenate([pos, neg])
    # 평균 rank (동점 처리)
    from scipy.stats import rankdata
    ranks = rankdata(allv)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(x, y):
    from scipy.stats import spearmanr
    if len(x) < 3:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def boot_ci(rows, fn, n_boot, seed):
    """rows: 항목 목록 (group 키 있음). group 단위로 재표집 → fn(rows) 의 2.5·97.5 %."""
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        v = fn([r for i in pick for r in groups[keys[i]]])
        if math.isfinite(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def metrics(rows, n_boot, seed):
    out = {}
    by = {}
    for r in rows:
        by.setdefault(f"{r['source']}/{r['kind']}", []).append(r)
    for k, rr in sorted(by.items()):
        lab = [r for r in rr if r["label"] in (0, 1)]
        m = {"n": len(rr)}
        if lab:
            acc_f = lambda z: float(np.mean([(x["r"] > 0) == (x["label"] == 1) for x in z])) if z else float("nan")
            auc_f = lambda z: auc([x["label"] for x in z], [x["r"] for x in z])
            m.update(acc=acc_f(lab), acc_ci=boot_ci(lab, acc_f, n_boot, seed), auc=auc_f(lab), auc_ci=boot_ci(lab, auc_f, n_boot, seed),
                     pos=sum(x["label"] == 1 for x in lab), neg=sum(x["label"] == 0 for x in lab))
        out[k] = m
    pcs = [r for r in rows if r["source"] == "vp2" and r["kind"] in ("pc", "pc_mid") and r.get("pc") is not None]
    if pcs:
        sp = lambda z: spearman([x["r"] for x in z], [x["pc"] for x in z])
        out["vp2/pc_spearman_all"] = {"n": len(pcs), "rho": sp(pcs), "rho_ci": boot_ci(pcs, sp, n_boot, seed)}
    return out


def read_done(path, cond, fps=None):
    """scores.jsonl 의 성한 줄 (개행으로 끝남, cond 같음, r 유한, fps 가 주어지면 항목 지문도 같음) → id → 줄."""
    done = {}
    if not os.path.isfile(path):
        return done
    with open(path) as f:
        for line in f:
            if not line.endswith("\n"):
                break
            try:
                x = json.loads(line)
            except ValueError:
                continue
            if x.get("cond") == cond and isinstance(x.get("r"), (int, float)) and math.isfinite(x["r"]) and \
                    (fps is None or fps.get(x["id"]) == x.get("fp")):
                done[x["id"]] = x
    return done


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--lora", default="")
    ap.add_argument("--items", default=""); ap.add_argument("--split", default="eval")
    ap.add_argument("--video_dir", default=""); ap.add_argument("--out", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--n_frames", type=int, default=16); ap.add_argument("--rh", type=int, default=252); ap.add_argument("--rw", type=int, default=448)
    ap.add_argument("--fps", type=float, default=2.0); ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--n_boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    from utils_local.common import multi_gpu as MG
    MG.add_args(ap); SH.add_shard_args(ap)
    a = ap.parse_args(argv)
    from utils_local.phyco.qwen_judge import check_out
    check_out(a.out, "out")
    check_out(a.cache, "cache")
    if bool(a.items) == bool(a.video_dir):
        raise SystemExit("[judge_eval] --items 또는 --video_dir 중 하나")
    os.makedirs(a.out, exist_ok=True)
    if a.items:
        rows = [json.loads(l) for l in open(a.items)]
        rows = [x for x in rows if x["split"] == a.split]
    else:
        vids = sorted(glob.glob(os.path.join(a.video_dir, "**", "*.mp4"), recursive=True))
        rows = [dict(id=os.path.relpath(v, a.video_dir), video=v, question=QJ.PC_QUESTION, label=-1, source="video", kind="pc", aug="none",
                     group=os.path.relpath(v, a.video_dir), pc=None) for v in vids]
    if a.limit:
        rows = rows[:a.limit]
    if not rows:
        raise SystemExit("[judge_eval] 평가 항목이 없음")
    from utils_local.jepa_reward.wan import ckpt_fp
    cond = {"ckpt": os.path.basename(os.path.normpath(a.ckpt)), "ckpt_fp": ckpt_fp(a.ckpt), "lora": lora_fp(a.lora), "n_frames": a.n_frames,
            "rh": a.rh, "rw": a.rw, "spg": "real", "batch_size": a.batch_size, "order": hashlib.sha256(" ".join(x["id"] for x in rows).encode()).hexdigest()[:16]}
    fps = {x["id"]: item_fp(x) for x in rows}
    out_p = os.path.join(a.out, "scores.jsonl")
    if a.num_gpus > 1:
        rc = MG.run_on_gpus("utils_local.phyco.judge_eval", argv, a.num_gpus, os.path.join(a.out, "log"),
                            done_fn=lambda: sum(len(read_done(p, cond, fps)) for p in SH.part_paths(out_p, a.num_gpus) if os.path.exists(p)),
                            total=len(rows), desc="[judge_eval]")
        if rc:
            return rc
        rc = SH.merge_jsonl(out_p, a.num_gpus, [x["id"] for x in rows], need=("r",), ok=lambda x: x.get("cond") == cond and fps.get(x.get("id")) == x.get("fp"))
        if rc:
            return rc
        return finish(a, rows, out_p, cond, fps)
    mine = SH.shard_items(rows, a.shard_id, a.num_shards, block=a.batch_size)
    part = SH.part_path(out_p, a.shard_id, a.num_shards)
    done = read_done(part, cond, fps)
    from utils_local.phyco.judge_data import _truncate_partial
    _truncate_partial(part)                               # 끊긴 마지막 줄을 잘라 낸 뒤 이어 씀
    todo = [x for x in mine if x["id"] not in done]
    if todo:
        jd = QJ.Judge(a.ckpt, lora=a.lora or None, rh=a.rh, rw=a.rw, fps=a.fps)
        from utils_local.common.progress import pbar
        bar = pbar(total=len(mine), desc=f"[judge_eval s{a.shard_id}]", unit="item"); bar.update(len(mine) - len(todo))
        # batch 는 mine 의 자리 기준 (block = batch_size) 으로 끊음 → N 과 무관한 batch 구성; 이미 끝난 것은 빼고 forward
        with open(part, "a") as f:
            for b0 in range(0, len(mine), a.batch_size):
                blk = [x for x in mine[b0:b0 + a.batch_size]]
                if all(x["id"] in done for x in blk):
                    continue
                got = [QJ.cache_frames(x["video"], a.n_frames, a.rh, a.rw, a.cache) for x in blk]
                fr = torch.stack([apply_aug(g[0], x.get("aug", "none"), x["id"]) for g, x in zip(got, blk)])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    r = jd.reward(fr, [[x["question"]] for x in blk], spg=[g[1] for g in got])[:, 0].tolist()
                for x, v in zip(blk, r):
                    if x["id"] in done:
                        continue
                    f.write(json.dumps({**{k: x[k] for k in ("id", "source", "kind", "label", "pc", "group")}, "r": float(v), "fp": fps[x["id"]], "cond": cond}) + "\n")
                    bar.update(1)
                f.flush()
        bar.close()
    if a.num_shards > 1:
        return 0
    return finish(a, rows, out_p, cond, fps)


def finish(a, rows, out_p, cond, fps):
    done = read_done(out_p, cond, fps)
    miss = [x["id"] for x in rows if x["id"] not in done]
    if miss:
        print(f"[judge_eval] 점수 없는 항목 {len(miss)} (예 {miss[:3]})", file=sys.stderr); return 3
    sc = [done[x["id"]] for x in rows]
    if a.items:
        m = metrics(sc, a.n_boot, a.seed)
    else:
        rs = np.array([x["r"] for x in sc])
        m = {"n": len(rs), "mean_r": float(rs.mean()), "frac_yes": float((rs > 0).mean())}
    m["cond"] = cond

    def clean(v):                                        # NaN·inf → null (표준 JSON; 정의되지 않은 지표 = 한 class 뿐·상관 계산 불가)
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v
    m = clean(m)
    with open(os.path.join(a.out, "metrics.json.tmp"), "w") as f:
        json.dump(m, f, indent=1, allow_nan=False)
    os.replace(os.path.join(a.out, "metrics.json.tmp"), os.path.join(a.out, "metrics.json"))
    print(json.dumps(m, indent=1))
    print(f"[Done] judge_eval -> {a.out}/metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
