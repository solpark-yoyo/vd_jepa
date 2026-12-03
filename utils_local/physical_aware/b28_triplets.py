"""B28: GRPO 용 VJS triplet DB (실험 구축). B20 의 영상 (같은 prompt × 여러 seed) 에서 같은 prompt 안 (prompt, chosen, rejected) 을
정확 VJS 로 만든다 (chosen = VJS 가 큰 쪽). 짝 걸러내기 두 가지 (미리 정함): |ΔVJS| ≤ margin 인 짝은 버림, u_mag (b5_metrics 의 평균 속도) 를
맞춘 짝만. B21 의 VideoPhy PC 와 라벨 일치율을 단계마다 같이 적는다 (DB 에는 PC 를 쓰지 않음; 학습 라벨은 VJS 만). GRPO 학습은 만들지 않음.

  python -m utils_local.physical_aware.b28_triplets build --ranks <eval>/vjs/<N>/b20_ranks.csv --list <record>/gen/list.csv \
      --metrics <eval>/pgml_metrics/<N>/metrics.jsonl --videophy <eval>/videophy/<N>/videophy_per_video.csv \
      --db_dir <_data>/vjs_triplets/<이름> --eval_dir <eval>/vjs_triplet/<N> [--margin_std 0.5] [--umag_rel 0.2]

정의 (run_B28.sh 머리말과 같음)
  짝: 같은 prompt 의 모든 두 영상 C(n,2). chosen = VJS 큰 쪽 (같으면 그 짝은 버림).
  margin: prompt 마다 VJS 표준편차 (모집단) σ_p 에 대해 |ΔVJS| > margin_std · σ_p 인 짝만 남김.
  u_mag 맞춤: |Δu_mag| ≤ umag_rel · (두 u_mag 평균) 인 짝만 남김 (움직임 크기 차이로 VJS 가 갈리는 짝을 뺌).
  단계: all → margin → margin+umag (= DB). 단계마다 VideoPhy PC 라벨 일치 (PC chosen > rejected 를 일치, 같으면 동점) 수·일치율 (동점 뺌)·
    이항 검정 (양쪽, H0 0.5; 짝이 영상을 공유해 독립이 아니므로 참고값) + seed 묶음 순열 검정 (seed 이름표 하나의 순열을 모든 prompt 에 똑같이
    적용해 PC 를 섞고 같은 짝 집합의 일치율을 다시 셈 — 같은 seed 의 noise 를 prompt 들이 같이 쓰므로; 양쪽 p = (|rate_perm − 0.5| ≥ |rate_obs − 0.5|
    인 수 + 1)/(유효 순열 수 + 1), 비교할 짝이 없는 순열은 뺌; 라벨 유용성 판단은 이 값으로).
  u_mag: b5_metrics jsonl 의 id 별 마지막 줄 값 (유한하지 않으면 없는 것으로 → exit 3).
  --need_pc 1: 모든 영상에 유효한 PC 가 있어야 함 (없으면 쓰지 않고 exit 3).
  이어 하기·조건: <db_dir>/db_conf.json (margin·u_mag·n_perm·seed·입력 지문: ranks·list·metrics·videophy) 을 출력보다 먼저 확정 (complete false),
    출력을 다 쓴 뒤 complete true. 이미 있고 설정·입력이 다르면 쓰지 않고 멈춤 (exit 2), 같고 complete 이고 출력이 다 있으면 건너뜀.
출력 (모두 tmp → rename; 매번 입력에서 다시 계산):
  <db_dir>/triplets.jsonl  한 줄 = {prompt_id, prompt, chosen, rejected (gen 폴더 기준 영상 경로), chosen_seed, rejected_seed, vjs_chosen, vjs_rejected,
                            d_vjs, u_chosen, u_rejected}   <db_dir>/db_conf.json (정의·값·입력 지문)
  <eval_dir>/b28_summary.json · b28_pairs.csv (모든 짝: 단계 표시·PC 포함)
"""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
from itertools import combinations

from scipy import stats

from utils_local.physical_aware.b11_pairs import _atomic_csv, _atomic_json, _atomic_write, read_metrics, read_videophy, stem

DEFINITION = ("짝 = 같은 prompt C(n,2), chosen = VJS 큰 쪽 (같으면 버림); margin: |ΔVJS| > margin_std·σ_p (prompt 안 VJS 표준편차); "
              "u_mag 맞춤: |Δu| ≤ umag_rel·평균 u; PC 라벨 일치율은 동점 빼고, 이항 양쪽 H0 0.5")


def fsha(path):
    if not path or not os.path.isfile(path):
        return None
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def build_pairs(ranks, paths, umag, margin_std, umag_rel):
    """ranks [{video, prompt_id, seed, vjs, prompt}] → 모든 짝 dict 목록 (stage: margin 통과·umag 통과 표시)."""
    by = {}
    for r in ranks:
        by.setdefault(r["prompt_id"], []).append(r)
    out = []
    for pid in sorted(by):
        rs = sorted(by[pid], key=lambda r: r["seed"])
        sd = statistics.pstdev([r["vjs"] for r in rs]) if len(rs) > 1 else 0.0
        for a, b in combinations(rs, 2):
            if a["vjs"] == b["vjs"]:
                continue
            c, j = (a, b) if a["vjs"] > b["vjs"] else (b, a)
            d = c["vjs"] - j["vjs"]
            uc, uj = umag.get(c["video"]), umag.get(j["video"])
            um = (uc is not None and uj is not None and abs(uc - uj) <= umag_rel * (uc + uj) / 2)
            out.append({"prompt_id": pid, "prompt": c["prompt"], "chosen": paths[c["video"]], "rejected": paths[j["video"]],
                        "chosen_video": c["video"], "rejected_video": j["video"], "chosen_seed": c["seed"], "rejected_seed": j["seed"],
                        "vjs_chosen": c["vjs"], "vjs_rejected": j["vjs"], "d_vjs": d, "sigma_prompt": sd, "u_chosen": uc, "u_rejected": uj,
                        "pass_margin": d > margin_std * sd, "pass_umag": bool(um)})
    return out


def agreement(pairs, pc, n_perm=0, seed=0, vids=None):
    agree = disagree = tie = miss = 0
    for p in pairs:
        x, y = pc.get(p["chosen_video"]), pc.get(p["rejected_video"])
        if x is None or y is None:
            miss += 1
        elif x > y:
            agree += 1
        elif x < y:
            disagree += 1
        else:
            tie += 1
    n = agree + disagree
    rate = agree / n if n else None
    return {"n_pairs": len(pairs), "agree": agree, "disagree": disagree, "tie": tie, "missing_pc": miss, "rate": rate,
            "binom_p": float(stats.binomtest(agree, n, 0.5).pvalue) if n else None,
            "perm_p": perm_p(pairs, pc, rate, n_perm, seed, vids) if rate is not None and n_perm > 0 else None}


def _rate(pairs, pc):
    a = d = 0
    for p in pairs:
        x, y = pc.get(p["chosen_video"]), pc.get(p["rejected_video"])
        if x is None or y is None or x == y:
            continue
        a += x > y; d += x < y
    return a / (a + d) if a + d else None


def perm_p(pairs, pc, obs, n_perm, seed, vids=None):
    """seed 묶음 순열: seed 이름표 순열 π 하나를 모든 prompt 에 → 영상 (p, s) 의 PC ← (p, π(s)) 의 PC. 같은 짝 집합의 일치율. 양쪽 p.
    vids = {(prompt_id, seed): video} (모든 영상). prompt 마다 seed 집합이 다르거나 PC 가 빠진 영상이 있으면 None."""
    import numpy as np
    if not vids:
        return None
    seeds = sorted({s for _, s in vids})
    by = {}
    for (pid, s), v in vids.items():
        by.setdefault(pid, {})[s] = v
    if any(set(d) != set(seeds) for d in by.values()) or any(v not in pc for v in vids.values()):
        return None
    rng = np.random.default_rng(seed)
    hit = n_ok = 0
    for _ in range(n_perm):
        pi = dict(zip(seeds, rng.permutation(seeds).tolist()))
        q = {d[s]: pc[d[pi[s]]] for d in by.values() for s in seeds}
        r = _rate(pairs, q)
        if r is None:
            continue
        n_ok += 1
        hit += abs(r - 0.5) >= abs(obs - 0.5) - 1e-12
    return (hit + 1) / (n_ok + 1) if n_ok else None


def read_umag_last(path):
    """b5_metrics jsonl → {stem: u_mag} — id 별 마지막 줄만 (마지막 값이 유한하지 않으면 그 id 는 없음; Codex r2)."""
    last = {}
    if path and os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in r:
                last[stem(r["id"])] = r.get("u_mag")
    out = {}
    for k, u in last.items():
        try:
            u = float(u)
        except (TypeError, ValueError):
            continue
        if math.isfinite(u):
            out[k] = u
    return out


def cmd_build(a):
    ranks = [{"video": stem(r["video"]), "prompt_id": r["prompt_id"], "seed": int(r["seed"]), "vjs": float(r["vjs"]), "prompt": r["prompt"]}
             for r in csv.DictReader(open(a.ranks, newline=""))]
    lst = {stem(r["video"]): r["video"] for r in csv.DictReader(open(a.list, newline=""))}
    if sorted(lst) != sorted(r["video"] for r in ranks):
        raise SystemExit("[b28] b20_ranks.csv 의 영상이 list.csv 와 다름 (B20 을 같은 설정으로 다시)")
    umag = read_umag_last(a.metrics)
    miss = [r["video"] for r in ranks if r["video"] not in umag]
    if miss:
        print(f"[b28] u_mag 이 없는 영상 {len(miss)} 개 (예 {miss[:3]}) → DB 를 쓰지 않음 (u_mag 단계를 같은 명령으로 이어서)", flush=True)
        return 3
    vp = read_videophy(a.videophy)
    pc = {k: v["pc"] for k, v in vp.items() if v.get("pc") is not None}
    if a.need_pc:
        nopc = [r["video"] for r in ranks if r["video"] not in pc]
        if nopc:
            print(f"[b28] VideoPhy PC 가 없는 영상 {len(nopc)} 개 (예 {nopc[:3]}) → 쓰지 않음 (B21 을 같은 명령으로 이어서, 또는 --need_pc 0)", flush=True)
            return 3
    conf = {"definition": DEFINITION, "margin_std": a.margin_std, "umag_rel": a.umag_rel, "n_perm": a.n_perm, "seed": a.seed, "need_pc": a.need_pc,
            "gen_dir": os.path.dirname(os.path.abspath(a.list)), "ranks_sha": fsha(a.ranks), "list_sha": fsha(a.list), "metrics_sha": fsha(a.metrics),
            "videophy_sha": fsha(a.videophy), "eval_dir": os.path.abspath(a.eval_dir)}
    cp = os.path.join(a.db_dir, "db_conf.json")
    outs = [os.path.join(a.db_dir, "triplets.jsonl"), os.path.join(a.eval_dir, "b28_pairs.csv"), os.path.join(a.eval_dir, "b28_summary.json")]
    if os.path.exists(cp):
        old = json.load(open(cp)); done = old.pop("complete", False); old.pop("n_triplets", None)
        if old != conf:
            print(f"[b28] {cp} 의 설정·입력이 지금과 다름 { {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} } → 덮어쓰지 않음", flush=True)
            return 2
        if done and all(os.path.exists(o) for o in outs):
            print(f"[b28] 같은 설정·입력의 DB 가 이미 끝남 → 건너뜀 ({a.db_dir})", flush=True)
            return 0
    _atomic_json(cp, {**conf, "complete": False})          # 출력보다 먼저 설정을 확정 (Codex r2)
    pairs = build_pairs(ranks, lst, umag, a.margin_std, a.umag_rel)
    vids = {(r["prompt_id"], r["seed"]): r["video"] for r in ranks}
    st_m = [p for p in pairs if p["pass_margin"]]
    db = [p for p in st_m if p["pass_umag"]]
    summ = {"definition": DEFINITION, "margin_std": a.margin_std, "umag_rel": a.umag_rel, "n_videos": len(ranks),
            "n_prompts": len({r["prompt_id"] for r in ranks}),
            "n_perm": a.n_perm,
            "stages": {"all": agreement(pairs, pc, a.n_perm, a.seed, vids), "margin": agreement(st_m, pc, a.n_perm, a.seed, vids),
                       "margin_umag": agreement(db, pc, a.n_perm, a.seed, vids)},
            "db_per_prompt": {pid: sum(1 for p in db if p["prompt_id"] == pid) for pid in sorted({r["prompt_id"] for r in ranks})},
            "videophy": a.videophy if os.path.exists(a.videophy) else None}
    if not pc:
        summ["note"] = "VideoPhy PC 없음 (B21 전) → 일치율 비움; DB 는 VJS 만으로 만듦"
    keys = ["prompt_id", "prompt", "chosen", "rejected", "chosen_seed", "rejected_seed", "vjs_chosen", "vjs_rejected", "d_vjs", "u_chosen", "u_rejected"]
    _atomic_write(os.path.join(a.db_dir, "triplets.jsonl"), "".join(json.dumps({k: p[k] for k in keys}, ensure_ascii=False) + "\n" for p in db))
    cols = ["prompt_id", "chosen_video", "rejected_video", "chosen_seed", "rejected_seed", "vjs_chosen", "vjs_rejected", "d_vjs", "sigma_prompt",
            "u_chosen", "u_rejected", "pass_margin", "pass_umag", "pc_chosen", "pc_rejected"]
    _atomic_csv(os.path.join(a.eval_dir, "b28_pairs.csv"), cols,
                [[p[c] for c in cols[:-2]] + [pc.get(p["chosen_video"]), pc.get(p["rejected_video"])] for p in pairs])
    _atomic_json(os.path.join(a.eval_dir, "b28_summary.json"), summ)
    _atomic_json(cp, {**conf, "n_triplets": len(db), "complete": True})
    s = summ["stages"]
    print(f"[b28] 짝 {len(pairs)} → margin {len(st_m)} → u_mag 맞춤 {len(db)} (DB) | PC 일치율 all {s['all']['rate']} "
          f"margin {s['margin']['rate']} DB {s['margin_umag']['rate']} → {a.db_dir}/triplets.jsonl", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build")
    s.add_argument("--ranks", required=True); s.add_argument("--list", required=True); s.add_argument("--metrics", required=True)
    s.add_argument("--videophy", default=""); s.add_argument("--db_dir", required=True); s.add_argument("--eval_dir", required=True)
    s.add_argument("--margin_std", type=float, default=0.5); s.add_argument("--umag_rel", type=float, default=0.2)
    s.add_argument("--need_pc", type=int, default=0, choices=[0, 1]); s.add_argument("--n_perm", type=int, default=1000); s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.margin_std < 0 or a.umag_rel < 0 or not (math.isfinite(a.margin_std) and math.isfinite(a.umag_rel)):
        raise SystemExit("[b28] --margin_std·--umag_rel 은 0 이상 유한")
    return cmd_build(a)


if __name__ == "__main__":
    sys.exit(main())
