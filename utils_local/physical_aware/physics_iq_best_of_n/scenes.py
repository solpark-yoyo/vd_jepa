"""Physics-IQ best-of-N: 장면-시점 (scenario-view) 부분집합 고르기. 198 = 66 scenario × 3 시점 (take-1). CPU, data 불필요 (공식 descriptions_original.csv 만).

  python -m utils_local.physical_aware.physics_iq_best_of_n.scenes --n_scenes 66 --out <exp>/record/scenes_66.csv [--seed 0]

층화: 범주 정원 = 최대 나머지법 (n·범주 크기/198). 고른 순서 j 의 시점 = VIEWS[j % 3] → 시점 수가 정확히 같음 (n 은 3 의 배수만 받음).
     같은 범주 안에서는 적게 뽑힌 scenario 부터 (섞은 순서) → n = 66 이면 66 scenario 가 한 번씩, n = 198 이면 전부.
공식 채점기 (run_physics_iq.py) 는 198 개 영상 (validate_generations) 과 scenario 마다 시점 3 개·take 2 개를 요구 → 부분집합은 그대로 못 돌림.
  그래서 영상별 공식 함수 (process_view) 를 그대로 부르고 공식 합산 식을 부분집합에 적용 (official_eval·physics_iq_best_of_n). 부분집합 점수는 198 개 점수가 아님.
take-2 는 생성하지 않음: 채점 때 physical variance (take-1 대 take-2) 에만 쓰임 (열 id_take2).
"""
import argparse
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BENCH = os.path.join(ROOT, "baselines", "physics-IQ-benchmark")
DESC = os.path.join(BENCH, "descriptions", "descriptions_original.csv")
VIEWS = ("perspective-left", "perspective-center", "perspective-right")
COLS = ("id", "id_take2", "view", "category", "scenario", "caption", "gen_name", "cond_image")


def atomic_csv(path, cols, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cols)); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def add_out_args(ap):
    ap.add_argument("--test_any_out", action="store_true", help=argparse.SUPPRESS)      # 시험 전용


def check_out(a, path):
    """결과 경로 (realpath) 는 ROOT/workdir 안만."""
    if not a.test_any_out and not os.path.realpath(path).startswith(os.path.join(os.path.realpath(ROOT), "workdir") + os.sep):
        raise SystemExit(f"[physics_iq_best_of_n] 결과는 {ROOT}/workdir 안: {path}")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def all_scenes(desc=DESC):
    """공식 descriptions 의 take-1 198 행. scenario = 파일 이름의 끝부분 (trimmed-….mp4), gen_name = 채점기가 기대하는 생성 영상 이름."""
    t1, t2 = [], {}
    for r in read_csv(desc):
        fid, view, take, scn = r["scenario"].split("_")
        if take == "take-2":
            t2[(scn, view)] = fid
        else:
            t1.append({"id": fid, "view": view, "category": r["category"], "scenario": scn, "caption": r["description"], "gen_name": r["generated_video_name"],
                       "cond_image": f"{fid}_switch-frames_anyFPS_{view}_{scn[:-4]}.jpg"})
    for r in t1:
        r["id_take2"] = t2[(r["scenario"], r["view"])]
    return t1


def quotas(sizes, n):
    """최대 나머지법 {범주: 정원} (합 n, 정원 ≤ 크기; 나머지가 같으면 이름순)."""
    tot = sum(sizes.values()); raw = {c: n * s / tot for c, s in sizes.items()}
    q = {c: int(v) for c, v in raw.items()}
    for c in sorted(sizes, key=lambda c: (-(raw[c] - q[c]), c))[: n - sum(q.values())]:
        q[c] += 1
    return q


def pick(rows, n, seed=0):
    if n % 3 or not 0 < n <= len(rows):
        raise SystemExit(f"[scenes] --n_scenes 는 3 의 배수, 1..{len(rows)}: {n}")
    rng = np.random.default_rng(seed); cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    q, out, j = quotas({c: len(v) for c, v in cats.items()}, n), [], 0
    for c in sorted(cats):
        by = {(r["scenario"], r["view"]): r for r in cats[c]}
        scn = sorted({r["scenario"] for r in cats[c]}); scn = [scn[i] for i in rng.permutation(len(scn))]
        cnt, used = {s: 0 for s in scn}, set()
        for _ in range(q[c]):
            v = VIEWS[j % 3]; j += 1
            s = min((s for s in scn if (s, v) not in used), key=lambda s: (cnt[s], scn.index(s)))
            used.add((s, v)); cnt[s] += 1; out.append(by[(s, v)])
    return sorted(out, key=lambda r: r["id"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_scenes", type=int, default=66); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--desc", default=DESC); ap.add_argument("--out", required=True)
    add_out_args(ap)
    a = ap.parse_args(argv); check_out(a, a.out)
    rows = pick(all_scenes(a.desc), a.n_scenes, a.seed)
    new = [{c: r[c] for c in COLS} for r in rows]
    if os.path.exists(a.out) and read_csv(a.out) != new:
        raise SystemExit(f"[scenes] {a.out} 가 이번 선택과 다름 → 다른 결과 폴더로")
    atomic_csv(a.out, COLS, new)
    cnt = lambda k: {v: sum(r[k] == v for r in rows) for v in sorted({r[k] for r in rows})}
    print(f"[scenes] {len(rows)} 장면-시점, scenario {len({r['scenario'] for r in rows})} 개 → {a.out}\n  view {cnt('view')}\n  category {cnt('category')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
