"""물리 평가 prompt 묶음 만들기 (GPU·network 없음, 같은 입력이면 같은 출력).

  python -m utils_local.physbench.make_prompt_sets [--online_n 10]
입력 (고치지 않음):
  VideoPhy-2: examples/assets/physical_aware/videophy2/source/videophy2_test.csv (HF videophysics/videophy2_test, 행 = 모델별 사람 평가)
              + utils_local/third_party/VideoREPA/evaluation/VIDEOPHY2/videophy2.csv (공식 test prompt 590 개와 순서)
  PhyGenBench: utils_local/third_party/PhyGenBench/PhyGenBench/prompts.json (160 개)
출력: examples/assets/physical_aware/{videophy2,phygenbench}/{full.csv, online<N>.csv}
트랙 규칙 (VideoPhy-2): category = 그 caption 의 행들에서 가장 많은 값 (Sports and Physical Activities → Activity, Object Interactions → Interaction),
  is_hard_any = 한 행이라도 is_hard=1 (Hard 트랙, 180 개), is_hard_majority = 행의 절반 넘게 1 (참고용).
online 묶음: 층 (VideoPhy-2 = track × hard, PhyGenBench = domain) 크기에 비례해 최대 잉여 방식으로 나누고, 층 안에서는 공식 순서대로 고르게 뽑음.
"""
import argparse
import collections
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils_local.common.baselines import baseline_dir
ASSETS = os.path.join(ROOT, "examples", "assets", "physical_aware")
VP2_RAW = os.path.join(ASSETS, "videophy2", "source", "videophy2_test.csv")
VP2_ORDER = baseline_dir("VideoREPA", "evaluation", "VIDEOPHY2", "videophy2.csv")   # common/baselines.py
PGB_PROMPTS = baseline_dir("PhyGenBench", "PhyGenBench", "prompts.json")
TRACK = {"Sports and Physical Activities": "Activity", "Object Interactions": "Interaction"}
DOMAIN = {"Force": "Mechanics", "Light": "Optics", "Heat": "Thermal", "Physical Properties": "Material", "Chemical Properties": "Material"}


def allocate(sizes, n):
    """층 크기 dict → 층별 개수 (합 n). 최대 잉여 방식; 동률은 dict 순서 (재현 가능)."""
    total = sum(sizes.values())
    if not 0 < n <= total:
        raise SystemExit(f"[make_prompt_sets] online_n {n} 은 1 이상 {total} 이하여야 함")
    quota = {k: v * n / total for k, v in sizes.items()}
    out = {k: int(q) for k, q in quota.items()}
    order = sorted(sizes, key=lambda k: -(quota[k] - out[k]))     # sorted 는 안정 정렬 → 동률은 dict 순서
    for k in order[:n - sum(out.values())]:
        out[k] += 1
    return out


def spaced(rows, k):
    """rows 에서 k 개를 고르게 (구간 가운데)."""
    return [rows[int((i + 0.5) * len(rows) / k)] for i in range(k)]


def stratified(rows, key, n):
    groups = collections.OrderedDict()
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    cnt = allocate({k: len(v) for k, v in groups.items()}, n)
    picked = {r["prompt_id"] for k, v in groups.items() if cnt[k] for r in spaced(v, cnt[k])}
    return [r for r in rows if r["prompt_id"] in picked]


def write_csv(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def videophy2_rows(raw=VP2_RAW, order=VP2_ORDER):
    by = collections.defaultdict(list)
    with open(raw, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by[r["caption"]].append(r)
    with open(order, newline="", encoding="utf-8") as f:
        official = list(csv.DictReader(f))
    out = []
    for i, o in enumerate(official):
        rs = by.get(o["caption"])
        if not rs:
            raise SystemExit(f"[make_prompt_sets] 공식 prompt 가 metadata 에 없음: {o['caption'][:60]}")
        cats = collections.Counter(r["category"] for r in rs if r["category"])
        top = cats.most_common()
        if not top or (len(top) > 1 and top[0][1] == top[1][1]):
            raise SystemExit(f"[make_prompt_sets] category 를 정할 수 없음 ({dict(cats)}): {o['caption'][:60]}")
        hard = [int(r["is_hard"]) for r in rs]
        out.append({"prompt_id": f"vp2_{i:03d}", "caption": o["caption"], "track": TRACK[top[0][0]], "is_hard_any": int(any(hard)),
                    "is_hard_majority": int(sum(hard) * 2 > len(hard)), "n_meta_rows": len(rs), "upsampled_caption": o["upsampled_caption"]})
    return out


def phygenbench_rows(path=PGB_PROMPTS):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [{"prompt_id": f"pgb_{i:03d}", "idx": i, "caption": d["caption"], "domain": DOMAIN[d["main_category"]], "main_category": d["main_category"],
             "sub_category": d["sub_category"], "physical_laws": d["physical_laws"]} for i, d in enumerate(data)]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--online_n", type=int, default=10); a = ap.parse_args(argv)
    vp2, pgb = videophy2_rows(), phygenbench_rows()
    on_vp2 = stratified(vp2, lambda r: (r["track"], r["is_hard_any"]), a.online_n)   # 둘 다 계산한 뒤에 씀 (한쪽만 남지 않게)
    on_pgb = stratified(pgb, lambda r: r["domain"], a.online_n)
    write_csv(os.path.join(ASSETS, "videophy2", "full.csv"), vp2)
    write_csv(os.path.join(ASSETS, "videophy2", f"online{a.online_n}.csv"), on_vp2)
    write_csv(os.path.join(ASSETS, "phygenbench", "full.csv"), pgb)
    write_csv(os.path.join(ASSETS, "phygenbench", f"online{a.online_n}.csv"), on_pgb)
    print(f"[make_prompt_sets] videophy2 {len(vp2)} · phygenbench {len(pgb)} · online {a.online_n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
