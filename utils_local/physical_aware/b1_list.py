"""B1: IntPhys 2 metadata.csv → 측정 목록 csv (video, label, scene, pair, condition, difficulty).
label: type 열의 *_Possible = 1 (타당), *_Impossible = 0 (위반). pair: type 의 앞 번호 (1_, 2_) — 같은 scene·pair 의
Possible 과 Impossible 은 위반 전까지 같은 장면이다. scene = game_name/SceneIndex/env (Main: scene 마다 4 video)."""
import argparse, csv, hashlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="IntPhys2/<split>/metadata.csv")
    ap.add_argument("--out", required=True); ap.add_argument("--limit_scenes", type=int, default=0, help="앞 n scene 만 (0 = 전부; 시험용)")
    ap.add_argument("--n_scenes", type=int, default=0, help="예산 축소용: condition 비율대로 층화한 n scene (0 = 전부; scene 단위)")
    ap.add_argument("--seed", type=int, default=0, help="--n_scenes 의 고정 순서 (sha256(seed:scene))")
    ap.add_argument("--n_videos", type=int, default=0, help="보기용 소표본: n/2 scene 에서 같은 pair 의 타당·위반 한 쌍씩 (0 = 끔; scene 순서 sha256(seed:scene))")
    a = ap.parse_args()
    rows, scenes = [], []
    for r in csv.DictReader(open(a.meta)):
        t = r["type"]
        if not (t.endswith("_Possible") or t.endswith("_Impossible")):
            continue
        sc = f"{r['game_name']}/{r['SceneIndex']}/{r['env']}"
        if sc not in scenes:
            if a.limit_scenes and len(scenes) >= a.limit_scenes:
                continue
            scenes.append(sc)
        rows.append({"video": r["file_name"], "label": int(t.endswith("_Possible")), "scene": sc, "pair": t.split("_")[0],
                     "condition": r["condition"], "difficulty": r["Difficulty"]})
    if a.n_scenes and a.n_scenes < len(scenes):  # condition 층화, 최대 나머지 배분, scene 순서는 sha256(seed:scene) 로 고정
        cond = {}
        for r in rows:
            cond.setdefault(r["condition"], set()).add(r["scene"])
        tot = len(scenes); quota = {c: a.n_scenes * len(v) / tot for c, v in cond.items()}
        take = {c: int(q) for c, q in quota.items()}
        for c in sorted(quota, key=lambda c: (-(quota[c] - take[c]), c))[: a.n_scenes - sum(take.values())]:
            take[c] += 1
        key = lambda sc: hashlib.sha256(f"{a.seed}:{sc}".encode()).hexdigest()
        keep = {sc for c, v in cond.items() for sc in sorted(v, key=key)[: take[c]]}
        rows = [r for r in rows if r["scene"] in keep]; scenes = [sc for sc in scenes if sc in keep]
        print(f"[b1_list] 층화 표본 scene {len(keep)} (seed {a.seed}): " + ", ".join(f"{c} {take[c]}" for c in sorted(take)))
    if a.n_videos:  # 보기용 소표본 (짝 비교용): scene 순서 sha256(seed:scene), scene 마다 같은 pair (1 먼저) 의 타당·위반 한 쌍, n/2 scene
        key = lambda sc: hashlib.sha256(f"{a.seed}:{sc}".encode()).hexdigest()
        pick = []
        for sc in sorted(scenes, key=key):
            if len(pick) + 2 > a.n_videos:
                break
            for pr in sorted({r["pair"] for r in rows if r["scene"] == sc}):
                two = [r for r in rows if r["scene"] == sc and r["pair"] == pr]
                if {r["label"] for r in two} == {0, 1}:
                    pick += sorted(two, key=lambda r: -r["label"])[:2]
                    break
        rows = pick; scenes = list(dict.fromkeys(r["scene"] for r in pick))
        print(f"[b1_list] 소표본 video {len(rows)} = scene {len(scenes)} × (타당, 위반) 같은 pair (seed {a.seed})")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[b1_list] video {len(rows)} (타당 {sum(r['label'] for r in rows)}, 위반 {sum(1 - r['label'] for r in rows)}), scene {len(scenes)}")


if __name__ == "__main__":
    main()
