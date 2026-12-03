"""PGML 논문 (Xue et al., ICML 2026) Table 5 의 트렌드를 작게 재현 (2026-11-29): Wan2.1 LoRA, PhyGenBench 4 domain,
"No motion loss" · "Full" · "w/o translation·rotation·scaling" 비교.

  python -m utils_local.physical_aware.pgml_repro clips --meta datasets/openvid/OpenVid-1M.csv --video_dir datasets/openvid/train_64k \
         --min_frames 61 --n 800 --seed 0 --out <record>/train_clips.csv
  python -m utils_local.physical_aware.pgml_repro prompts --bench examples/assets/physical_aware/phygenbench/full.csv --n 160 --out_dir <record>/pgb
  python -m utils_local.physical_aware.pgml_repro table --arm <이름>=<phygenbench eval 폴더> [--arm …] --ref no_motion --out_dir <eval>

clips:   OpenVid-1M.csv 의 caption·frame 수로 <video_dir> 에 있는 mp4 중 frame ≥ min_frames 인 것을 이름 순으로 놓고 seed 로 섞어 앞 n 개
         → csv (path = ROOT 기준 상대 경로, caption) = jepa_reward.aux_data --clips 입력. 같은 인자면 같은 목록 (다시 쓰지 않고 같은지 확인).
prompts: PhyGenBench full.csv 에서 domain 마다 고르게 (idx 순서로 domain 별 앞 ⌈n/4⌉ 개, n=160 이면 전체) → prompts.csv (id, prompt = caption) ·
         captions.csv 는 생성 뒤 table 이 아닌 shell 이 list.csv 로 만듦.
table:   arm 마다 phygenbench.json (Mechanics·Optics·Thermal·Material·Avg) 과 phygenbench_per_video.csv (prompt 별 open 점수 0–3) 를 읽어
         ① 논문 Table 5 꼴 표 (domain 점수 = Σ open / (3n), Avg = 네 domain 평균)
         ② --ref (No motion loss) 대비 차이와 prompt 짝 bootstrap 95% CI (prompt 단위 복원 추출, 같은 idx 끼리 짝)
         ③ 논문 트렌드 일치 점검: Full − ref > 0 (Avg), Full ≥ 각 w/o (Avg), domain 별로 논문이 가장 크게 떨어진다고 한 ablation
            (Mechanics ← w/o translation, Optics ← w/o rotation, Thermal ← w/o scaling) 이 그 domain 에서 Full 보다 낮은지
         → <out_dir>/pgml_table5.{json,csv,md}. arm 끼리 prompt 집합이 다르거나 빠진 값이 있으면 쓰지 않고 exit 3."""
import argparse
import csv
import json
import math
import os
import random

DOMAINS = ("Mechanics", "Optics", "Thermal", "Material")
PAPER_T5 = {"No motion loss": (0.517, 0.707, 0.433, 0.533, 0.548), "Full (ours)": (0.600, 0.747, 0.500, 0.560, 0.602),
            "w/o translation": (0.533, 0.747, 0.444, 0.520, 0.561), "w/o rotation": (0.567, 0.693, 0.478, 0.547, 0.571),
            "w/o scaling": (0.592, 0.720, 0.422, 0.547, 0.570)}
ARM_LABEL = {"no_motion": "No motion loss", "full": "Full (ours)", "wo_trans": "w/o translation", "wo_rot": "w/o rotation", "wo_scale": "w/o scaling",
             "no_lora": "Wan2.1 (no LoRA)", "lpmc": "ours (LPMC)"}
PAPER_T6 = {"No motion loss": (67.48, 64.43, 16.28, 67.82, 54.18), "Full (ours)": (71.18, 66.98, 18.09, 68.43, 62.65)}
T6 = ("VQA_A", "VQA_T", "IS", "SD_Score", "Vis_Qual")
PAPER_DROP = {"Mechanics": "wo_trans", "Optics": "wo_rot", "Thermal": "wo_scale"}     # 논문 §4.2: domain 별로 가장 민감한 component


def write_atomic(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def cmd_clips(a):
    have = {f for f in os.listdir(a.video_dir) if f.endswith(".mp4")}
    rows = []
    with open(a.meta, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["video"] in have:
                try:
                    fr = int(float(r.get("frame") or 0))
                except ValueError:
                    fr = 0
                if fr >= a.min_frames and r["caption"].strip():
                    rows.append((r["video"], r["caption"]))
    rows = sorted(set(rows))
    random.Random(a.seed).shuffle(rows)
    if len(rows) < a.n:
        raise SystemExit(f"[pgml_repro] frame ≥ {a.min_frames} 인 clip 이 {len(rows)} 개뿐 (요청 {a.n})")
    rel = os.path.relpath(os.path.abspath(a.video_dir), os.path.abspath(a.root))
    lines = [["path", "caption"]] + [[os.path.join(rel, v), c] for v, c in rows[:a.n]]
    import io
    buf = io.StringIO(); csv.writer(buf, lineterminator="\n").writerows(lines); txt = buf.getvalue()
    if os.path.exists(a.out):
        if open(a.out, encoding="utf-8").read() != txt:
            raise SystemExit(f"[pgml_repro] {a.out} 이 이미 있고 이번 인자의 목록과 다름 → 다른 --out (학습 latent 와 섞지 않음)")
        print(f"[pgml_repro] clips 같음: {a.out}"); return 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_atomic(a.out, txt)
    print(f"[pgml_repro] clips {a.n} / 후보 {len(rows)} → {a.out}")
    return 0


def cmd_prompts(a):
    rows = list(csv.DictReader(open(a.bench, newline="", encoding="utf-8")))
    if a.n < len(DOMAINS) or a.n > len(rows):
        raise SystemExit(f"[pgml_repro] --n 은 {len(DOMAINS)}–{len(rows)} (네 domain 을 모두 넣음)")
    by = {d: [r for r in rows if r["domain"] == d] for d in DOMAINS}
    quota = {d: 0 for d in DOMAINS}; left = a.n                       # 균등 몫, 모자란 domain 의 남는 몫은 다른 domain 으로 (Codex r1)
    while left:
        open_d = [d for d in DOMAINS if quota[d] < len(by[d])]
        for d in open_d:
            if left:
                quota[d] += 1; left -= 1
    g = random.Random(a.seed); pick = []
    for d in DOMAINS:                                                 # domain 안에서 sub_category 를 돌아가며 고름 (seed 고정; Codex r2: 앞부분만 고르면 법칙 편중)
        subs = {}
        for r in by[d]:
            subs.setdefault(r["sub_category"], []).append(r)
        for v in subs.values():
            g.shuffle(v)
        order = sorted(subs); took = []
        while len(took) < quota[d]:
            for sc in order:
                if subs[sc] and len(took) < quota[d]:
                    took.append(subs[sc].pop())
        pick += took
    pick = sorted(pick, key=lambda r: int(r["idx"]))
    os.makedirs(a.out_dir, exist_ok=True)
    import io
    buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(["id", "prompt"])
    for r in pick:
        w.writerow([r["prompt_id"], r["caption"]])
    p = os.path.join(a.out_dir, "prompts.csv")
    if os.path.exists(p) and open(p, encoding="utf-8").read() != buf.getvalue():
        raise SystemExit(f"[pgml_repro] {p} 가 다른 prompt 목록 → 다른 --out_dir")
    write_atomic(p, buf.getvalue())
    cnt = {d: sum(1 for r in pick if r["domain"] == d) for d in DOMAINS}
    print(f"[pgml_repro] prompts {len(pick)} {cnt} → {p}")
    return 0


def cmd_captions(a):
    """gen.py 의 list.csv (video = --out 기준 상대 경로, prompt) → phygenbench_eval --captions 입력 (video = 파일 이름, caption)."""
    rows = list(csv.DictReader(open(os.path.join(a.gen_dir, "list.csv"), newline="", encoding="utf-8")))
    import io
    buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(["video", "caption"])
    for r in rows:
        if not os.path.exists(os.path.join(a.gen_dir, r["video"])):
            raise SystemExit(f"[pgml_repro] 영상 없음: {r['video']}")
        w.writerow([os.path.basename(r["video"]), r["prompt"]])
    write_atomic(a.out, buf.getvalue())
    print(f"[pgml_repro] captions {len(rows)} → {a.out}")
    return 0


def strat_boot_ci(diffs_by_domain, n=5000, seed=0):
    """domain 안에서 짝 차이를 복원 추출 → 네 domain 평균의 95% CI (domain 비율 고정; Codex r1)."""
    ds = [v for v in diffs_by_domain.values() if v]
    if not ds:
        return [None, None]
    g = random.Random(seed); m = []
    for _ in range(n):
        m.append(sum(sum(v[g.randrange(len(v))] for _ in v) / len(v) for v in ds) / len(ds))
    m.sort()
    return [m[int(0.025 * n)], m[int(0.975 * n) - 1]]


def boot_ci(diffs, n=5000, seed=0):
    if not diffs:
        return [None, None]
    g = random.Random(seed); m = []
    for _ in range(n):
        s = [diffs[g.randrange(len(diffs))] for _ in diffs]
        m.append(sum(s) / len(s))
    m.sort()
    return [m[int(0.025 * n)], m[int(0.975 * n) - 1]]


def read_arm(d):
    """per-video 에서 domain 점수를 다시 계산 (Σ open / (3n), Avg = domain 평균) 하고 phygenbench.json 과 맞는지 확인 (Codex r2)."""
    js = json.load(open(os.path.join(d, "phygenbench.json")))
    per = {}
    for r in csv.DictReader(open(os.path.join(d, "phygenbench_per_video.csv"), newline="", encoding="utf-8")):
        i = int(r["idx"])
        if i in per:
            raise SystemExit(f"[pgml_repro] {d}: idx {i} 가 두 번")
        try:
            v = float(r["open"])
        except (TypeError, ValueError):
            v = float("nan")
        if r["domain"] not in DOMAINS:
            raise SystemExit(f"[pgml_repro] {d}: 모르는 domain {r['domain']}")
        per[i] = (r["domain"], v)
    re_ = {}
    for dm in DOMAINS:
        v = [x for k, (dd, x) in per.items() if dd == dm]
        re_[dm] = sum(v) / (3 * len(v)) if v else None
    ok = [re_[dm] for dm in DOMAINS if re_[dm] is not None]
    re_["Avg"] = sum(ok) / len(ok) if ok else None
    for k in DOMAINS + ("Avg",):
        j = score_of(js, k)
        if (j is None) != (re_[k] is None) or (j is not None and abs(j - re_[k]) > 2e-3):
            raise SystemExit(f"[pgml_repro] {d}: phygenbench.json 의 {k} {j} 가 per-video 재계산 {re_[k]} 와 다름 (다른 세대의 파일?)")
    return re_, per


def score_of(js, k):
    v = js[k]["score"] if isinstance(js.get(k), dict) else js.get(k)
    return float(v) if v is not None else None


def cmd_table(a):
    arms = []
    for s in a.arm:
        n, d = s.split("=", 1)
        arms.append((n, d))
    names = [n for n, _ in arms]
    if a.ref not in names:
        raise SystemExit(f"[pgml_repro] --ref {a.ref} 가 --arm 에 없음")
    data = {}
    for n, d in arms:
        if not os.path.exists(os.path.join(d, "phygenbench.json")):
            print(f"[pgml_repro] {n}: {d}/phygenbench.json 없음 → 표를 쓰지 않음"); return 3
        data[n] = read_arm(d)
    keys = set(data[names[0]][1])
    if a.prompts:                                                     # 기대 prompt 집합 (prompts.csv 의 id → PhyGenBench idx)
        want = {int(r["id"].split("_")[-1]) for r in csv.DictReader(open(a.prompts, newline="", encoding="utf-8"))}
        if keys != want:
            print(f"[pgml_repro] 평가된 prompt 집합이 {a.prompts} 와 다름 → 표를 쓰지 않음"); return 3
    for n in names:
        per = data[n][1]
        if set(per) != keys or any(per[i][0] != data[names[0]][1][i][0] for i in keys) or any(not math.isfinite(v) for _, v in per.values()):
            print(f"[pgml_repro] {n}: prompt 집합이 다르거나 빠진 점수 → 표를 쓰지 않음"); return 3
    res = {"paper_table5_wan21_14b": PAPER_T5, "arms": {}, "ref": a.ref,
           "note": "domain 점수 = Σ open/(3n) (PhyGenEval 오픈 경로, GPT-4o 없음). 논문 값은 _average 경로라 절대값 비교 불가 — 트렌드만 봄."}
    ref_per = data[a.ref][1]
    for n in names:
        js, per = data[n]
        ent = {"label": ARM_LABEL.get(n, n), "n": len(per), **{k: js[k] for k in DOMAINS + ("Avg",)}}
        if n != a.ref:
            dd = {d: [(per[i][1] - ref_per[i][1]) / 3 for i in per if per[i][0] == d] for d in DOMAINS}
            for k in DOMAINS + ("Avg",):
                ent[f"d_{k}"] = (ent[k] - data[a.ref][0][k]) if ent[k] is not None and data[a.ref][0][k] is not None else None
                ent[f"ci_{k}"] = strat_boot_ci(dd) if k == "Avg" else boot_ci(dd[k])
        res["arms"][n] = ent
    chk = {}
    A = res["arms"]
    need = {"full", "wo_trans", "wo_rot", "wo_scale", a.ref}
    if need <= set(A):
        chk["full_beats_ref_avg"] = A["full"]["Avg"] > A[a.ref]["Avg"]
        for w in ("wo_trans", "wo_rot", "wo_scale"):
            if w in A:
                chk[f"full_ge_{w}_avg"] = A["full"]["Avg"] >= A[w]["Avg"]
        for d, w in PAPER_DROP.items():
            if w in A:
                chk[f"{w}_lowers_{d}"] = A[w][d] < A["full"][d]
    res["trend_checks"] = chk
    res["trend_match_frac"] = (sum(chk.values()) / len(chk)) if len(chk) == 7 else None     # 7 검사가 모두 있을 때만 (Codex r1)
    res["trend_match"] = all(chk.values()) if len(chk) == 7 else None
    t6 = {}                                                           # Table 6 (EvalCrafter; 있으면)
    for n, d in arms:
        p6 = os.path.join(d, "evalcrafter_t6.json")
        if os.path.exists(p6):
            j6 = json.load(open(p6))
            pv = {r["video"] for r in csv.DictReader(open(os.path.join(d, "phygenbench_per_video.csv"), newline="", encoding="utf-8"))}
            if set((j6.get("videos") or {})) != pv:
                print(f"[pgml_repro] {n}: evalcrafter 영상 목록이 PhyGenBench 평가 영상과 다름 → Table 6 에서 뺌 (Codex r1)"); continue
            t6[n] = {k: j6.get(k) for k in T6}
    res["table6"] = t6
    if "full" in t6 and a.ref in t6:
        res["table6_checks"] = {f"full_beats_ref_{k}": (None if t6["full"][k] is None or t6[a.ref][k] is None else t6["full"][k] > t6[a.ref][k]) for k in T6}
    res["eval_path"] = "PhyGenEval open (GPT-4o 없음) — 논문 표는 _average. 판정은 open 경로 기준의 별도 결과"
    os.makedirs(a.out_dir, exist_ok=True)
    p = os.path.join(a.out_dir, "pgml_table5")
    write_atomic(p + ".json", json.dumps(res, indent=1, ensure_ascii=False))
    hdr = ["arm"] + list(DOMAINS) + ["Avg"] + [f"Δ{k} vs {a.ref}" for k in DOMAINS + ("Avg",)]
    import io
    buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(hdr)
    md = ["| " + " | ".join(["Setting"] + list(DOMAINS) + ["Average", "paper Avg"]) + " |", "|" + "---|" * (len(DOMAINS) + 3)]
    for n in names:
        e = A[n]
        w.writerow([e["label"]] + [e[k] for k in DOMAINS + ("Avg",)] + [e.get(f"d_{k}") for k in DOMAINS + ("Avg",)])
        pa = PAPER_T5.get(e["label"])
        md.append("| " + " | ".join([e["label"]] + [f"{e[k]:.3f}" for k in DOMAINS + ("Avg",)] + [f"{pa[4]:.3f}" if pa else "-"]) + " |")
    write_atomic(p + ".csv", buf.getvalue())
    md += ["", "trend checks: " + ", ".join(f"{k}={'O' if v else 'X'}" for k, v in chk.items())]
    if t6:
        md += ["", "| " + " | ".join(["Method", "VQA_A", "VQA_T", "IS", "SD-Score", "Vis. Qual.", "paper Vis. Qual."]) + " |", "|" + "---|" * 7]
        for n in names:
            if n in t6:
                pa = PAPER_T6.get(ARM_LABEL.get(n, n))
                md.append("| " + " | ".join([ARM_LABEL.get(n, n)] + ["-" if t6[n][k] is None else f"{t6[n][k]:.2f}" for k in T6] + [f"{pa[4]:.2f}" if pa else "-"]) + " |")
        if res.get("table6_checks"):
            md += ["", "Table 6 checks: " + ", ".join(f"{k}={'-' if v is None else ('O' if v else 'X')}" for k, v in res["table6_checks"].items())]
    write_atomic(p + ".md", "\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clips"); c.add_argument("--meta", required=True); c.add_argument("--video_dir", required=True)
    c.add_argument("--root", default="."); c.add_argument("--min_frames", type=int, default=61); c.add_argument("--n", type=int, required=True)
    c.add_argument("--seed", type=int, default=0); c.add_argument("--out", required=True)
    p = sub.add_parser("prompts"); p.add_argument("--bench", required=True); p.add_argument("--n", type=int, default=160); p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("captions"); q.add_argument("--gen_dir", required=True); q.add_argument("--out", required=True)
    t = sub.add_parser("table"); t.add_argument("--arm", action="append", required=True); t.add_argument("--ref", default="no_motion")
    t.add_argument("--out_dir", required=True); t.add_argument("--prompts", default="", help="prompts.csv (있으면 평가 prompt 집합이 같은지 확인)")
    a = ap.parse_args(argv)
    return {"clips": cmd_clips, "prompts": cmd_prompts, "captions": cmd_captions, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
