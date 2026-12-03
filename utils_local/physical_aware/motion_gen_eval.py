"""PGML (baseline) · ours (LPMC) motion loss LoRA 가 실제 생성 영상의 motion loss 를 낮추는가, 그리고 그 loss 가 full VJS 와 상관이 있는가 (2026-11-24).

  python -m utils_local.physical_aware.motion_gen_eval losses --gen_dir <gen out> --out <record>/motion_losses.jsonl [--batch_size 8] [--device cuda]
  python -m utils_local.physical_aware.motion_gen_eval table  --arm <이름>=<gen out>,<losses jsonl>,<VJS measure out> [--arm …] \
         --base <base arm 이름> --out_dir <eval>

losses: gen.py 출력 (list.csv + latents/<id>.pt, 정규화 latent [48, F, h, w]) 마다 학습과 같은 함수·인자로
        pgml      = PGML full composite (lora_train/losses/motion.py PgmlLoss: trans·rot·scale, τ 0.1)
        pgml_trans= PGML translation 항 (PgmlTransLoss)
        lpmc      = ours LPMC translation (OursTransLoss)
        을 재서 한 줄 (id, 세 값). 학습의 x̂0 대신 생성 끝 latent (깨끗한 x0) 에 바로 검. batch: latent 크기가 같은 것끼리 batch_size 개씩.
        이어 하기: jsonl 에 유한 값이 있는 id 는 건너뜀 (tmp 없이 줄 단위 append + flush; 끊긴 마지막 줄은 무시).
table:  arm 마다 영상별 (motion 세 값, full VJS = measure scores.jsonl 의 score) 를 id 로 맞춰
        ① arm 평균·95% bootstrap CI, base 대비 짝 (같은 prompt·seed) 차이 평균·CI·부호 검정 p (motion 은 낮을수록, VJS 는 높을수록 좋음)
        ② 영상 단위 상관: 모든 arm 을 합친 것과 arm 안 (Spearman ρ, Kendall τ_b, p), 그리고 prompt 안 순위 상관 평균 (prompt 효과 제거)
        → <out_dir>/motion_vs_vjs.{json,csv}, motion_vs_vjs_videos.csv, motion_vs_vjs.png. 값이 빠진 영상이 있으면 쓰지 않고 exit 3."""
import argparse
import csv
import json
import math
import os
import random

import torch

MOTION = ("pgml", "pgml_trans", "lpmc")


def _fns():
    from utils_local.lora_train.losses import motion as M
    return {"pgml": lambda V: M.PgmlLoss.fn(V, **M.pgml_kwargs()), "pgml_trans": M.PgmlTransLoss.fn, "lpmc": M.OursTransLoss.fn}


def read_list(gen_dir):
    rows = list(csv.DictReader(open(os.path.join(gen_dir, "list.csv"), newline="")))
    out = []
    for r in rows:
        vid = os.path.splitext(os.path.basename(r["video"]))[0]
        lid = f"{r['prompt_id']}_s{r['seed']}"
        out.append({"id": vid, "video": r["video"], "prompt": r.get("prompt", ""), "lat": os.path.join(gen_dir, "latents", lid + ".pt"), "prompt_id": r["prompt_id"], "seed": r["seed"]})
    return out


def read_jsonl(p):
    d = {}
    if not os.path.exists(p):
        return d
    for line in open(p):
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue                                                  # 끊긴 마지막 줄
        d[j["id"]] = j
    return d


def finite_row(j, keys):
    return j is not None and all(isinstance(j.get(k), (int, float)) and math.isfinite(j[k]) for k in keys)


def lat_fp(p):
    """latent 내용 sha256 앞 16 (Codex r2: 크기·mtime 만으로는 부족)."""
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def cmd_losses(a):
    items = read_list(a.gen_dir)
    done = read_jsonl(a.out)
    todo = [it for it in items if not (finite_row(done.get(it["id"]), MOTION) and os.path.exists(it["lat"])
                                       and done[it["id"]].get("lat_fp") == lat_fp(it["lat"]))]       # latent 이 바뀌면 다시 잼 (Codex r1)
    print(f"[motion_gen_eval] {a.gen_dir}: {len(items)} 영상, 남은 {len(todo)}", flush=True)
    if not todo:
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fns, dev = _fns(), torch.device(a.device)
    bad = 0
    if os.path.exists(a.out) and os.path.getsize(a.out):                # 끊긴 마지막 줄 뒤에 붙지 않게 (Codex r1)
        with open(a.out, "rb") as f_:
            f_.seek(-1, 2)
            if f_.read(1) != b"\n":
                with open(a.out, "a") as g_:
                    g_.write("\n")
    with open(a.out, "a") as f:
        for k in range(0, len(todo), a.batch_size):
            chunk = todo[k:k + a.batch_size]
            lats = []
            for it in chunk:
                if not os.path.exists(it["lat"]):
                    raise SystemExit(f"[motion_gen_eval] latent 없음: {it['lat']}")
                lats.append(torch.load(it["lat"], map_location="cpu", weights_only=False).float())
            shapes = {tuple(x.shape) for x in lats}
            groups = [lats] if len(shapes) == 1 else [[x] for x in lats]       # 크기가 다르면 하나씩
            vals = {m: [] for m in MOTION}
            for g in groups:
                V = torch.stack(g).to(dev)
                with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
                    for m, fn in fns.items():
                        if m == "lpmc":                               # 영상마다: 유효 위치가 없으면 (valid_frac 0) loss 0 이 나오므로 결측 처리 (Codex r2)
                            for j in range(V.shape[0]):
                                r_ = fn(V[j:j + 1])
                                vals[m].append(float(r_["per_video"][0]) if float(r_["valid_frac"]) > 0 else float("nan"))
                        else:
                            vals[m] += [float(x) for x in fn(V)["per_video"].float().cpu()]
            for i, it in enumerate(chunk):
                row = {"id": it["id"], "prompt_id": it["prompt_id"], "seed": it["seed"], "lat_fp": lat_fp(it["lat"]), **{m: vals[m][i] for m in MOTION}}
                if not finite_row(row, MOTION):
                    bad += 1                                          # 유한하지 않으면 쓰지 않음 (다시 돌리면 다시 잼)
                    continue
                f.write(json.dumps(row) + "\n"); f.flush()
    done = read_jsonl(a.out)                                          # 다시 읽어 모든 영상이 있는지 확인
    miss = [it["id"] for it in items if not (finite_row(done.get(it["id"]), MOTION) and done[it["id"]].get("lat_fp") == lat_fp(it["lat"]))]
    if bad or miss:
        print(f"[motion_gen_eval] 값이 없는 영상 {len(miss)} 개 (유한하지 않음 {bad}) → 같은 명령으로 다시", flush=True)
        return 3
    return 0


# ---------------------------------------------------------------- 통계
def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); k = 0
    while k < len(o):
        m = k
        while m + 1 < len(o) and v[o[m + 1]] == v[o[k]]:
            m += 1
        for j in range(k, m + 1):
            r[o[j]] = (k + m) / 2
        k = m + 1
    return r


def pearson(x, y):
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x)); sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else None


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def kendall_b(x, y):
    n = len(x); c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                c += 1
            else:
                d += 1
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / den if den else None


def perm_p(x, y, stat, n_perm=2000, seed=0):
    """두쪽 순열 검정 p (y 를 섞음)."""
    s0 = stat(x, y)
    if s0 is None:
        return None
    g = random.Random(seed); y2 = list(y); hit = 0
    for _ in range(n_perm):
        g.shuffle(y2)
        s = stat(x, y2)
        if s is not None and abs(s) >= abs(s0) - 1e-12:
            hit += 1
    return (hit + 1) / (n_perm + 1)


def boot_ci(v, n=2000, seed=0):
    if not v:
        return [None, None]
    g = random.Random(seed); m = []
    for _ in range(n):
        s = [v[g.randrange(len(v))] for _ in v]
        m.append(sum(s) / len(s))
    m.sort()
    return [m[int(0.025 * n)], m[int(0.975 * n) - 1]]


def cluster_boot_ci(rows, f, n=2000, seed=0):
    """prompt 단위 cluster bootstrap: prompt 를 복원 추출해 그 prompt 의 모든 영상 값을 씀 → 평균의 95% CI (Codex r1: 같은 prompt 영상은 독립 아님)."""
    by = {}
    for r in rows:
        v = f(r)
        if v is not None:
            by.setdefault(r["prompt_id"], []).append(v)
    keys = sorted(by)
    if not keys:
        return [None, None]
    g = random.Random(seed); m = []
    for _ in range(n):
        vs = [x for _ in keys for x in by[keys[g.randrange(len(keys))]]]
        m.append(sum(vs) / len(vs))
    m.sort()
    return [m[int(0.025 * n)], m[int(0.975 * n) - 1]]


def prompt_signflip_p(rows, f, n=20000, seed=0):
    """prompt 마다 짝 차이 평균 → prompt 단위 부호 뒤집기 순열 검정 (두쪽). prompt 수가 작으면 모든 경우를 셈."""
    by = {}
    for r in rows:
        by.setdefault(r["prompt_id"], []).append(f(r))
    d = [sum(v) / len(v) for v in by.values()]
    if not d:
        return None, 0
    s0 = abs(sum(d)); k = len(d)
    if k <= 16:
        hit = sum(1 for mask in range(2 ** k) if abs(sum(x if (mask >> i) & 1 else -x for i, x in enumerate(d))) >= s0 - 1e-12)
        return hit / 2 ** k, k
    g = random.Random(seed); hit = 0
    for _ in range(n):
        if abs(sum(x if g.random() < .5 else -x for x in d)) >= s0 - 1e-12:
            hit += 1
    return (hit + 1) / (n + 1), k


def sign_p(diffs):
    nz = [d for d in diffs if d != 0]
    n, k = len(nz), sum(1 for d in nz if d > 0)
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cluster_perm_p(rows, m, stat, n_perm, within_prompt=False, seed=0):
    """(prompt, seed) 묶음 단위 순열 검정 (Codex r2): 묶음 k 의 VJS (arm 별) 를 묶음 π(k) 의 motion 에 arm 끼리 맞춰 붙임
    → 같은 prompt·seed 를 공유하는 arm 의 의존과 arm 효과를 지킴. within_prompt=True 면 같은 prompt 안 묶음끼리만 섞음."""
    x = [r[m] for r in rows]; y = [r["vjs"] for r in rows]
    s0 = stat(x, y)
    if s0 is None:
        return None
    pos = {(r["key"], r["arm"]): i for i, r in enumerate(rows)}
    keys = sorted({r["key"] for r in rows}); pk = {r["key"]: r["prompt_id"] for r in rows}
    arms = sorted({r["arm"] for r in rows})
    grp = {}
    for k in keys:
        grp.setdefault(pk[k] if within_prompt else "", []).append(k)
    g = random.Random(seed); hit = 0
    for _ in range(n_perm):
        y2 = list(y)
        for ks in grp.values():
            sh = list(ks); g.shuffle(sh)
            for k_dst, k_src in zip(ks, sh):
                for a_ in arms:
                    if (k_dst, a_) in pos and (k_src, a_) in pos:
                        y2[pos[(k_dst, a_)]] = y[pos[(k_src, a_)]]
        s = stat(x, y2)
        if s is not None and abs(s) >= abs(s0) - 1e-12:
            hit += 1
    return (hit + 1) / (n_perm + 1)


def corr_block(rows, m, n_perm, seed=0):
    """Spearman·Kendall. p_cluster = (prompt, seed) 묶음 전체 순열 (모든 영상 상관의 귀무가설), p_within_prompt = 같은 prompt 안 묶음끼리만 순열."""
    x = [r[m] for r in rows]; y = [r["vjs"] for r in rows]
    return {"n": len(x), "spearman": spearman(x, y), "spearman_p_cluster": cluster_perm_p(rows, m, spearman, n_perm, False, seed),
            "spearman_p_within_prompt": cluster_perm_p(rows, m, spearman, n_perm, True, seed),
            "kendall_b": kendall_b(x, y), "kendall_p_cluster": cluster_perm_p(rows, m, kendall_b, n_perm, False, seed)}


def prompt_level(rows, m):
    """prompt 단위 상관: prompt 마다 (arm·seed 평균) motion 과 VJS 의 Spearman (prompt 수가 표본)."""
    by = {}
    for r in rows:
        by.setdefault(r["prompt_id"], []).append(r)
    x = [sum(r[m] for r in v) / len(v) for v in by.values()]; y = [sum(r["vjs"] for r in v) / len(v) for v in by.values()]
    return {"n_prompts": len(x), "spearman": spearman(x, y), "spearman_p": perm_p(x, y, spearman, 5000)}


def within_prompt(rows, m, n_perm):
    """prompt 마다 영상 순위 상관 (Spearman) 의 평균 → prompt 사이 차이를 뺀 상관. p = 영상 순열을 prompt 안에서만 섞은 순열 검정."""
    by = {}
    for r in rows:
        by.setdefault(r["prompt_id"], []).append(r)
    groups = [g for g in by.values() if len(g) >= 3]

    def stat(gs):
        v = [spearman([r[m] for r in g], [r["vjs"] for r in g]) for g in gs]
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else None
    s0 = stat(groups)
    if s0 is None:
        return {"n_prompts": len(groups), "mean_spearman": None, "p": None}
    rng = random.Random(1); hit = 0
    for _ in range(n_perm):
        gs = []
        for g in groups:
            vj = [r["vjs"] for r in g]; rng.shuffle(vj)
            gs.append([dict(r, vjs=v) for r, v in zip(g, vj)])
        s = stat(gs)
        if s is not None and abs(s) >= abs(s0) - 1e-12:
            hit += 1
    return {"n_prompts": len(groups), "mean_spearman": s0, "p": (hit + 1) / (n_perm + 1)}


def read_vjs(d):
    out = {}
    for fn in sorted(os.listdir(d)):
        if fn.startswith("scores") and fn.endswith(".jsonl"):
            for k, j in read_jsonl(os.path.join(d, fn)).items():
                if isinstance(j.get("score"), (int, float)) and math.isfinite(j["score"]):
                    out[k] = float(j["score"])
    return out


def cmd_table(a):
    arms = []
    for s in a.arm:
        name, rest = s.split("=", 1)
        g, lj, vd = rest.split(",")
        arms.append((name, g, lj, vd))
    names = [x[0] for x in arms]
    bases = [b for b in a.base.split(",") if b]
    if not bases or any(b not in names for b in bases):
        raise SystemExit(f"[motion_gen_eval] --base {a.base} 가 --arm 에 없음")
    data, missing = {}, []
    for name, g, lj, vd in arms:
        items = read_list(g); ls = read_jsonl(lj); vj = read_vjs(vd)
        smt = max((os.stat(os.path.join(vd, f_)).st_mtime for f_ in os.listdir(vd) if f_.startswith("scores") and f_.endswith(".jsonl")), default=0)
        rows = []
        for it in items:
            l = ls.get(it["id"]); v = vj.get(it["video"])            # measure 의 id = list.csv 의 video 열 그대로
            vp = os.path.join(g, it["video"])
            stale = (not os.path.exists(it["lat"]) or (l or {}).get("lat_fp") != lat_fp(it["lat"])     # latent 이 바뀜 (Codex r2)
                     or not os.path.exists(vp) or os.stat(vp).st_mtime > smt)                          # 영상이 VJS 기록보다 새것
            if stale or not finite_row(l, MOTION) or v is None:
                missing.append(f"{name}:{it['id']}"); continue
            rows.append({"arm": name, "id": it["id"], "key": f"{it['prompt_id']}_s{it['seed']}", "prompt_id": it["prompt_id"], "prompt": it["prompt"],
                         "seed": it["seed"], "vjs": v, **{m: l[m] for m in MOTION}})
        data[name] = rows
    if missing:
        print(f"[motion_gen_eval] 값이 빠진 영상 {len(missing)} 개 (예 {missing[:5]}) → 표를 쓰지 않음", flush=True)
        return 3
    ref = {r["key"]: r["prompt"] for r in data[names[0]]}             # arm 끼리 같은 (prompt, seed) 집합·같은 prompt 글 (Codex r1)
    for n in names:
        got = {r["key"]: r["prompt"] for r in data[n]}
        if got != ref:
            print(f"[motion_gen_eval] arm {n} 의 (prompt, seed) 집합이나 prompt 글이 {names[0]} 과 다름 → 표를 쓰지 않음", flush=True)
            return 3
    os.makedirs(a.out_dir, exist_ok=True)
    res = {"bases": bases, "metrics": list(MOTION) + ["vjs"], "stats": "CI = prompt cluster bootstrap; p_vs = prompt 단위 짝 차이 평균의 부호 뒤집기 순열 검정",
           "arms": {}, "corr": {}}
    flat = []
    for name in names:
        rows = data[name]; ent = {"n": len(rows)}
        for m in list(MOTION) + ["vjs"]:
            v = [r[m] for r in rows]
            ent[m] = {"mean": sum(v) / len(v), "ci95": cluster_boot_ci(rows, lambda r, m=m: r[m])}
            for b in bases:
                if name == b:
                    continue
                bm = {r["key"]: r[m] for r in data[b]}
                dif = [r[m] - bm[r["key"]] for r in rows]
                pv, k = prompt_signflip_p(rows, lambda r, m=m, bm=bm: r[m] - bm[r["key"]])
                ent[m][f"vs_{b}"] = {"d": sum(dif) / len(dif), "d_ci95": cluster_boot_ci(rows, lambda r, m=m, bm=bm: r[m] - bm[r["key"]]),
                                     "p": pv, "n_prompts": k, "n_pairs": len(dif), "frac_lower": sum(1 for d in dif if d < 0) / len(dif)}
        res["arms"][name] = ent
        flat += [dict(r) for r in rows]
    all_rows = flat
    for m in MOTION:
        res["corr"][m] = {"pooled": corr_block(all_rows, m, a.n_perm),
                          "within_prompt_pooled": within_prompt(all_rows, m, a.n_perm),
                          "prompt_level": prompt_level(all_rows, m),
                          "per_arm": {n: corr_block(data[n], m, a.n_perm) for n in names},
                          "arm_means": {"spearman": spearman([res["arms"][n][m]["mean"] for n in names], [res["arms"][n]["vjs"]["mean"] for n in names])}}
    p = os.path.join(a.out_dir, "motion_vs_vjs")
    with open(p + ".json.tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(p + ".json.tmp", p + ".json")
    with open(p + ".csv.tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "n"] + [f"{m}_{k}" for m in list(MOTION) + ["vjs"] for k in ["mean"] + [f"d_vs_{b}" for b in bases] + [f"p_vs_{b}" for b in bases]])
        for n in names:
            e = res["arms"][n]
            w.writerow([n, e["n"]] + [x for m in list(MOTION) + ["vjs"] for x in [e[m]["mean"]] + [e[m].get(f"vs_{b}", {}).get("d") for b in bases]
                                      + [e[m].get(f"vs_{b}", {}).get("p") for b in bases]])
    os.replace(p + ".csv.tmp", p + ".csv")
    with open(p + "_videos.csv.tmp", "w", newline="") as f:
        w = csv.writer(f); cols = ["arm", "id", "prompt_id", "seed", "vjs"] + list(MOTION); w.writerow(cols)
        for r in all_rows:
            w.writerow([r[c] for c in cols])
    os.replace(p + "_videos.csv.tmp", p + "_videos.csv")
    ok_plot = False
    try:
        plot(res, data, names, p + ".png"); ok_plot = True
    except Exception as e:
        print(f"[motion_gen_eval] 그림 실패: {e}", flush=True)
    print(json.dumps({m: {k: res["corr"][m]["pooled"][k] for k in ("spearman", "spearman_p_cluster")} for m in MOTION}), flush=True)
    return 0 if ok_plot else 4


def plot(res, data, names, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, m in enumerate(MOTION):
        a_ = ax[0, j]
        mu = [res["arms"][n][m]["mean"] for n in names]; ci = [res["arms"][n][m]["ci95"] for n in names]
        a_.bar(range(len(names)), mu, color=[cols[i % len(cols)] for i in range(len(names))],
               yerr=[[x - c[0] for x, c in zip(mu, ci)], [c[1] - x for x, c in zip(mu, ci)]], capsize=3)
        a_.set_xticks(range(len(names))); a_.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
        lo = min(c[0] for c in ci); hi = max(c[1] for c in ci); a_.set_ylim(lo - 0.15 * (hi - lo + 1e-9), hi + 0.15 * (hi - lo + 1e-9))
        a_.set_title(f"generated videos: {m} (lower = better)", fontsize=9); a_.grid(alpha=.3, axis="y")
        b_ = ax[1, j]
        for i, n in enumerate(names):
            b_.scatter([r[m] for r in data[n]], [r["vjs"] for r in data[n]], s=10, alpha=.7, color=cols[i % len(cols)], label=n)
        c = res["corr"][m]
        fm = lambda x, f=".2f": "n/a" if x is None else format(x, f)
        b_.set_title(f"{m} vs full VJS: pooled ρ={fm(c['pooled']['spearman'])} (p={fm(c['pooled']['spearman_p_cluster'], '.3f')}), "
                     f"within-prompt ρ={fm(c['within_prompt_pooled']['mean_spearman'])}", fontsize=8)
        b_.set_xlabel(m); b_.set_ylabel("full VJS"); b_.grid(alpha=.3)
    ax[1, 0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out + ".tmp.png", dpi=110); plt.close(fig)
    os.replace(out + ".tmp.png", out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("losses"); s.add_argument("--gen_dir", required=True); s.add_argument("--out", required=True)
    s.add_argument("--batch_size", type=int, default=8); s.add_argument("--device", default="cuda")
    t = sub.add_parser("table"); t.add_argument("--arm", action="append", required=True); t.add_argument("--base", required=True)
    t.add_argument("--out_dir", required=True); t.add_argument("--n_perm", type=int, default=2000)
    a = ap.parse_args(argv)
    if a.cmd == "losses" and a.batch_size < 1:
        raise SystemExit("--batch_size ≥ 1")
    return cmd_losses(a) if a.cmd == "losses" else cmd_table(a)


if __name__ == "__main__":
    raise SystemExit(main())
