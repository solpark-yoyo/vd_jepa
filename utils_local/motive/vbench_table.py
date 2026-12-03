"""[motive] VBench 6 차원 표 (CPU) — MOTIVE 논문 Table 1 꼴 (사용자 지정 2026-11-30).

  python -m utils_local.motive.vbench_table --arm base=<…/eval/vbench/<setting>/vbench_per_video.jsonl> --arm motive=<…> … \
      [--base base] [--dims <6 개 기본>] [--n_boot 10000] [--seed 0] [--res_caption 352×640×81] [--arm_dir <이름>=<arm 폴더> …] [--prompts <videophy.txt>] --out_dir <…/_tables/<setting>/vbench_<hash>>
입력 = utils_local/motive/vbench_eval.py 의 vbench_per_video.jsonl (영상마다 차원 점수 0–1, src). arm 하나에 파일 하나 (FT seed 1 개).
본 표 (논문처럼 숫자만): 머리 "Wan2.2-TI2V-5B" 아래 열 Subj.·Bg.·Mot.·Dyn.·Aesth.·Img. (%, 소수 1 자리, 열마다 최고값 굵게 — md **, LaTeX \\textbf;
  소수 1 자리 반올림 값이 같으면 모두 굵게). 행 = Base, Full FT, Random, Motion mag., V-JEPA, WMReward, MOTIVE w/o MM, MOTIVE, (가로줄) ours (VoE);
  없는 arm 은 '–'. 캡션 "All selection methods use <K/N>% of training data (K= of N=); n=<N> videos (first <N> VideoPhy prompts), <res>, <FT>" + MOTIVE 와
  다른 점. 값은 입력 메타에서 (Codex r2): K/N = arm 의 record/selection/selection.json (base·full_ft 제외 모두 같을 때), FT = results/ckpt/conf.json
  (mode·rank; base 제외 모두 같을 때), prompt = base manifest caption 이 --prompts 파일 앞 n 줄과 같은 집합일 때. 확인 못 하면 'unverified'.
본 표 아래 별도 표: 95% CI (영상 점수 × 100 의 평균, 영상 bootstrap --n_boot 회 seed --seed; utils_local.phyco.arm_eval.boot) ·
  Δ vs Base (같은 영상 짝 bootstrap 95% CI + 부호 검정 p, arm_eval.sign_p).
  subject·background 는 공식 집계처럼 (n_frames − 1) 가중 평균 (+ 같은 재표집의 가중 bootstrap); frame 수가 모두 같으면 영상 평균·arm_eval.boot 와 같음.
  vbench.json 의 gen (조건·영상 sha·caption 지문) 을 다시 계산해 per_video 줄의 gen 과 대조 (Codex r2: 점수·조건 파일 세대가 섞이지 않게).
  imaging_quality 는 공식 영상 값 (0–100) / 100 을 다시 × 100 → MOTIVE 표와 같은 % 단위.
검사 (Codex r1): 짝 = 같은 영상 이름 + 같은 caption (vbench_eval 이 manifest 에서 기록) 일 때만, 영상 집합이 base 와 같아야 함,
  arm 마다 vbench.json 의 평가 조건 (차원별 code·가중치 지문·인자) 이 같아야 함, 영상 파일 sha256·manifest caption 이 채점 때와 같아야 함
  (아니면 멈춤 → vbench_eval 을 다시), 점수가 유한하지 않으면 멈춤.
출력 (<out_dir>, tmp → rename): vbench_table.{md,tex,json} (tex = booktabs: 본 표 + CI 표 + Δ 표), vbench_delta.json, table_arms.txt.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

from utils_local.motive.table import DISPLAY, ORDER
from utils_local.motive.vbench_eval import DIMS6
from utils_local.phyco.arm_eval import boot, sign_p

HEAD = {"subject_consistency": "Subj.", "background_consistency": "Bg.", "motion_smoothness": "Mot.", "dynamic_degree": "Dyn.",
        "aesthetic_quality": "Aesth.", "imaging_quality": "Img."}
NAME = {"base": "Base", "full_ft": "Full FT", "random": "Random", "motion_magnitude": "Motion mag.", "vjepa_feat": "V-JEPA",
        "wmreward": "WMReward", "motive_wo_motion_mask": "MOTIVE w/o MM", "motive": "MOTIVE", "voe_surprise": "ours (VoE)"}
OURS = ("voe_surprise",)                                     # 가로줄 아래 묶음
MODEL = "Wan2.2-TI2V-5B"
CAPTION = "{sel}; n={n} videos ({prompts}), {res}, {ft}."
DIFF = ("Differences from MOTIVE (Table 1): prompts = {prompts} (MOTIVE: its own 50 motion prompts); "
        "resolution {res} (MOTIVE: 480×832×81); {ft} (MOTIVE: full fine-tuning).")
NOTE_PROMPTS = "MOTIVE 는 자체 motion prompt 50 개, 우리는 {prompts_ko} 영상 (해석) — 같은 6 차원·같은 공식 code 지만 prompt 집합이 달라 논문 수치와 직접 비교하지 않음."
UNK = "unverified"
WEIGHTED = ("subject_consistency", "background_consistency")   # 공식 집계 = Σ video_sim / Σ (frame 수 − 1)
DASH = "–"


def read_arm(path, dims, what):
    """vbench_per_video.jsonl + 같은 폴더의 vbench.json → (점수 %, src, n_frames, caption, cond).
    신선도 검사 (Codex r1): 영상 파일 sha256 = 기록 sha, manifest (vbench.json 의 manifest) caption = 기록 caption, manifest 영상 집합 = 기록 집합."""
    import csv
    from utils_local.motive.common import content_sha
    if not os.path.isfile(path):
        raise SystemExit(f"[vbench_table] {what}: 파일 없음 ({path})")
    meta_p = os.path.join(os.path.dirname(path), "vbench.json")
    try:
        meta = json.load(open(meta_p))
    except (OSError, ValueError):
        raise SystemExit(f"[vbench_table] {what}: vbench.json 없음·깨짐 ({meta_p})")
    from utils_local.motive.vbench_eval import gen_fp
    gen = meta.get("gen")
    if not gen or gen != gen_fp(meta.get("cond"), meta.get("video_sha256"), meta.get("captions")):
        raise SystemExit(f"[vbench_table] {what}: vbench.json 의 세대 지문 (gen) 이 없거나 내용과 다름 ({meta_p}) → vbench_eval 을 다시")
    out, src, nf, cap = {}, {}, {}, {}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        v = r.get("video")
        if not v or v in out:
            raise SystemExit(f"[vbench_table] {what}: 빈·겹친 video {v}")
        vals = []
        for d in dims:
            x = r.get(d)
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise SystemExit(f"[vbench_table] {what}: {v} 의 {d} 점수가 없거나 유한하지 않음")
            vals.append(100.0 * float(x))
        out[v] = vals
        src[v] = r.get("src") or {}
        nf[v] = r.get("n_frames")
        cap[v] = r.get("caption")
        if r.get("gen") != gen or r.get("video_sha256") != (meta.get("video_sha256") or {}).get(v) or cap[v] != (meta.get("captions") or {}).get(v):
            raise SystemExit(f"[vbench_table] {what}: {v} 줄이 vbench.json 과 다른 세대 (gen·sha·caption) → vbench_eval 을 다시 (Codex r2)")
        vp = os.path.join(meta.get("videos") or "", v)
        if not r.get("video_sha256") or not os.path.isfile(vp) or content_sha(vp) != r["video_sha256"]:
            raise SystemExit(f"[vbench_table] {what}: {v} 영상이 없거나 채점 뒤 바뀜 ({vp}) → vbench_eval 을 다시")
    man = meta.get("manifest") or ""
    if not os.path.isfile(man):
        raise SystemExit(f"[vbench_table] {what}: manifest 없음 ({man})")
    mrows = {os.path.basename(x["video"]): (x.get("caption", x.get("prompt")) or "").strip() for x in csv.DictReader(open(man, newline="", encoding="utf-8"))}
    if sorted(meta.get("video_sha256") or {}) != sorted(out):
        raise SystemExit(f"[vbench_table] {what}: vbench.json 과 per_video 의 영상 집합이 다름")
    if sorted(mrows) != sorted(out) or any(mrows[v] != cap[v] for v in out):
        raise SystemExit(f"[vbench_table] {what}: manifest ({man}) 의 영상·caption 이 VBench 기록과 다름 → vbench_eval 을 다시")
    cond = {d: (meta.get("cond") or {}).get(d) for d in dims}
    if any(c is None for c in cond.values()):
        raise SystemExit(f"[vbench_table] {what}: vbench.json 에 차원 조건이 없음 ({meta_p})")
    return out, src, nf, cap, cond


def weights(data, vids):
    """subject·background 의 공식 frame 가중치 (n_frames − 1). arm 사이 같은 영상의 frame 수가 다르거나 모르면 멈춤."""
    w = []
    for v in vids:
        f = {data[n][2][v] for n in data}
        if len(f) != 1 or not isinstance(next(iter(f)), int) or next(iter(f)) < 2:
            raise SystemExit(f"[vbench_table] {v}: arm 사이 frame 수가 다르거나 없음 ({f}) → frame 가중 집계를 할 수 없음")
        w.append(next(iter(f)) - 1)
    return np.asarray(w, float)


def wmean(x, w=None):
    x = np.asarray(x, float)
    return float(x.mean()) if w is None else float((x * w).sum() / w.sum())


def wboot(x, w, n_boot, seed):
    """영상 bootstrap 95% CI. w 없거나 모두 같으면 arm_eval.boot 그대로 (motive.table 과 같은 숫자), 아니면 같은 재표집의 가중 평균."""
    if w is None or len(set(np.asarray(w).tolist())) == 1:
        return boot(x, n_boot, seed)
    x = np.asarray(x, float); rng = np.random.default_rng(seed); m = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        m.append((x[i] * w[i]).sum() / w[i].sum())
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def build(arms, base, dims, n_boot, seed):
    if base not in arms:
        raise SystemExit(f"[vbench_table] base arm {base} 없음 (arm: {list(arms)})")
    data = {n: read_arm(p, dims, n) for n, p in arms.items()}
    vids = sorted(data[base][0])
    for n, (d, _, _, cap, cond) in data.items():
        if sorted(d) != vids:
            extra, lack = sorted(set(d) - set(vids)), sorted(set(vids) - set(d))
            raise SystemExit(f"[vbench_table] {n}: 영상 집합이 base 와 다름 (더 {extra[:3]} / 빠짐 {lack[:3]})")
        bad = [v for v in vids if cap[v] != data[base][3][v]]
        if bad:                                                          # 짝 = 같은 파일 이름 + 같은 caption (Codex r1)
            raise SystemExit(f"[vbench_table] {n}: caption 이 base 와 다른 영상 {bad[:3]} ({len(bad)}) → 짝을 지을 수 없음")
        if cond != data[base][4]:                                        # 같은 평가 조건 (code·가중치·인자) 만 한 표에
            diff = [d for d in dims if cond[d] != data[base][4][d]]
            raise SystemExit(f"[vbench_table] {n}: VBench 평가 조건이 base 와 다름 (차원 {diff})")
    names = [n for n in ORDER if n in arms] + [n for n in arms if n not in ORDER]
    res = {"base": base, "dims": list(dims), "n_videos": len(vids), "n_boot": n_boot, "seed": seed, "rows": {}, "delta": {},
           "cond": data[base][4]}
    wts = weights(data, vids)
    res["weights"] = {"dims": [d for d in dims if d in WEIGHTED], "frames": sorted(set(wts.tolist())) if wts is not None else None}
    for n in names:
        d, src, nf, _, _ = data[n]
        row = {"display": DISPLAY.get(n, n), "path": arms[n]}
        for j, dim in enumerate(dims):
            x = [d[v][j] for v in vids]
            w = wts if dim in WEIGHTED else None
            row[dim] = {"mean": wmean(x, w), "ci95": wboot(x, w, n_boot, seed), "weighted": w is not None,
                        "src": sorted({str(src[v].get(dim, "?")) for v in vids})}
        frames = {nf[v] for v in vids if nf[v] is not None}
        row["n_frames"] = sorted(frames)
        res["rows"][n] = row
        if n != base:
            dl = {}
            for j, dim in enumerate(dims):
                diff = [d[v][j] - data[base][0][v][j] for v in vids]
                w = wts if dim in WEIGHTED else None
                dl[dim] = {"diff": wmean(diff, w), "ci95": wboot(diff, w, n_boot, seed), "p": sign_p(diff),
                           "n_pos": int(sum(z > 0 for z in diff)), "n_neg": int(sum(z < 0 for z in diff))}
            res["delta"][n] = dl
    return res


def name(n):
    return NAME.get(n, DISPLAY.get(n, n))


def groups(all_arms):
    """(가로줄 위 baseline 묶음, 아래 ours 묶음) — 순서 유지."""
    return [n for n in all_arms if n not in OURS], [n for n in all_arms if n in OURS]


def best(res, dims):
    """열마다 최고값 (소수 1 자리로 반올림한 값 기준; 동률이면 모두 굵게) → {dim: 값}."""
    out = {}
    for d in dims:
        v = [round(r[d]["mean"], 1) for r in res["rows"].values()]
        out[d] = max(v) if v else None
    return out


def cell(res, n, d, top, bold):
    r = res["rows"].get(n)
    if not r:
        return DASH
    x = f"{r[d]['mean']:.1f}"
    return bold(x) if round(r[d]["mean"], 1) == top[d] else x


def ci_cell(c):
    return f"{c['mean']:.1f} [{c['ci95'][0]:.1f}, {c['ci95'][1]:.1f}]"


def d_cell(c):
    return f"{c['diff']:+.1f} [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}] p={c['p']:.3g}"


def src_note(res):
    dd = sorted({s for r in res["rows"].values() if "dynamic_degree" in r for s in r["dynamic_degree"]["src"]})
    return f"Dynamic degree 출처: {', '.join(dd)}." if dd else ""


def frame_note(res):
    fr = (res.get("weights") or {}).get("frames") or []
    if len(fr) <= 1:
        return (f"Subj.·Bg. 는 공식처럼 frame 가중 (n_frames − 1) 평균 — 영상 frame 수가 {fr[0] + 1 if fr else '?'} 로 모두 같아 영상 평균과 같음.")
    return f"Subj.·Bg. 는 공식처럼 frame 가중 (n_frames − 1 ∈ {fr}) 평균과 같은 재표집의 가중 bootstrap."


def to_md(res, all_arms, setting):
    dims = res["dims"]; top = best(res, dims); up, down = groups(all_arms)
    b = lambda x: f"**{x}**"
    row = lambda n: f"| {name(n)} | " + " | ".join(cell(res, n, d, top, b) for d in dims) + " |"
    cap = CAPTION.format(n=res["n_videos"], **setting)
    L = [f"# VBench (MOTIVE Table 1 꼴)", "", cap, "", f"| Method | {MODEL}<br>{HEAD[dims[0]]} | " + " | ".join(HEAD[d] for d in dims[1:]) + " |",
         "|---|" + "---:|" * len(dims)]
    L += [row(n) for n in up]
    if down:
        L.append("| ── | " + " | ".join("──" for _ in dims) + " |")       # 가로줄 (LaTeX \\midrule)
        L += [row(n) for n in down]
    L += ["", f"값 % (소수 1 자리), 열마다 최고값 굵게. '{DASH}' = 그 arm 의 VBench 결과 없음.",
          DIFF.format(n=res["n_videos"], **setting), NOTE_PROMPTS.format(**setting), ""]
    L += [f"## 95% CI (영상 단위 bootstrap, {res['n_boot']} 회, seed {res['seed']})", "",
          "| Method | " + " | ".join(HEAD[d] for d in dims) + " |", "|---|" + "---:|" * len(dims)]
    for n in up + down:
        r = res["rows"].get(n)
        L.append(f"| {name(n)} | " + " | ".join(ci_cell(r[d]) if r else DASH for d in dims) + " |")
    L += ["", f"FT seed 1 개 — seed 변동은 CI 에 반영 안 됨. {frame_note(res)} {src_note(res)}", ""]
    L += [f"## Δ vs {name(res['base'])} (같은 영상 짝; 짝 bootstrap 95% CI, 부호 검정 p)", "",
          "| Method | " + " | ".join(HEAD[d] for d in dims) + " |", "|---|" + "---:|" * len(dims)]
    for n in up + down:
        if n == res["base"]:
            continue
        r = res["delta"].get(n)
        L.append(f"| {name(n)} | " + " | ".join(d_cell(r[d]) if r else DASH for d in dims) + " |")
    L.append("")
    return "\n".join(L)


def tex_esc(x):
    return x.replace("%", r"\%").replace("×", r"$\times$").replace("_", r"\_")


def to_tex(res, all_arms, setting):
    dims = res["dims"]; top = best(res, dims); up, down = groups(all_arms)
    b = lambda x: rf"\textbf{{{x}}}"
    row = lambda n: f"{tex_esc(name(n))} & " + " & ".join(cell(res, n, d, top, b).replace(DASH, "--") for d in dims) + r" \\"
    k = len(dims)
    L = [r"% booktabs; utils_local/motive/vbench_table.py 가 만듦", r"\begin{table}[t]", r"\centering", r"\small",
         rf"\begin{{tabular}}{{l{'c' * k}}}", r"\toprule", rf" & \multicolumn{{{k}}}{{c}}{{{MODEL}}} \\", rf"\cmidrule(lr){{2-{k + 1}}}",
         "Method & " + " & ".join(HEAD[d] for d in dims) + r" \\", r"\midrule"]
    L += [row(n) for n in up]
    if down:
        L.append(r"\midrule"); L += [row(n) for n in down]
    L += [r"\bottomrule", r"\end{tabular}",
          rf"\caption{{{tex_esc(CAPTION.format(n=res['n_videos'], **setting))} {tex_esc(DIFF.format(n=res['n_videos'], **setting))} "
          r"Values in \%; best per column in bold.}", r"\label{tab:vbench}", r"\end{table}", ""]
    for title, fn, names in ((f"95\\% CI (video bootstrap, {res['n_boot']} resamples, seed {res['seed']})", lambda n: res["rows"].get(n), up + down),
                             (f"$\\Delta$ vs {name(res['base'])} (paired bootstrap 95\\% CI)", lambda n: res["delta"].get(n),
                              [n for n in up + down if n != res["base"]])):
        L += [r"\begin{table}[t]", r"\centering", r"\scriptsize", rf"\begin{{tabular}}{{l{'c' * k}}}", r"\toprule",
              "Method & " + " & ".join(HEAD[d] for d in dims) + r" \\", r"\midrule"]
        for n in names:
            r = fn(n)
            f = ci_cell if "CI (video" in title else d_cell
            L.append(f"{tex_esc(name(n))} & " + " & ".join(tex_esc(f(r[d])) if r else "--" for d in dims) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{title}.}}", r"\end{table}", ""]
    return "\n".join(L)


def caption_meta(arm_dirs, base, prompts_file, man_caps, res_caption):
    """캡션 값을 입력 메타에서 (Codex r2): 선택 비율 = selection.json 의 K/N (base·full_ft 제외 arm 모두 같을 때), FT = results/ckpt/conf.json 의
    mode·rank (base 제외 모두 같을 때), prompt = manifest caption 이 --prompts 파일의 앞 n 줄과 같은 집합일 때. 확인 못 하면 'unverified'."""
    sel, ft = set(), set()
    for n, d in arm_dirs.items():
        if n == base:
            continue
        if n != "full_ft":
            try:
                j = json.load(open(os.path.join(d, "record", "selection", "selection.json")))
                sel.add((int(j["K"]), int(j["N"])))
            except (OSError, ValueError, KeyError, TypeError):
                sel.add(None)
        try:
            c = json.load(open(os.path.join(d, "results", "ckpt", "conf.json")))
            ft.add((c.get("mode"), c.get("rank") if c.get("mode") == "lora" else None))
        except (OSError, ValueError):
            ft.add(None)
    if len(sel) == 1 and None not in sel:
        K, N = next(iter(sel)); sel_s = f"All selection methods use {100.0 * K / N:g}% of training data (K={K} of N={N})"
    else:
        sel_s = f"Selection size: {UNK}"
    if len(ft) == 1 and None not in ft:
        m, r = next(iter(ft)); ft_s = f"LoRA r{r}" if m == "lora" else ("full fine-tuning" if m == "full" else f"FT {m}")
    else:
        ft_s = f"FT: {UNK}"
    n = len(man_caps); pr_s, pr_ko = f"prompts: {UNK}", "prompt 출처 미확인"
    if prompts_file and os.path.isfile(prompts_file):
        lines = [l.strip() for l in open(prompts_file, encoding="utf-8") if l.strip() and not l.strip().startswith("#")]
        if sorted(lines[:n]) == sorted(man_caps):
            pr_s, pr_ko = f"first {n} VideoPhy prompts", f"VideoPhy 앞 {n} prompt"
    return {"sel": sel_s, "ft": ft_s, "prompts": pr_s, "prompts_ko": pr_ko, "res": res_caption}


def write(path, txt):
    with open(f"{path}.tmp.{os.getpid()}", "w") as f:
        f.write(txt)
    os.replace(f"{path}.tmp.{os.getpid()}", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="<이름>=<vbench_per_video.jsonl>")
    ap.add_argument("--base", default="base"); ap.add_argument("--dims", default=",".join(DIMS6))
    ap.add_argument("--n_boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res_caption", default=UNK, help="캡션의 해상도 (shell 이 setting 에서)")
    ap.add_argument("--arm_dir", action="append", default=[], help="<이름>=<arm 폴더> (selection.json·conf.json 으로 캡션 값 확인)")
    ap.add_argument("--prompts", default="", help="prompt 목록 파일 (VideoPhy videophy.txt; manifest caption 이 앞 n 줄인지 확인)")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    if a.n_boot < 1:
        raise SystemExit("[vbench_table] --n_boot ≥ 1")
    dims = [d for d in a.dims.split(",") if d]
    if not dims or any(d not in DIMS6 for d in dims) or len(set(dims)) != len(dims):
        raise SystemExit(f"[vbench_table] --dims 는 {DIMS6} 중: {a.dims}")
    arms = {}
    for spec in a.arm:
        name, sep, p = spec.partition("=")
        if not sep or not name or not p or name in arms:
            raise SystemExit(f"[vbench_table] --arm 은 <이름>=<jsonl> (이름 한 번씩): {spec}")
        arms[name] = p
    from utils_local.motive.outpath import check_out
    check_out(a.out_dir, "vbench_table")
    res = build(arms, a.base, dims, a.n_boot, a.seed)
    all_arms = ORDER + [n for n in arms if n not in ORDER]
    os.makedirs(a.out_dir, exist_ok=True)
    dirs = dict(x.split("=", 1) for x in a.arm_dir if "=" in x)
    man_caps = list(read_arm(arms[a.base], dims, a.base)[3].values())
    st = caption_meta({n: d for n, d in dirs.items() if n in arms}, a.base, a.prompts, man_caps, a.res_caption)
    md, tex = to_md(res, all_arms, st), to_tex(res, all_arms, st)
    write(os.path.join(a.out_dir, "vbench_table.json"), json.dumps({k: v for k, v in res.items() if k != "delta"}, indent=1, ensure_ascii=False))
    write(os.path.join(a.out_dir, "vbench_table.md"), md)
    write(os.path.join(a.out_dir, "vbench_table.tex"), tex)
    write(os.path.join(a.out_dir, "vbench_delta.json"), json.dumps({"base": res["base"], "delta": res["delta"]}, indent=1, ensure_ascii=False))
    write(os.path.join(a.out_dir, "table_arms.txt"), "".join(f"{n}={p}\n" for n, p in arms.items()))
    print(md, end="")
    print(f"[Done] vbench table -> {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
