"""B19: 이미 학습된 Wan2.2-5B LoRA 를 reference 논문 평가 묶음 (VideoPhy-2 · PhyGenBench 오픈 경로) 으로 비교할 때의 arm 목록 · prompt 목록 · 표.

  python -m utils_local.physbench.b19_table arms    --lora_root ckpt/lora_ckpt                       → stdout: arm 표 (tsv: code, display, group, lora)
  python -m utils_local.physbench.b19_table prompts --vp2 <csv> --pgb <csv> --seed 42 --out_dir <record>
      → prompts.csv (둘 다), prompts_{videophy2,phygenbench}.csv (bench 마다 생성 입력), captions_{videophy2,phygenbench}.csv
        (video 이름 = gen --videos_dir 의 이름 v<생성 prompt 글 sha256 앞 12>_s<seed>.mp4, utils_local/common/video_out.video_id)
  python -m utils_local.physbench.b19_table table   --arms <arms.tsv> --valid <valid_stages.tsv> --eval_dir <eval> --setting <생성 설정>
      [--arm_root <B19>/arms --vp2_setting <vp2_10_seed…> --pgb_setting <pgb10_seed…>]   → eval/B19_table.{md,csv,json}, eval/<arm>/ 에 집계 복사
  --arm_root (2026-11-19 workdir 규칙, run_B19.sh): arm 마다 method 폴더 꼴 <arm_root>/<arm>/eval/physical_aware/<bench>/<N>/ 에서 읽음
    (utils_local/common/wd_layout.eval_dir). 없으면 옛 꼴 <eval>/physical_aware/<bench>/<arm>/.
arm 은 λ 0.1 · lr 1e-4 판만 (강화판 λ 0.5 · neg 0.25 는 두 arm 의 LoRA 가 모두 끝났을 때만 별도 행). hp 폴더는 glob 이 정확히 하나여야 하고 conf.json 의 lr·rank·λ 를 확인.
표: 값은 0–1. 1 순위 지표 = VideoPhy-2 both≥4, 동률은 PhyGenBench Avg. baseline 묶음과 ours 묶음에서 각각 최고 행의 이름에 위첨자 * (완전 동률이면 모두).
평가가 없는 칸은 — 로 두고 json 의 missing 에 적음 (0 으로 채우지 않음). --valid 에 없는 (arm, bench) 는 옛 json 이 남아 있어도 표에 넣지 않음.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import sys

from utils_local.common import video_out as VO

WAN = "Wan2.2-TI2V-5B-Diffusers"
_O = f"ours/{WAN}"
_ST = "r16_lr1e-4_bs1_steps40_clips8_256x448x17"
_IN = "r16_lr1e-4_steps40_clips8_256x448x17"
# (code, 표시 이름, 묶음, lora_ckpt 아래 hp 폴더 glob, 기대 λ0 (None = 확인 안 함))
ARMS = [
    ("baseline", "baseline", "baseline", None, None),
    ("base", "base", "baseline", f"{_O}/base/B9/{_ST}_tb4265a5c", None),
    ("videorepa", "VideoREPA", "baseline", f"baselines/videorepa/{WAN}/B9/{_ST}_VideoMAEv2_L13_ds1_c0.5_m0.1_tb241f4e9", None),
    ("pgml_loss", "PGML", "baseline", f"{_O}/pgml_loss/B14/r16_bs1_steps40_clips8_256x448x17_lr1e-4_lamsched0.1_t595694af", 0.1),
    ("pgml_trans_loss", "PGML-trans", "baseline", f"{_O}/pgml_trans_loss/B14/r16_bs1_steps40_clips8_256x448x17_lr1e-4_lamsched0.1_t6c38a8e0", 0.1),
    ("aprx_vjs_loss", "ours (aprx_vjs)", "ours", f"{_O}/aprx_vjs_loss/B9/{_ST}_lamgradnorm0.1_k3_jT8s2_t55719562", 0.1),
    ("vjs_rw", "ours (vjs_rw)", "ours", f"{_O}/vjs_rw/B9/{_ST}_b1.0_s1_gall_jT8s2_t2700dce1", None),
    ("vjs_rw_contrastive", "ours (vjs_rw_temporal)", "ours", f"{_O}/vjs_rw_contrastive/B9/{_ST}_b1.0_s1_gall_jT8s2_taf6874bb", None),
    ("ours_trans_loss", "ours (lpmc_trans)", "ours", f"{_O}/ours_trans_loss/B14/r16_bs1_steps40_clips8_256x448x17_lr1e-4_lamsched0.1_tdd60ce5a", 0.1),
    ("vjs_infonce", "ours (vjs_infonce)", "ours", f"{_O}/vjs_infonce/B18/{_IN}_B4n1K1_q0.1_tau0.1_lamgradnorm0.1_t*", 0.1),
    ("vjs_infonce_temporal", "ours (vjs_infonce_temporal)", "ours", f"{_O}/vjs_infonce_temporal/B18/{_IN}_B4n1K1_q0.1_tau0.1_lamgradnorm0.1_t*", 0.1),
]
STRONG = [
    ("vjs_infonce_strong", "ours (vjs_infonce, λ0.5)", "ours", f"{_O}/vjs_infonce/B18/{_IN}_B4n2K1_q0.25_tau0.1_lamgradnorm0.5_t*", 0.5),
    ("vjs_infonce_temporal_strong", "ours (vjs_infonce_temporal, λ0.5)", "ours", f"{_O}/vjs_infonce_temporal/B18/{_IN}_B4n2K1_q0.25_tau0.1_lamgradnorm0.5_t*", 0.5),
]
DOMAINS = ("Mechanics", "Optics", "Thermal", "Material")
COLS = ["VideoPhy-2 SA ↑", "VideoPhy-2 PC ↑", "VideoPhy-2 both≥4 ↑"] + [f"PhyGenBench {d} ↑" for d in DOMAINS] + ["PhyGenBench Avg ↑"]
KEYS = ["sa", "pc", "both"] + [d.lower() for d in DOMAINS] + ["avg"]
N_PROMPTS = 10
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CODE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")


def check_code(code):
    if not _CODE.match(code) or ".." in code:
        raise SystemExit(f"[b19] arm code 는 폴더 이름 하나여야 함: {code!r}")
    return code


def inside_workdir(path):
    """출력 자리의 실제 경로 (symlink 를 따라감) 가 ROOT/workdir 안인지."""
    wd = os.path.realpath(os.path.join(ROOT, "workdir"))
    if not os.path.realpath(path).startswith(wd + os.sep):
        raise SystemExit(f"[b19] 출력 자리는 {wd} 안이어야 함: {path}")
    return path


def lora_of(root, pat, lam):
    """hp 폴더 glob → seed=0/lora.safetensors. 없으면 None (아직 학습 중), 여럿이거나 conf 가 다르면 멈춤."""
    hits = sorted(glob.glob(os.path.join(glob.escape(root), pat)))
    if len(hits) > 1:
        raise SystemExit(f"[b19] hp 폴더가 둘 이상: {pat}: {hits}")
    if not hits:
        return None
    p = os.path.join(hits[0], "seed=0", "lora.safetensors")
    if not os.path.isfile(p):
        return None
    with open(os.path.join(hits[0], "seed=0", "conf.json"), encoding="utf-8") as f:
        c = json.load(f)
    bad = [k for k, v in (("lr", 1e-4), ("rank", 16), ("lambda0", lam)) if v is not None and not (isinstance(c.get(k), (int, float)) and math.isclose(c[k], v))]
    if bad:
        raise SystemExit(f"[b19] {hits[0]}: conf.json 의 {bad} 가 기대값과 다름 ({ {k: c.get(k) for k in bad} })")
    return os.path.abspath(p)


def build_arms(root, only=()):
    """only 가 있으면 그 arm 만 확인·반환 (고르지 않은 arm 의 LoRA 는 없어도 됨)."""
    unknown = sorted(set(only) - {x[0] for x in ARMS + STRONG})
    if unknown:
        raise SystemExit(f"[b19] 모르는 arm: {unknown}")
    out = []
    for code, disp, group, pat, lam in ARMS:
        if only and code not in only:
            continue
        p = "" if pat is None else lora_of(root, pat, lam)
        if p is None:
            raise SystemExit(f"[b19] LoRA 없음: {code} ({pat})")
        out.append((code, disp, group, p))
    if only and not set(only) & {x[0] for x in STRONG}:                 # 강화판을 고르지 않은 제한 실행은 강화판을 확인하지 않음
        return out
    st = [(c, d, g, lora_of(root, pat, lam)) for c, d, g, pat, lam in STRONG]
    return out + ([x for x in st if not only or x[0] in only] if all(x[3] for x in st) else [])   # 강화판은 두 arm 이 다 끝났을 때만


def read_arms(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def safe_tmp(path):
    """path 옆의 임시 파일 이름. 그 자리가 symlink 면 밖의 파일을 덮어쓰게 되므로 멈춤."""
    tmp = path + ".tmp"
    if os.path.islink(tmp):
        raise SystemExit(f"[b19] 임시 파일 자리가 symlink: {tmp}")
    return tmp


def write_csv(path, header, rows):
    tmp = safe_tmp(path)
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    os.replace(tmp, path)


def make_prompts(vp2, pgb, seed, out_dir):
    """짧은 원문 prompt (caption 열) 만 씀. upsampled_caption 은 쓰지 않음."""
    sets = {}
    for name, path in (("videophy2", vp2), ("phygenbench", pgb)):
        with open(path, newline="", encoding="utf-8") as f:
            sets[name] = [(r["prompt_id"], r["caption"]) for r in csv.DictReader(f)]
        if len(sets[name]) != N_PROMPTS:
            raise SystemExit(f"[b19] {path}: prompt {len(sets[name])} 개 ({N_PROMPTS} 개여야 함)")
    ids = [p for v in sets.values() for p, _ in v]
    if len(set(ids)) != len(ids):
        raise SystemExit("[b19] 두 prompt 묶음의 prompt_id 가 겹침")
    for name, v in sets.items():                                       # 영상 이름 = prompt 글 hash: 같은 글이 둘이면 한 파일을 덮어씀
        names = [VO.video_id(c, seed) for _, c in v]
        if len(set(names)) != len(names):
            raise SystemExit(f"[b19] {name}: 같은 caption 이 둘 이상 (영상 이름이 겹침)")
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "prompts.csv"), ["id", "prompt"], [x for v in sets.values() for x in v])
    for name, v in sets.items():
        write_csv(os.path.join(out_dir, f"prompts_{name}.csv"), ["id", "prompt"], v)
        write_csv(os.path.join(out_dir, f"captions_{name}.csv"), ["video", "caption"], [(f"{VO.video_id(c, seed)}.mp4", c) for p, c in v])


def read_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rate(x, what):
    """0–1 지표. 유한하지 않거나 범위 밖이면 빈 칸으로 넘기지 않고 멈춤."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1:
        raise SystemExit(f"[b19] {what} 값이 0–1 의 유한한 수가 아님: {x!r}")
    return float(x)


def read_valid(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["code"], r["bench"]) for r in csv.DictReader(f, delimiter="\t")}


def bench_dir(eval_dir, code, bench, layout=None):
    """arm 의 bench 평가 폴더. layout = {"arm_root":, "videophy2": setting, "phygenbench": setting} 이면 새 꼴 (arm 마다 method 폴더), 없으면 옛 꼴."""
    if layout:
        from utils_local.common import wd_layout as W
        return W.eval_dir(os.path.join(layout["arm_root"], check_code(code)), bench, layout[bench])
    return os.path.join(eval_dir, "physical_aware", bench, code)


def arm_row(eval_dir, code, valid=None, layout=None):
    """arm 하나의 값 dict (없는 값은 None) 과 빠진 평가 목록. valid 가 있으면 거기 적힌 (arm, bench) 만 읽음."""
    r, miss = dict.fromkeys(KEYS), []
    ok = lambda b: valid is None or (code, b) in valid
    d2 = bench_dir(eval_dir, code, "videophy2", layout)
    v, t = (read_json(os.path.join(d2, "videophy2.json")), read_json(os.path.join(d2, "videophy2_tracks.json"))) if ok("videophy2") else (None, None)
    if v is None or t is None:
        miss.append("videophy2")
    else:
        if v["n"] != N_PROMPTS:
            raise SystemExit(f"[b19] {code}: VideoPhy-2 n = {v['n']} ({N_PROMPTS} 이어야 함)")
        if not math.isclose(v["SA_PC_both_ge4"], t["Overall"]["score"], abs_tol=1e-9):
            raise SystemExit(f"[b19] {code}: both≥4 ({v['SA_PC_both_ge4']}) 와 tracks Overall ({t['Overall']['score']}) 이 다름")
        r.update(sa=rate(v["SA"]["ge4"], f"{code} SA"), pc=rate(v["PC"]["ge4"], f"{code} PC"), both=rate(v["SA_PC_both_ge4"], f"{code} both≥4"))
    g = read_json(os.path.join(bench_dir(eval_dir, code, "phygenbench", layout), "phygenbench.json")) if ok("phygenbench") else None
    if g is None:
        miss.append("phygenbench")
    else:
        if g["n"] != N_PROMPTS:
            raise SystemExit(f"[b19] {code}: PhyGenBench n = {g['n']} ({N_PROMPTS} 이어야 함)")
        r.update({d.lower(): rate(g[d]["score"], f"{code} {d}") for d in DOMAINS}, avg=rate(g["Avg"], f"{code} Avg"))
    return r, miss


def group_best(rows, group):
    """묶음 하나의 (최고 행 code 집합, 보류 여부). 묶음 안에 both≥4 가 빠진 행이 하나라도 있으면 묶음 전체의 최고를 알 수 없어 보류.
    both≥4 동률 후보 중 Avg 가 빠진 행이 있어도 승자를 알 수 없어 보류."""
    g = [x for x in rows if x["group"] == group]
    if not g:
        return set(), False
    if any(x["both"] is None for x in g):
        return set(), True
    c = g
    top = max(round(x["both"], 9) for x in c)
    tied = [x for x in c if round(x["both"], 9) == top]
    if len(tied) == 1:
        return {tied[0]["code"]}, False
    if any(x["avg"] is None for x in tied):
        return set(), True
    best = max(round(x["avg"], 9) for x in tied)
    return {x["code"] for x in tied if round(x["avg"], 9) == best}, False


def best_codes(rows):
    return set().union(*(group_best(rows, g)[0] for g in ("baseline", "ours")))


def pending_groups(rows):
    return [g for g in ("baseline", "ours") if group_best(rows, g)[1]]


def fmt(x):
    return "—" if x is None else f"{x:.2f}"


def copy_summaries(eval_dir, code, valid=None, layout=None):
    """arm 의 bench 평가 폴더 (bench_dir) 의 집계를 eval/<arm>/ 로 (사람이 arm 단위로 보는 자리). 확인되지 않은 bench 는 복사하지 않음."""
    dst = os.path.join(eval_dir, code)
    if os.path.realpath(dst) != os.path.join(os.path.realpath(eval_dir), code):
        raise SystemExit(f"[b19] {dst} 가 eval 폴더 밖을 가리킴 (symlink)")
    for bench, names in (("videophy2", ("videophy2.json", "videophy2_tracks.json", "videophy2_per_video.csv")), ("phygenbench", ("phygenbench.json", "phygenbench_per_video.csv"))):
        if valid is not None and (code, bench) not in valid:         # 이번 실행에서 확인되지 않은 옛 복사본은 표와 어긋나지 않게 .stale 로 치움 (지우지 않음)
            for n in names:
                if os.path.isfile(os.path.join(dst, n)):
                    os.replace(os.path.join(dst, n), os.path.join(dst, n + ".stale"))
            continue
        for n in names:
            src = os.path.join(bench_dir(eval_dir, code, bench, layout), n)
            if os.path.isfile(src):
                os.makedirs(dst, exist_ok=True)
                tmp = safe_tmp(os.path.join(dst, n)); shutil.copyfile(src, tmp); os.replace(tmp, os.path.join(dst, n))


def make_table(arms, eval_dir, out_name="B19_table", setting="", valid=None, layout=None):
    rows, missing = [], {}
    for a in arms:
        check_code(a["code"])
        r, miss = arm_row(eval_dir, a["code"], valid, layout)
        copy_summaries(eval_dir, a["code"], valid, layout)
        rows.append({"code": a["code"], "display": a["display"], "group": a["group"], **r})
        if miss:
            missing[a["code"]] = miss
    best, pending = best_codes(rows), pending_groups(rows)
    name = lambda x: x["display"] + ("<sup>*</sup>" if x["code"] in best else "")
    md = ["| arm | " + " | ".join(COLS) + " |", "|---|" + "---:|" * len(COLS)]
    md += ["| " + name(x) + " | " + " | ".join(fmt(x[k]) for k in KEYS) + " |" for x in rows]
    md += ["", f"값은 0–1. prompt 는 VideoPhy-2 {N_PROMPTS} 개 · PhyGenBench {N_PROMPTS} 개 (prompt 당 영상 1 개) 라 차이는 참고용." + (f" 생성 설정: {setting}." if setting else ""),
           "VideoPhy-2 SA·PC = 점수 ≥ 4 비율, both≥4 = 둘 다 ≥ 4 인 비율 (Overall). PhyGenBench = 오픈 경로 (GPT-4o 없음) 라 공식 leaderboard 값과 직접 비교할 수 없음.",
           "<sup>*</sup> = baseline 묶음과 ours 묶음 각각의 최고 행 (VideoPhy-2 both≥4, 동률은 PhyGenBench Avg). — = 평가 없음."]
    if pending:
        md.append(f"최고 행 표시 보류: {', '.join(pending)} 묶음 (both≥4 동률 후보의 PhyGenBench Avg 가 빠짐).")
    tmp = safe_tmp(os.path.join(eval_dir, out_name + ".md"))
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    os.replace(tmp, tmp[:-4])
    write_csv(os.path.join(eval_dir, out_name + ".csv"), ["code", "display", "group", "best"] + KEYS, [[x["code"], x["display"], x["group"], int(x["code"] in best)] + [x[k] for k in KEYS] for x in rows])
    tmp = safe_tmp(os.path.join(eval_dir, out_name + ".json"))
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"setting": setting, "rows": rows, "best": sorted(best), "best_pending": pending, "missing": missing}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, tmp[:-4])
    return rows, missing


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("arms"); p.add_argument("--lora_root", required=True); p.add_argument("--only", default="", help="쉼표로 고른 arm (빈 값 = 전부)")
    p = sub.add_parser("prompts"); p.add_argument("--vp2", required=True); p.add_argument("--pgb", required=True); p.add_argument("--seed", type=int, required=True); p.add_argument("--out_dir", required=True)
    p = sub.add_parser("table"); p.add_argument("--arms", required=True); p.add_argument("--valid", required=True); p.add_argument("--eval_dir", required=True); p.add_argument("--setting", default="")
    p.add_argument("--arm_root", default=""); p.add_argument("--vp2_setting", default=""); p.add_argument("--pgb_setting", default="")
    a = ap.parse_args(argv)
    if a.cmd == "arms":
        w = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n"); w.writerow(["code", "display", "group", "lora"]); w.writerows(build_arms(a.lora_root, tuple(x for x in a.only.split(",") if x)))
    elif a.cmd == "prompts":
        make_prompts(a.vp2, a.pgb, a.seed, inside_workdir(a.out_dir))
    else:
        lay = None
        if a.arm_root or a.vp2_setting or a.pgb_setting:
            if not (a.arm_root and a.vp2_setting and a.pgb_setting):
                raise SystemExit("[b19] --arm_root·--vp2_setting·--pgb_setting 은 셋 다 같이")
            lay = {"arm_root": inside_workdir(a.arm_root), "videophy2": a.vp2_setting, "phygenbench": a.pgb_setting}
        rows, missing = make_table(read_arms(a.arms), inside_workdir(a.eval_dir), setting=a.setting, valid=read_valid(a.valid), layout=lay)
        print(f"[b19] 표 {len(rows)} 행 → {a.eval_dir}/B19_table.md" + (f" · 평가 빠짐: {missing}" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
