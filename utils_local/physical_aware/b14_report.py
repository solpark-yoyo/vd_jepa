"""B14 보고 (CPU): 학습 loss 가 줄었는지 (loss).

  python -m utils_local.physical_aware.b14_report loss --log <LoRA 폴더>/train_log.csv --out <eval/<arm>/loss_check.json> [--frac 0.1]
    앞 frac·뒤 frac step 의 평균: total, base (= L_FM), aux (= L_motion), d (= L_motion − 같은 batch 바탕 모델 L_motion, aux_extra 의 d), σ.
    decreased_raw = aux 뒤 < 앞, decreased_d = d 뒤 평균 < 0 (학습한 LoRA 의 x̂0 가 같은 clip·ε·σ 의 바탕 모델보다 motion loss 가 작음).
    σ·clip 순서는 (seed, step) 으로 정해져 arm 끼리 같지만 step 끼리는 다름 → raw 앞·뒤 비교는 σ 차이가 섞임 (그래서 d 도 같이).
  python -m utils_local.physical_aware.b14_report same [--setting <평가 설정>] <arm 폴더 …>   표에 묶을 arm 이 같은 평가 조건인지
  python -m utils_local.physical_aware.b14_report table --setting <평가 설정> --arm "<표시 이름>=<arm 폴더>" … --out <확장자 없는 경로>
    arm 폴더 (2026-11-19 workdir 규칙, utils_local/common/wd_layout): method 설정 폴더 (workdir/<mode>/<exp>/<ckpt>/<method>/<k=v>/…) + --setting →
    eval/physical_aware/{videophy,videophy2}/<N>/, record/<prompt_name>/<N>/. 옛 eval/<arm> 폴더도 받음 (videophy_per_video.csv 가 바로 있으면).
    폴더 이름에 없는 seed·해상도·step 은 record/<prompt_name>/generation.txt 로 확인 (--setting 과 다르면 그 결과를 쓰지 않음).
    표 = VideoREPA 논문 표 4 열 (physbench/vrepa_table 의 read·pct 를 그대로 씀; 사용자 지시 2026-11-17 다른 metric 금지). 표시 이름에는 '=' 를 쓰지 않음.
  python -m utils_local.physical_aware.b14_report main_table --root <ROOT> --ckpt <ckpt 이름> --setting <평가 설정> --reference <reference.csv> --out <확장자 없는 경로>
      [--rows <method 또는 method/<k=v>/… 상대 경로, 쉼표>] [--dry_run 1]
    본 비교 표 (main_results make_table_<model>.sh, 2026-11-18): workdir/<mode>/<exp>/<ckpt>/<method>/…/ 아래에서 eval/physical_aware/videophy/<N>/videophy_per_video.csv
    가 있고 generation.txt 가 --setting 과 어긋나지 않는 method 폴더를 모두 찾아 한 행씩 (… _authors_videos·'_' 로 시작하는 폴더는 뺌). 표시 이름 = DISPLAY (ours (…) 등); 같은 method 의 설정 폴더가
    여럿이면 서로 다른 key 만 뒤에 붙임 (예 "ours (vjs_infonce) neg=0.25"). 열 = VideoREPA 4 열 (VideoPhy SA·PC ≥0.5 비율, VideoPhy-2 SA·PC ≥4 비율,
    0–1 소수 둘째 자리; VideoPhy-2 가 없으면 n/a) + 범주별 (Solid-Solid · Solid-Fluid · Fluid-Fluid) VideoPhy SA·PC (reference.csv states_of_matter;
    caption 은 앞뒤 공백·끝 마침표를 빼고 맞춤). 모든 행이 같은 평가 조건이어야 함 (main_same: 생성 설정 = record/<prompt_name>/<N>/gen/gen_conf.json (Wan, GEN_KEYS)
    또는 record/<prompt_name>/<N>/gen_conf.json (CogVideoX, LoRA 항목 뺀 전부), (video, caption) 집합, 평가기 ckpt 지문) — 다르면 멈춤.
    출력 <out>.{csv,md,json} + <out>_rows.tsv (표시 이름 → method 폴더). --dry_run 1 = 찾은 행만 출력하고 아무것도 쓰지 않음.
"""
import argparse
import csv
import io
import json
import math
import os
import sys


def _w(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def _mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else None


def loss_check(log, frac=0.1, steps=0):
    """앞·뒤 frac 의 평균. log 는 step 1..N 이 빠짐·겹침 없이 이어져야 하고 (steps 를 주면 N = steps), 값은 모두 유한해야 함 (아니면 멈춤)."""
    rows = list(csv.DictReader(open(log)))
    if not rows:
        raise SystemExit(f"{log}: 빈 log")
    st = [int(r["step"]) for r in rows]
    if st != list(range(1, len(rows) + 1)) or (steps and len(rows) != steps):
        raise SystemExit(f"{log}: step 이 1..{steps or len(rows)} 로 이어지지 않음 (처음 {st[:3]}…끝 {st[-3:]}, {len(rows)} 줄)")
    n = len(rows); k = max(1, int(round(n * frac)))

    def num(x, what):
        v = float(x)
        if not math.isfinite(v):
            raise SystemExit(f"{log}: {what} 가 유한하지 않음 ({x})")
        return v

    def d_of(r):
        ex = dict(kv.split("=", 1) for kv in (r.get("aux_extra") or "").split(";") if "=" in kv)
        return num(ex["d"], f"step {r['step']} d") if "d" in ex else None

    def sig(r):                                                    # batch 면 공백으로 나뉜 σ 들의 평균
        xs = [num(x, f"step {r['step']} sigma") for x in r["sigma"].split()]
        return sum(xs) / len(xs)
    for r in rows:                                                 # 전체 행의 수치 (Codex r2: 앞·뒤 구간만 보면 중간 NaN 을 놓침)
        for c in ("total", "base", "aux", "lambda"):
            num(r[c], f"step {r['step']} {c}")
        sig(r)
    ds = [d_of(r) for r in rows]
    if any(x is None for x in ds) and not all(x is None for x in ds):
        raise SystemExit(f"{log}: 일부 step 에만 d 가 있음 (d 판정은 모든 step 에 d 가 있어야 함)")
    out = {"log": os.path.abspath(log), "steps": n, "k": k}
    for name, part in (("first", rows[:k]), ("last", rows[-k:])):
        out[name] = {c: _mean([num(r[c], f"step {r['step']} {c}") for r in part]) for c in ("total", "base", "aux", "lambda")}
        out[name]["sigma"] = _mean([sig(r) for r in part])
        out[name]["d"] = _mean([d_of(r) for r in part])
    fa, la = out["first"]["aux"], out["last"]["aux"]
    out["decreased_raw"] = la < fa
    out["decreased_d"] = None if out["last"]["d"] is None else out["last"]["d"] < 0
    out["decreased_total"] = out["last"]["total"] < out["first"]["total"]
    out["decreased_base"] = out["last"]["base"] < out["first"]["base"]
    out["all_d"] = [d_of(r) for r in rows]
    out["all_aux"] = [float(r["aux"]) for r in rows]
    out["all_sigma"] = [sig(r) for r in rows]
    return out


GEN_KEYS = ("ckpt_fp", "H", "W", "T", "nfe", "guidance", "fps", "negative_sha", "max_sequence_length")
COG_GEN_KEYS = ("model_fp", "height", "width", "num_frames", "steps", "guidance", "seed", "fps", "scheduler")   # CogVideoX vrepa_gen 의 gen_conf.json


def need_gen_keys(g, keys, where):
    """생성 설정에 필수 key 가 모두 값이 있어야 함 (없음·None·빈 값끼리 '같다' 고 보지 않음; Codex layout r1)."""
    miss = list(keys) if not isinstance(g, dict) else [k for k in keys if g.get(k) is None or g.get(k) == "" or g.get(k) == [] or g.get(k) == {}]
    if miss:
        raise SystemExit(f"{where}: 생성 설정의 필수 key 가 없거나 비어 있음 {miss} → 같은 평가 조건인지 모름")


def check_scores(name, bench, scores):
    """per_video 점수 (video → (sa, pc)) 가 유한하고 평가기 범위 안인지 (NaN 을 실패로, +inf 를 성공으로 세지 않음; Codex layout r1)."""
    from utils_local.physbench.videophy_eval import RANGE
    lo, hi = RANGE[bench]
    bad = [v for v, xs in scores.items() if not all(math.isfinite(x) and lo <= x <= hi for x in xs)]
    if bad:
        raise SystemExit(f"[b14 table] {name}: {bench} 점수가 유한하지 않거나 [{lo}, {hi}] 밖 ({len(bad)} 개, 예 {bad[:3]})")


def gen_list(rec):
    """record 의 생성 목록 → {(video 파일 이름, caption)}: gen/list.csv (Wan), 없으면 captions.csv (CogVideoX), 둘 다 없으면 None."""
    for f, cap in ((os.path.join(rec, "captions.csv"), "caption"), (os.path.join(rec, "gen", "list.csv"), "prompt")):   # 평가 caption 이 있으면 그것과 대조 (긴 prompt 로 생성한 경우)
        if os.path.isfile(f):
            return {(os.path.basename(r["video"]), r[cap]) for r in csv.DictReader(open(f))}
    return None


def check_eval_list(name, bench, vc, rec):
    """평가 csv 의 (video, caption) 이 비어 있지 않고 생성 목록과 정확히 같아야 함 (부분 평가를 표에 넣지 않음; Codex layout r2)."""
    if not vc:
        raise SystemExit(f"{name}: {bench} 평가 csv 가 비어 있음")
    want = gen_list(rec)
    if want is not None and set(vc) != want:
        got = set(vc)
        raise SystemExit(f"{name}: {bench} 평가 목록이 생성 목록과 다름 (평가 {len(got)}, 생성 {len(want)}; 평가 안 된 것 {sorted(want - got)[:3]}, 생성 목록에 없는 것 {sorted(got - want)[:3]})")


def gen_mismatch(mdir, setting):
    """record/<prompt_name>/generation.txt (seed·해상도·step, shells/_paths.sh wd_guard_generation) 가 setting 과 다르면 그 값, 같거나 파일이 없으면 None.
    eval·record 폴더 이름에는 prompt 수 N 만 있어서, 다른 해상도·seed 로 만든 결과를 이 값으로 가려냄."""
    from utils_local.common import wd_layout as W
    p = os.path.join(mdir, "record", W.prompt_name(setting), "generation.txt")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        got = f.read().strip()
    return None if got == setting.split("_seed", 1)[-1] else got


def need_same_gen(mdir, setting, who="b14"):
    """generation.txt 가 setting 과 다르면 멈춤 (다른 생성 조건의 결과를 이 setting 의 결과로 읽지 않음)."""
    got = gen_mismatch(mdir, setting)
    if got is not None:
        raise SystemExit(f"[{who}] {mdir}: generation.txt = {got} 인데 지금 setting 은 {setting} (섞지 않고 멈춤)")


def resolve(d, setting=None):
    """표의 arm 폴더 → {bench: eval 폴더}, record 폴더.
    새 workdir 꼴 (2026-11-19, utils_local/common/wd_layout): d = method 설정 폴더 (…/seed=S 또는 학습 없는 method 폴더) + setting →
      eval/physical_aware/{videophy,videophy2}/<N>/, record/<prompt_name>/<N>/.
    옛 꼴: d = <D>/eval/<arm> (videophy_per_video.csv 가 바로 있음) → 같은 폴더, record = <D>/record/<arm>."""
    d = os.path.abspath(d)
    if os.path.isfile(os.path.join(d, "videophy_per_video.csv")) or not setting:
        rec = os.path.join(os.path.dirname(os.path.dirname(d)), "record", os.path.basename(d))
        return {"videophy": d, "videophy2": d}, rec
    from utils_local.common import wd_layout as W
    need_same_gen(d, setting)
    return {b: W.eval_dir(d, b, setting) for b in ("videophy", "videophy2")}, W.record_dir(d, setting)


def same_cond(dirs, vp2=True, setting=None):
    """표에 묶을 arm 폴더 (resolve: 새 = method 설정 폴더 + setting, 옛 = <D>/eval/<arm>) 들이 같은 평가 조건인지 (Codex r5):
    생성 설정 (record 의 gen/gen_conf.json 의 GEN_KEYS, prompt·seed 는 video 이름·caption 으로), (video, caption) 집합
    (videophy_per_video.csv·videophy2), 평가기 ckpt 지문. 다르면 멈춤."""
    ref = None
    for d0 in dirs:
        ev, rec = resolve(d0, setting)
        d = ev["videophy"]
        g = json.load(open(os.path.join(rec, "gen", "gen_conf.json")))
        need_gen_keys(g, GEN_KEYS, f"{rec}/gen/gen_conf.json")
        c = {"gen": {k: g[k] for k in GEN_KEYS}}
        for b in ("videophy",) + (("videophy2",) if vp2 else ()):
            c[b + "_vc"] = sorted((r["video"], r["caption"]) for r in csv.DictReader(open(os.path.join(ev[b], f"{b}_per_video.csv"))))
            check_eval_list(d0, b, c[b + "_vc"], rec)
            fp = json.load(open(os.path.join(rec, "videophy", f"{b}_fingerprint.json"))).get("ckpt") or {}
            if not (fp.get("path") and fp.get("files")):
                raise SystemExit(f"{rec}/videophy/{b}_fingerprint.json: ckpt 지문 없음")
            c[b + "_ckpt"] = fp
        if ref is None:
            ref = (d, c)
        elif c != ref[1]:
            bad = [k for k in c if c[k] != ref[1][k]]
            raise SystemExit(f"평가 조건이 다름: {d} vs {ref[0]} ({bad})")
    print(f"[b14 same] {len(dirs)} 폴더 같은 평가 조건 (생성 설정·video·caption·평가기)", flush=True)


TABLE_COLS = ["arm", "n", "VideoPhy SA ↑", "VideoPhy PC ↑", "VideoPhy-2 SA ↑", "VideoPhy-2 PC ↑"]


def table(arms, out, setting=None, vp2=True):
    """VideoREPA 논문 표 4 열 (physbench/vrepa_table 와 같은 열·같은 계산: VideoPhy SA·PC ≥0.5 %, VideoPhy-2 SA·PC ≥4 %).
    arms = [(표시 이름, arm 폴더)], arm 폴더는 resolve 로 (새 = method 설정 폴더 + setting, 옛 = eval/<arm>).
    vp2=False: same_cond 가 VideoPhy-2 조건을 검사하지 않은 실행이므로 VideoPhy-2 열을 읽지도 쓰지도 않음 (빈칸; Codex layout r2)."""
    from utils_local.physbench.vrepa_table import read, pct
    rows = []
    for name, d in arms:
        ev, _ = resolve(d, setting)
        v1 = read(os.path.join(ev["videophy"], "videophy_per_video.csv"))
        v2 = read(os.path.join(ev["videophy2"], "videophy2_per_video.csv")) if vp2 else None
        if v1 is None:
            raise SystemExit(f"[b14 table] {name}: {ev['videophy']}/videophy_per_video.csv 없음")
        check_scores(name, "videophy", v1)
        if v2:
            check_scores(name, "videophy2", v2)
        r = {"arm": name, "n": len(v1), "VideoPhy SA ↑": pct([s >= 0.5 for s, _ in v1.values()]),
             "VideoPhy PC ↑": pct([p >= 0.5 for _, p in v1.values()])}
        if v2:
            r["VideoPhy-2 SA ↑"] = pct([s >= 4 for s, _ in v2.values()])
            r["VideoPhy-2 PC ↑"] = pct([p >= 4 for _, p in v2.values()])
        rows.append(r)

    def fmt(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ""
        return f"{v:.1f}" if isinstance(v, float) else str(v)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=TABLE_COLS, lineterminator="\r\n"); w.writeheader()
    for r in rows:
        w.writerow({c: fmt(r.get(c)) for c in TABLE_COLS})
    _w(out + ".csv", buf.getvalue())
    md = "| " + " | ".join(TABLE_COLS) + " |\n|" + "---|" * len(TABLE_COLS) + "\n" + \
         "".join("| " + " | ".join(fmt(r.get(c)) for c in TABLE_COLS) + " |\n" for r in rows)
    _w(out + ".md", md)
    print(md, flush=True)
    return rows


# ------------------------------------------------------------------ main_table (본 비교 표, make_table_<model>.sh)
DISPLAY = {"baseline": "baseline", "base": "base", "videorepa": "VideoREPA", "videorepa_released": "VideoREPA (released)",
           "pgml": "PGML", "pgml_trans": "PGML-trans", "wmreward": "WMReward", "physvid": "PhysVid",
           "baseline_authors_videos": "baseline (authors' videos)", "videorepa_released_authors_videos": "VideoREPA (released, authors' videos)"}
ORDER = ["baseline", "physvid", "base", "videorepa", "videorepa_released", "pgml", "pgml_trans", "wmreward", "aprx_vjs", "vjs_rw", "vjs_rw_temporal",
         "lpmc_trans", "vjs_infonce", "vjs_infonce_temporal", "vjs_guidance", "vjs_draft"]


def display(method):
    return DISPLAY.get(method, f"ours ({method})")


def discover(root, ckpt, setting, mismatched=None):
    """workdir/<mode>/<exp>/<ckpt>/<method>/… 에서 eval/physical_aware/videophy/<N>/videophy_per_video.csv 가 있는 method 폴더 → [(method, 설정 levels, 폴더)].
    '_' 로 시작하는 폴더 (_tables·_runs·_data) 는 method 가 아님. generation.txt 가 setting 과 다른 폴더 (같은 N, 다른 해상도·seed) 는 행에서 뺌
    (mismatched 리스트를 주면 거기에 (method, levels, 폴더, generation.txt 값) 을 모음)."""
    from utils_local.common import wd_layout as W
    base = os.path.join(W.wd(root), ckpt)
    out = []
    if not os.path.isdir(base):
        return out
    for m in sorted(os.listdir(base)):
        md = os.path.join(base, m)
        if m.startswith("_") or m.endswith("_authors_videos") or not os.path.isdir(md):
            continue
        for dp, dn, fn in os.walk(md):
            dn[:] = sorted(x for x in dn if x not in ("results", "record"))          # 결과·기록 폴더 안은 볼 필요 없음
            if os.path.basename(dp) == "eval":
                dn[:] = []
                mdir = os.path.dirname(dp)
                if os.path.isfile(os.path.join(W.eval_dir(mdir, "videophy", setting), "videophy_per_video.csv")):
                    got = gen_mismatch(mdir, setting)
                    if got is not None:
                        print(f"[b14 discover] 뺌: {os.path.relpath(mdir, base)} (generation.txt = {got}, 지금 setting = {setting})", file=sys.stderr, flush=True)   # stdout 은 bench_plan rows 의 TSV
                        if mismatched is not None:
                            lv = os.path.relpath(mdir, md)
                            mismatched.append((m, [] if lv == "." else lv.split(os.sep), mdir, got))
                        continue
                    lv = os.path.relpath(mdir, md)
                    out.append((m, [] if lv == "." else lv.split(os.sep), mdir))
    rank = {m: i for i, m in enumerate(ORDER)}
    return sorted(out, key=lambda x: (rank.get(x[0], len(ORDER)), x[1]))


def labels(rows):
    """같은 method 의 설정 폴더가 여럿이면 서로 다른 k=v 만 붙임."""
    by = {}
    for m, lv, _ in rows:
        by.setdefault(m, []).append(lv)
    res = []
    for m, lv, _ in rows:
        name = display(m)
        if len(by[m]) > 1:
            diff = [x for x in lv if not all(x in o for o in by[m])]
            name += " " + " ".join(diff) if diff else ""
        res.append(name)
    return res


def _cap_key(c):
    return c.strip().rstrip(".").strip()


def gen_common(rec):
    """벤치마크별 생성 조건 (해상도·frame·step·CFG·fps). gen/gen_conf.json 이 없으면 None."""
    p = os.path.join(rec, "gen", "gen_conf.json")
    if not os.path.isfile(p):
        return None
    g = json.load(open(p))
    return {k: g.get(k) for k in ("H", "W", "T", "nfe", "guidance", "fps")}          # 모든 행이 같아야 하는 값 (PhysVid 포함)


def gen_model(rec):
    """같은 바탕 모델로 만든 행끼리만 같아야 하는 값. PhysVid 는 공식 가중치·negative 가 따로라 빈 dict."""
    p = os.path.join(rec, "gen", "gen_conf.json")
    if not os.path.isfile(p):
        return {}
    g = json.load(open(p))
    return {} if g.get("official_method") else {k: g.get(k) for k in ("ckpt_fp", "negative_sha", "max_sequence_length")}


def pgb_eval_cond(rec, ev):
    """PhyGenBench 평가 경로 조건 (phygenbench_fingerprint.json 의 eval). 파일이 없으면 빈 dict."""
    for d in (os.path.join(rec, "phygenbench"), rec, ev):
        p = os.path.join(d, "phygenbench_fingerprint.json")
        if os.path.isfile(p):
            return {"pgb_eval": json.load(open(p)).get("eval")}
    return {}


def has_eval(mdir, bench, s, name):
    """그 setting 의 평가 파일이 있는지 (같은 <N> 폴더라도 generation.txt 가 다르면 없는 것으로 봄)."""
    from utils_local.common import wd_layout as W
    return os.path.isfile(os.path.join(W.eval_dir(mdir, bench, s), name)) and gen_mismatch(mdir, s) is None


def main_same(rows, setting, vp2_setting=None, pgb_setting=None):
    """행들이 같은 평가 조건인지 (생성 설정, (video, caption), 평가기 ckpt 지문). 다르면 멈춤.
    VideoPhy-2 는 per_video csv 가 있는 행끼리 따로 비교 (없는 행은 표에 n/a; 한 행이 없다고 나머지 행의 검사를 건너뛰지 않음)."""
    from utils_local.common import wd_layout as W
    from utils_local.physbench.b16_online import LORA_KEYS

    def bench_cond(name, mdir, rec, b, s=setting):
        fpp = os.path.join(rec, "videophy", f"{b}_fingerprint.json")
        if not os.path.isfile(fpp):                                        # 벤치마크별 평가 (physical_aware_eval) 는 record/<prompt_name>/<N>/<bench>/
            fpp = os.path.join(rec, b, f"{b}_fingerprint.json")
        fp = (json.load(open(fpp)).get("ckpt") or {}) if os.path.isfile(fpp) else {}
        if not (fp.get("path") and fp.get("files")):
            raise SystemExit(f"[b14 main_table] {name}: {fpp} 에 평가기 ckpt 지문 없음")
        vc = sorted((r["video"], r["caption"]) for r in csv.DictReader(open(os.path.join(W.eval_dir(mdir, b, s), f"{b}_per_video.csv"))))
        check_eval_list(f"[b14 main_table] {name}", b, vc, rec)
        return {b + "_vc": vc, b + "_ckpt": fp}

    def same(name, c, ref):
        if ref is None:
            return (name, dict(c))
        bad = [k for k in c if k in ref[1] and c[k] != ref[1][k]]         # 공식 추론이 따로인 행 (PhysVid) 은 "gen" 없이 공통 생성 설정만 비교
        if bad:
            raise SystemExit(f"[b14 main_table] 평가 조건이 다름: {name} vs {ref[0]} ({bad}) → 한 표에 섞지 않음 (ROWS 로 고르기)")
        ref[1].update({k: v for k, v in c.items() if k not in ref[1]})
        return ref

    ref, ref2, ref3 = None, None, None
    for name, mdir in rows:
        rec = W.record_dir(mdir, setting)
        gw, gc = os.path.join(rec, "gen", "gen_conf.json"), os.path.join(rec, "gen_conf.json")
        if os.path.isfile(gw):
            g = json.load(open(gw)); need_gen_keys(g, GEN_KEYS, f"[b14 main_table] {name}: {gw}")
            c = {"gen_common": {k: g[k] for k in ("H", "W", "T", "nfe", "guidance", "fps")}}
            if not g.get("official_method"):                               # PhysVid: 바탕 가중치·negative prompt 가 공식 그대로라 다름 (해상도·step·CFG·fps 만 같아야 함)
                c["gen"] = {k: g[k] for k in GEN_KEYS}
        elif os.path.isfile(gc):
            g = json.load(open(gc)); need_gen_keys(g, COG_GEN_KEYS, f"[b14 main_table] {name}: {gc}"); c = {"gen": {k: v for k, v in g.items() if k not in LORA_KEYS}}
        else:
            raise SystemExit(f"[b14 main_table] {name}: 생성 설정 파일 없음 ({gw} 또는 {gc}) → 같은 평가 조건인지 모름")
        c.update(bench_cond(name, mdir, rec, "videophy"))
        ref = same(name, c, ref)
        s2 = vp2_setting or setting
        if has_eval(mdir, "videophy2", s2, "videophy2_per_video.csv"):
            ref2 = same(name, dict(bench_cond(name, mdir, W.record_dir(mdir, s2), "videophy2", s2), vp2_gen=gen_common(W.record_dir(mdir, s2)),
                                   **{"vp2_" + k: v for k, v in gen_model(W.record_dir(mdir, s2)).items()}), ref2)
        if pgb_setting and has_eval(mdir, "phygenbench", pgb_setting, "phygenbench.json"):
            rec3 = W.record_dir(mdir, pgb_setting); pc = os.path.join(W.eval_dir(mdir, "phygenbench", pgb_setting), "phygenbench_per_video.csv")
            vids = sorted(r["video"] for r in csv.DictReader(open(pc))) if os.path.isfile(pc) else []
            want = sorted(os.path.basename(r["video"]) for r in csv.DictReader(open(os.path.join(rec3, "gen", "list.csv"))))
            if vids != want:
                raise SystemExit(f"[b14 main_table] {name}: PhyGenBench 평가 목록이 생성 목록과 다름 (평가 {len(vids)}, 생성 {len(want)})")
            ref3 = same(name, {"pgb_gen": gen_common(rec3), "pgb_videos": vids, **{"pgb_" + k: v for k, v in gen_model(rec3).items()},
                               **pgb_eval_cond(rec3, W.eval_dir(mdir, "phygenbench", pgb_setting))}, ref3)


def main_table(root, ckpt, setting, reference, out, rows_sel="", dry_run=False, vp2_setting="", pgb_setting=""):
    from utils_local.common import wd_layout as W
    from utils_local.physical_aware.b18_report import CATS, read_pv
    vp2_setting = vp2_setting or setting                                   # 벤치마크마다 자기 prompt 로 만든 영상의 setting
    bad = []
    found = discover(root, ckpt, setting, bad)
    if rows_sel:
        sel = [x.strip().strip("/") for x in rows_sel.split(",") if x.strip()]
        found = [r for r in found if r[0] in sel or "/".join([r[0]] + r[1]) in sel]
        bad = [r for r in bad if r[0] in sel or "/".join([r[0]] + r[1]) in sel]
    if bad:                                                                # 다른 생성 조건의 점수를 이 setting 의 결과로 표에 넣지 않음
        raise SystemExit(f"[b14 main_table] 생성 조건이 setting {setting} 과 다른 method: "
                         + "; ".join(f"{'/'.join([m] + lv)} (generation.txt = {got})" for m, lv, _, got in bad) + " → ROWS 로 빼거나 그 조건으로 다시 생성")
    for m, lv, d in found:                                                 # 벤치마크마다 자기 prompt 로 만든 영상도 요청한 생성 조건이어야 함
        for s_ in (vp2_setting, pgb_setting):
            got = gen_mismatch(d, s_) if s_ else None
            if got is not None:
                raise SystemExit(f"[b14 main_table] {'/'.join([m] + lv)}: {W.prompt_name(s_)} 의 generation.txt = {got} 인데 지금 setting 은 {s_}")
    if not found and dry_run:
        print(f"[b14 main_table] (dry run) {os.path.relpath(os.path.join(W.wd(root), ckpt), root)} 에 setting {setting} 의 행이 아직 없음" + (f" (ROWS {rows_sel})" if rows_sel else ""), flush=True)
        return None
    if not found:
        raise SystemExit(f"[b14 main_table] {os.path.relpath(os.path.join(W.wd(root), ckpt), root)} 에 setting {setting} 의 videophy 평가가 있는 method 폴더가 없음" + (f" (ROWS {rows_sel})" if rows_sel else ""))
    names = labels(found)
    for n, (m, lv, d) in zip(names, found):
        print(f"[b14 main_table] {n}\t{os.path.relpath(d, root)}", flush=True)
    if dry_run:
        return None
    rows = list(zip(names, [d for _, _, d in found]))
    vp2 = all(has_eval(d, "videophy2", vp2_setting, "videophy2_per_video.csv") for _, d in rows)
    main_same(rows, setting, vp2_setting, pgb_setting)
    ref = {}
    for r in csv.DictReader(open(reference, encoding="utf-8")):
        ref.setdefault(_cap_key(r["caption"]), r["states_of_matter"])
    res = []
    for name, d in rows:
        v1 = read_pv(os.path.join(W.eval_dir(d, "videophy", setting), "videophy_per_video.csv"), "videophy")
        v2_csv = os.path.join(W.eval_dir(d, "videophy2", vp2_setting), "videophy2_per_video.csv")
        v2 = read_pv(v2_csv, "videophy2") if has_eval(d, "videophy2", vp2_setting, "videophy2_per_video.csv") else {}
        pg_json = os.path.join(W.eval_dir(d, "phygenbench", pgb_setting), "phygenbench.json") if pgb_setting else ""
        pg = json.load(open(pg_json)) if pgb_setting and has_eval(d, "phygenbench", pgb_setting, "phygenbench.json") else {}
        if pg.get("Avg") is not None and not (isinstance(pg["Avg"], (int, float)) and 0 <= pg["Avg"] <= 1):
            raise SystemExit(f"[b14 main_table] {name}: PhyGenBench Avg 값이 0–1 이 아님: {pg['Avg']!r}")
        fr = lambda xs: sum(xs) / len(xs) if xs else None
        r = {"arm": name, "n": len(v1), "method_dir": os.path.relpath(d, root),
             "VideoPhy SA": fr([s >= 0.5 for _, s, _ in v1.values()]), "VideoPhy PC": fr([p >= 0.5 for _, _, p in v1.values()]),
             "VideoPhy-2 SA": fr([s >= 4 for _, s, _ in v2.values()]) if v2 else None, "VideoPhy-2 PC": fr([p >= 4 for _, _, p in v2.values()]) if v2 else None, "PhyGenBench Avg": pg.get("Avg")}
        nocat = sorted({c for c, _, _ in v1.values() if ref.get(_cap_key(c)) not in dict(CATS)})
        r["no_category"] = len(nocat)
        for ck, cn in CATS:
            xs = [(s, p) for c, s, p in v1.values() if ref.get(_cap_key(c)) == ck]
            r[f"{cn} n"] = len(xs); r[f"{cn} SA"] = fr([s >= 0.5 for s, _ in xs]); r[f"{cn} PC"] = fr([p >= 0.5 for _, p in xs])
        res.append(r)
    f2 = lambda v: "n/a" if v is None else f"{v:.2f}"
    main_cols = ["VideoPhy SA", "VideoPhy PC", "VideoPhy-2 SA", "VideoPhy-2 PC"] + (["PhyGenBench Avg"] if pgb_setting else [])
    cat_cols = [f"{cn} {m}" for _, cn in CATS for m in ("SA", "PC")]
    cols = ["arm", "n"] + main_cols + cat_cols
    hdr = {c: (c if c in ("arm", "n") else c + " ↑") for c in cols}
    buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow([hdr[c] for c in cols])
    for r in res:
        w.writerow([r[c] if c in ("arm", "n") else f2(r[c]) for c in cols])
    _w(out + ".csv", buf.getvalue())
    ncat = {cn: res[0][f"{cn} n"] for _, cn in CATS}
    md = [f"# {ckpt} · {setting}", "", "| arm | n | " + " | ".join(hdr[c] for c in main_cols) + " |", "|---|---|" + "---|" * len(main_cols)]
    md += [f"| {r['arm']} | {r['n']} | " + " | ".join(f2(r[c]) for c in main_cols) + " |" for r in res]
    md += ["", "범주별 (VideoPhy, VideoREPA Table 1 꼴; video 수 " + ", ".join(f"{k} {v}" for k, v in ncat.items())
           + (f"; 범주 없는 caption {res[0]['no_category']}" if res[0]["no_category"] else "") + ")", "",
           "| arm | " + " | ".join(hdr[c] for c in cat_cols) + " |", "|---|" + "---|" * len(cat_cols)]
    md += [f"| {r['arm']} | " + " | ".join(f2(r[c]) for c in cat_cols) + " |" for r in res]
    md += ["", "VideoPhy SA·PC = 점수 ≥ 0.5 비율, VideoPhy-2 SA·PC = 점수 ≥ 4 비율 (VideoREPA evaluation calculate_mean.py), 0–1."]
    _w(out + ".md", "\n".join(md) + "\n")
    _w(out + ".json", json.dumps({"ckpt": ckpt, "setting": setting, "arms": res, "category_n": ncat, "videophy2": vp2}, indent=1, ensure_ascii=False))
    _w(out + "_rows.tsv", "".join(f"{r['arm']}\t{r['method_dir']}\n" for r in res))
    print("\n".join(md), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("loss"); a1.add_argument("--log", required=True); a1.add_argument("--out", required=True); a1.add_argument("--frac", type=float, default=0.1)
    a1.add_argument("--steps", type=int, default=0, help="예정 step 수 (log 가 1..steps 로 다 있어야 함)")
    a3 = sp.add_parser("same"); a3.add_argument("dirs", nargs="+"); a3.add_argument("--vp2", type=int, default=1)
    a3.add_argument("--setting", default="", help="평가 설정 (새 workdir 꼴: dirs = method 설정 폴더)")
    a4 = sp.add_parser("table"); a4.add_argument("--arm", action="append", required=True, help='"표시 이름=arm 폴더"')
    a4.add_argument("--setting", default=""); a4.add_argument("--out", required=True, help="확장자 없는 출력 경로")
    a4.add_argument("--vp2", type=int, default=1, help="0 = VideoPhy-2 열을 읽지 않음 (same --vp2 0 과 짝)")
    a5 = sp.add_parser("main_table"); a5.add_argument("--root", required=True); a5.add_argument("--ckpt", required=True)
    a5.add_argument("--setting", required=True); a5.add_argument("--reference", required=True); a5.add_argument("--out", required=True)
    a5.add_argument("--rows", default=""); a5.add_argument("--dry_run", type=int, default=0)
    a5.add_argument("--vp2_setting", default="", help="VideoPhy-2 prompt 로 만든 영상의 setting (없으면 --setting)"); a5.add_argument("--pgb_setting", default="", help="PhyGenBench prompt 로 만든 영상의 setting")
    a = ap.parse_args(argv)
    if a.cmd == "main_table":
        main_table(a.root, a.ckpt, a.setting, a.reference, a.out, a.rows, bool(a.dry_run), a.vp2_setting, a.pgb_setting); return 0
    if a.cmd == "same":
        same_cond(a.dirs, bool(a.vp2), a.setting or None); return 0
    if a.cmd == "table":
        table([tuple(x.strip() for x in s.split("=", 1)) for s in a.arm], a.out, a.setting or None, bool(a.vp2)); return 0
    if a.cmd == "loss":
        r = loss_check(a.log, a.frac, a.steps)
        _w(a.out, json.dumps(r, indent=1, ensure_ascii=False))
        f = lambda x: "n/a" if x is None else f"{x:.5g}"
        print(f"[b14 loss] {a.log}: steps {r['steps']} (앞·뒤 {r['k']}) total {f(r['first']['total'])}→{f(r['last']['total'])} "
              f"L_FM {f(r['first']['base'])}→{f(r['last']['base'])} motion {f(r['first']['aux'])}→{f(r['last']['aux'])} "
              f"d(뒤) {f(r['last']['d'])} | decreased raw {r['decreased_raw']} d {r['decreased_d']}", flush=True)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
