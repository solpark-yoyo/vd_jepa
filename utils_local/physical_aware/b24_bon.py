"""B24: WMReward 재현·VJS reward 교체 (아이디어 설계). WMReward (Yuan et al., CVPR 2026, arXiv 2601.10553, github facebookresearch/WMReward) 의
Best-of-N (공식 generator_i2v_multinode.py 의 sampling_method 'rejection') 을 Wan2.2-TI2V-5B 에서 재현하고, reward 만 정확 VJS 로 바꾼 arm 을 더한다.
후보 seed 표·공식 surprise scorer 는 B13 의 wmreward_bon.py (공식 code 를 그대로 부름) 를 쓴다. 이 파일은 후보 목록·선택·표만 (CPU).

  python -m utils_local.physical_aware.b24_bon cand_list --cands <pool>/candidates.csv --cand_root <pool>/cand --vjs <pool>/vjs --out <pool>/cand_list.csv
  python -m utils_local.physical_aware.b24_bon select --rule {base,wmreward,vjs} --cands <pool>/candidates.csv --cand_root <pool>/cand \
      --wm_scores <pool>/wmreward/scores.jsonl --vjs <pool>/vjs --gen_out <arm record>/gen --results <arm results> \
      --captions <arm record>/captions.csv --selection <arm record>/selection.csv [--vjs_sign 1]
  python -m utils_local.physical_aware.b24_bon table --arm base=<sel.csv>,<videophy_per_video.csv> --arm wmreward=… --arm vjs=… --out_dir <table>

arm (같은 후보 묶음에서 고름; 후보 k 의 seed = slot seed + k·stride, 후보 0 = slot seed = 바탕 모델 그대로의 noise):
  base     = 후보 0 (BoN 없음, 비교 기준)
  wmreward = 공식 규칙 np.argmin(surprise) (같은 값이면 앞 후보) = wmreward_bon.choose
  vjs      = argmax(sign·VJS) (같은 값이면 앞 후보). VJS = jepa_score/measure.py 의 정확 VJS (B20 과 같은 설정)
선택 영상 이름 = common/video_out.video_id(prompt, slot seed) (results/<prompt_name>/ 규칙), list.csv 의 video 열 = gen_out 기준 상대 경로.
이어 하기: select 는 매번 다시 계산. 이미 있는 선택 영상이 이번 선택과 내용이 다르면 멈춤 (옛 평가와 섞지 않음; wmreward_bon.copy_if_diff).
점수가 빠진 후보가 있으면 멈춤 (score·measure 를 같은 명령으로 이어서). 표의 짝 비교 = 같은 slot 의 arm − base.
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys

from utils_local.common.video_out import video_id
from utils_local.physical_aware.b11_pairs import _atomic_csv, _atomic_json, read_videophy, read_vjs, stem
from utils_local.physical_aware import wmreward_bon as W

RULES = ("base", "wmreward", "vjs")


def read_cands(path):
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise SystemExit(f"[b24] {path} 가 비었음")
    slots = {}
    for r in rows:
        slots.setdefault((r["prompt_id"], int(r["slot_seed"])), []).append(r)
    n = len({int(r["cand_k"]) for r in rows})
    for key, rs in slots.items():
        if sorted(int(r["cand_k"]) for r in rs) != list(range(n)):
            raise SystemExit(f"[b24] slot {key} 의 후보가 0..{n - 1} 이 아님")
    return slots, n


def cand_fps(rows, cand_root):
    """후보 영상 파일 전체 sha256 (없으면 None; Codex r2: 앞뒤 1 MiB 지문은 중간이 바뀐 영상을 못 가름)."""
    from utils_local.physical_aware.b20_rank import sha256_file
    out = {}
    for r in rows:
        p = os.path.join(cand_root, r["cand_video"])
        out[r["cand_video"]] = sha256_file(p) if os.path.isfile(p) else None
    return out


def cmd_cand_list(a):
    """VJS 측정 목록 + 후보 영상 지문 (<out 폴더>/cand_fp.json). 지문이 이미 있고 지금 영상과 다르면 멈춤 (exit 2):
    measure.py 는 이름으로만 이어 하므로, 후보를 다시 만든 뒤 옛 VJS 를 새 영상의 점수로 쓰지 않게 (Codex r1)."""
    rows = list(csv.DictReader(open(a.cands, newline="")))
    out = [[r["cand_video"], r["prompt_id"], r["cand_seed"], r["prompt"]] for r in rows]
    if len({stem(o[0]) for o in out}) != len(out):
        raise SystemExit("[b24] 후보 영상 이름 (stem) 이 겹침 → VJS id 가 섞임")
    fps = cand_fps(rows, a.cand_root)
    miss = [k for k, v in fps.items() if v is None]
    if miss:
        raise SystemExit(f"[b24] 후보 영상 없음 {len(miss)} 개 (예 {miss[:3]}) → gen 단계를 먼저")
    fp_path = os.path.join(os.path.dirname(os.path.abspath(a.out)), "cand_fp.json")
    old = json.load(open(fp_path)) if os.path.exists(fp_path) else {}
    measured = set(read_vjs(a.vjs))
    diff = [k for k in fps if k in old and old[k] != fps[k]]
    nofp = [k for k in fps if k not in old and stem(k) in measured]       # 지문 없이 잰 VJS 는 재사용하지 않음 (Codex r2)
    if diff or nofp:
        print(f"[b24] VJS 를 잰 뒤 바뀐 후보 {diff[:3]} ({len(diff)}) · 지문 없이 잰 후보 {nofp[:3]} ({len(nofp)}) → {a.vjs} 를 옮긴 뒤 다시", flush=True)
        return 2
    old.update(fps); fps = old
    _atomic_json(fp_path, fps)
    _atomic_csv(a.out, ["video", "prompt_id", "seed", "prompt"], out)
    print(f"[b24] 후보 목록 {len(out)} 개 → {a.out}", flush=True)
    return 0


def pick(rule, vals_wm, vals_vjs, sign=1):
    """vals_* [(k, 값)] (k 오름차순) → 고른 k."""
    if rule == "base":
        return 0
    if rule == "wmreward":
        return W.choose(vals_wm)
    best = None
    for k, v in vals_vjs:                       # 같은 값이면 앞 후보
        if best is None or sign * v > sign * best[1]:
            best = (k, v)
    return best[0]


def cmd_select(a):
    from utils_local.jepa_reward.wan import file_fp
    if not a.selection.endswith(".csv"):
        raise SystemExit(f"[b24] --selection 은 .csv: {a.selection}")
    slots, n = read_cands(a.cands)
    wm = W.read_jsonl(a.wm_scores)
    vj = read_vjs(a.vjs)
    fp_path = os.path.join(os.path.dirname(os.path.abspath(a.cands)), "cand_fp.json")
    vfp = json.load(open(fp_path)) if os.path.exists(fp_path) else None
    if vfp is None:
        raise SystemExit(f"[b24] {fp_path} 없음 (cand_list 단계) → VJS 가 어느 영상의 점수인지 확인할 수 없음")
    cur_fp = cand_fps([r for rs in slots.values() for r in rs], a.cand_root)
    os.makedirs(os.path.join(a.gen_out), exist_ok=True); os.makedirs(a.results, exist_ok=True)
    sel, lst, caps, n_copy, bad = [], [], [], 0, []
    for (pid, s), rs in sorted(slots.items()):
        rs = sorted(rs, key=lambda r: int(r["cand_k"]))
        vw, vv = [], []
        for r in rs:
            k = int(r["cand_k"]); p = os.path.join(a.cand_root, r["cand_video"])
            x = wm.get(r["cand_video"])
            if x is None or x.get("video_fp") != file_fp(p) or not math.isfinite(float(x.get("surprise", float("nan")))):
                bad.append(f"wmreward:{r['cand_video']}"); continue
            if stem(r["cand_video"]) not in vj or vfp.get(r["cand_video"]) != cur_fp[r["cand_video"]]:
                bad.append(f"vjs:{r['cand_video']}"); continue
            vw.append((k, float(x["surprise"]))); vv.append((k, vj[stem(r["cand_video"])]))
        if len(vw) != n:
            continue
        k = pick(a.rule, vw, vv, a.vjs_sign)
        ch = rs[k]
        name = video_id(ch["prompt"], s) + ".mp4"
        dst = os.path.join(a.results, name)
        n_copy += W.copy_if_diff(os.path.join(a.cand_root, ch["cand_video"]), dst)
        row = {"prompt_id": pid, "slot_seed": s, "video": name, "chosen_k": k, "chosen_seed": ch["cand_seed"], "chosen_video": ch["cand_video"],
               "chosen_surprise": dict(vw)[k], "chosen_vjs": dict(vv)[k], "n_cand": n,
               "wm_k": W.choose(vw), "vjs_k": pick("vjs", vw, vv, a.vjs_sign)}
        for kk in range(n):
            row[f"surprise_c{kk}"] = dict(vw)[kk]; row[f"vjs_c{kk}"] = dict(vv)[kk]
        sel.append(row)
        lst.append({"video": os.path.relpath(dst, a.gen_out), "prompt_id": pid, "seed": s, "prompt": ch["prompt"]})
        caps.append({"video": name, "caption": ch["prompt"]})
    if bad:
        raise SystemExit(f"[b24] 점수가 없거나 영상과 다른 후보 {len(bad)} 개 (예 {bad[:3]}) → score·measure 를 같은 명령으로 이어서")
    cols = ["prompt_id", "slot_seed", "video", "chosen_k", "chosen_seed", "chosen_video", "chosen_surprise", "chosen_vjs", "n_cand", "wm_k", "vjs_k"] + \
        [f"{p}_c{k}" for k in range(n) for p in ("surprise", "vjs")]
    W.write_csv(a.selection, sel, cols)
    W.write_csv(os.path.join(a.gen_out, "list.csv"), lst, ["video", "prompt_id", "seed", "prompt"])
    W.write_csv(a.captions, caps, ["video", "caption"])
    from utils_local.physical_aware.b20_rank import sha256_file
    manifest = sha256_file(a.cands)[:16] + "_" + sha256_file(fp_path)[:16]      # 후보 표 + 후보 영상 지문 (표에서 arm 사이 같은 묶음인지; Codex r3)
    summ = {"rule": a.rule, "vjs_sign": a.vjs_sign, "pool_manifest": manifest, "n_slots": len(sel), "n_cand": n,
            "chosen_k_counts": {str(k): sum(1 for r in sel if r["chosen_k"] == k) for k in range(n)},
            "mean_chosen_surprise": statistics.fmean(r["chosen_surprise"] for r in sel),
            "mean_chosen_vjs": statistics.fmean(r["chosen_vjs"] for r in sel),
            "wm_vjs_same_choice": sum(1 for r in sel if r["wm_k"] == r["vjs_k"]) / len(sel)}
    _atomic_json(a.selection[:-4] + ".json", summ)
    print(f"[b24] select rule={a.rule}: slot {len(sel)}, 고른 후보 {summ['chosen_k_counts']}, 새로 복사 {n_copy} → {a.results}", flush=True)
    return 0


def cmd_table(a):
    arms = {}
    for x in a.arm:
        name, _, rest = x.partition("=")
        sel, _, vp = rest.partition(",")
        if name not in RULES or not sel or not vp:
            raise SystemExit(f"[b24] --arm 은 <{'|'.join(RULES)}>=<selection.csv>,<videophy_per_video.csv>: {x}")
        sj = sel[:-4] + ".json"
        if not os.path.exists(sj):
            raise SystemExit(f"[b24] {sj} 없음 (select 단계)")
        arms[name] = (list(csv.DictReader(open(sel, newline=""))), read_videophy(vp), json.load(open(sj)).get("pool_manifest"))
    if "base" not in arms:
        raise SystemExit("[b24] 표에는 base arm 이 있어야 함 (짝 비교 기준)")
    if len({m for _, _, m in arms.values()}) != 1 or None in {m for _, _, m in arms.values()}:
        raise SystemExit(f"[b24] arm 사이 후보 묶음 (pool_manifest) 이 다름: { {n: m for n, (_, _, m) in arms.items()} }")
    keyed = {n: {(r["prompt_id"], r["slot_seed"]): r for r in rows} for n, (rows, _, _) in arms.items()}
    slots = set(keyed["base"])
    if any(set(v) != slots for v in keyed.values()):
        raise SystemExit("[b24] arm 사이 slot 이 다름 (같은 후보 묶음·설정으로 다시)")
    res, miss = {}, {}
    thr = lambda xs: sum(x >= 0.5 for x in xs) / len(xs) if xs else None     # VideoPhy 공식 집계 (videophy_eval: 점수 ≥ 0.5 비율)
    for n, (rows, vp, _) in arms.items():
        sc = {k: vp.get(stem(r["video"]), {}) for k, r in keyed[n].items()}
        miss[n] = sum(1 for d in sc.values() if d.get("pc") is None or d.get("sa") is None)
        ok = [k for k, d in sc.items() if d.get("pc") is not None and d.get("sa") is not None]
        res[n] = {"n_slots": len(slots), "n_scored": len(ok),
                  "pc": thr([sc[k]["pc"] for k in ok]), "sa": thr([sc[k]["sa"] for k in ok]),
                  "pc_raw_mean": statistics.fmean(sc[k]["pc"] for k in ok) if ok else None,
                  "sa_raw_mean": statistics.fmean(sc[k]["sa"] for k in ok) if ok else None,
                  "surprise": statistics.fmean(float(r["chosen_surprise"]) for r in rows),
                  "vjs": statistics.fmean(float(r["chosen_vjs"]) for r in rows), "_s": {k: sc[k] for k in ok}}
    if any(miss.values()) and a.require_all:
        print(f"[b24] VideoPhy 점수가 빠진 slot: {miss} → 표를 쓰지 않음 (videophy 단계를 같은 명령으로 이어서)", flush=True)
        return 3
    b = res["base"]["_s"]
    for n in res:
        x = res[n]["_s"]; ks = [k for k in x if k in b]
        for m in ("pc", "sa"):
            bi = [(x[k][m] >= 0.5) - (b[k][m] >= 0.5) for k in ks]      # slot 짝: 통과 여부 차 (−1/0/+1)
            raw = [x[k][m] - b[k][m] for k in ks]
            res[n][f"{m}_minus_base"] = statistics.fmean(bi) if bi else None
            res[n][f"{m}_raw_minus_base"] = statistics.fmean(raw) if raw else None
            res[n][f"{m}_win_tie_loss_vs_base"] = [sum(v > 0 for v in bi), sum(v == 0 for v in bi), sum(v < 0 for v in bi)]       # 통과 여부 기준
            res[n][f"{m}_raw_win_tie_loss_vs_base"] = [sum(v > 0 for v in raw), sum(v == 0 for v in raw), sum(v < 0 for v in raw)]
    for n in res:
        res[n].pop("_s")
    out = {"arms": res, "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수", "rules": {"base": "후보 0", "wmreward": W.SELECT_RULE, "vjs": "argmax(sign·VJS), ties -> first"}}
    os.makedirs(a.out_dir, exist_ok=True)
    _atomic_json(os.path.join(a.out_dir, "b24_table.json"), out)
    cols = ["arm", "n_slots", "n_scored", "pc", "sa", "pc_minus_base", "sa_minus_base", "pc_raw_mean", "sa_raw_mean", "pc_raw_minus_base",
            "sa_raw_minus_base", "pc_pass_win", "pc_pass_tie", "pc_pass_loss", "surprise", "vjs"]
    _atomic_csv(os.path.join(a.out_dir, "b24_table.csv"), cols,
                [[n, v["n_slots"], v["n_scored"], v["pc"], v["sa"], v["pc_minus_base"], v["sa_minus_base"], v["pc_raw_mean"], v["sa_raw_mean"],
                  v["pc_raw_minus_base"], v["sa_raw_minus_base"], *v["pc_win_tie_loss_vs_base"], v["surprise"], v["vjs"]] for n, v in res.items()])
    print("[b24] " + " | ".join(f"{n}: PC {v['pc']} (−base {v['pc_minus_base']}) SA {v['sa']} (−base {v['sa_minus_base']})" for n, v in res.items()), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("cand_list"); s.add_argument("--cands", required=True); s.add_argument("--cand_root", required=True); s.add_argument("--out", required=True)
    s.add_argument("--vjs", required=True, help="VJS 측정 폴더 (지문 없이 잰 점수가 있는지 확인)")
    s = sub.add_parser("select")
    s.add_argument("--rule", required=True, choices=RULES); s.add_argument("--cands", required=True); s.add_argument("--cand_root", required=True)
    s.add_argument("--wm_scores", required=True); s.add_argument("--vjs", required=True); s.add_argument("--gen_out", required=True)
    s.add_argument("--results", required=True); s.add_argument("--captions", required=True); s.add_argument("--selection", required=True)
    s.add_argument("--vjs_sign", type=int, default=1, choices=[1], help="1 만 (VJS 클수록 좋음; Codex r1)")
    s = sub.add_parser("table"); s.add_argument("--arm", action="append", required=True); s.add_argument("--out_dir", required=True)
    s.add_argument("--require_all", type=int, default=1, choices=[0, 1])
    a = ap.parse_args(argv)
    return {"cand_list": cmd_cand_list, "select": cmd_select, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
