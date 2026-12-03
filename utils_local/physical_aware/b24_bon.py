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
  pc_oracle = argmax(후보의 VideoPhy PC 원점수) (같은 값이면 앞 후보; 2026-12-02 사용자 "BoN 을 PC 로"). 평가기로 고르는 oracle 상한:
             VideoPhy PC 칸은 고른 기준과 같은 평가기라 순환 (상한 확인용), VideoPhy-2 가 독립 확인. 점수 = <pc_cand_dir>/c<k>/eval/videophy_per_video.csv
             (videophy_eval 을 후보 열마다), 그 record 의 videophy_fingerprint.json 의 영상 sha256 이 cand_fp.json 과 같아야 씀.
  voe      = argmax(VoE surprise 점수) (같은 값이면 앞 후보; 2026-11-29). 점수 = vjepa_proxy.voe_bon score 의 후보 묶음 전체 순위 평균 (클수록 덜 놀람)
  aprx_top<k> = argmax(sign·S_k) (같은 값이면 앞 후보), S_k = Σ_{i≤k} log max(σ_i, 1e-6) = truncated VJS_k (공유 함수 jepa_score.sv_trunc.truncated_vjs;
             2026-11-25 261201 TODO "aprx_vjs (Top-1,2,4 sgv) 으로 BoN"). σ = 같은 measure 가 VJS 와 함께 쓴 <vjs>/sv/<id>.npy 를 내림차순으로.
             새 GPU 계산 없음. sv 파일이 그 점수의 것인지 Σ_all log max(σ, 1e-6) 와 score 를 맞춰 봄 (다르면 멈춤).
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

RULES = ("base", "wmreward", "vjs", "voe", "pc_oracle")
SV_EPS = 1e-6                                   # measure 의 --eps 기본값 = jepa_score.sv_trunc.EPS


def aprx_k(rule):
    """'aprx_top<k>' → k (양의 정수), 그 밖은 None."""
    if rule.startswith("aprx_top") and rule[8:].isdigit() and int(rule[8:]) > 0:
        return int(rule[8:])
    return None


def read_vjs_rec(d):
    """measure 출력 폴더 → {stem: 마지막 유효 기록 (score·sv_max·sv_min·n_clipped)} (read_vjs 와 같은 파일·순서)."""
    out = {}
    for fn in (sorted(os.listdir(d)) if os.path.isdir(d) else []):
        if fn.startswith("scores") and fn.endswith(".jsonl"):
            for line in open(os.path.join(d, fn)):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(r.get("score"), (int, float)) and math.isfinite(r["score"]):
                    out[stem(r["id"])] = r
    return out


def valid_rule(rule):
    return rule in RULES or aprx_k(rule) is not None


def rule_type(s):
    if not valid_rule(s):
        raise argparse.ArgumentTypeError(f"rule 은 {'|'.join(RULES)}|aprx_top<k>: {s}")
    return s


def read_sv_topk(vjs_dir, cand_video, rec, k):
    """<vjs>/sv/<id>.npy → truncated VJS_k (공유 함수 jepa_score.sv_trunc.truncated_vjs; leading sgv·truncated VJS 실험과 같은 정의).
    sv 가 없거나 같은 측정 기록 (scores.jsonl 의 score·sv_max·sv_min·n_clipped) 과 다르면 None
    (옛·다른 측정의 sv 를 쓰지 않음; Codex r1: Σ 만으로는 다른 스펙트럼을 못 가름 → 최대·최소·eps 미만 수까지 맞춤)."""
    from utils_local.jepa_score import sv_trunc as ST
    p = ST.sv_file(vjs_dir, cand_video)
    if not os.path.isfile(p):
        return None
    try:
        sv = ST.sorted_sv(ST.load_sv(vjs_dir, cand_video))
        full = ST.full_vjs(sv, SV_EPS)
    except ValueError:
        return None
    score = rec.get("score")
    close = lambda x, y: x is not None and abs(float(x) - float(y)) <= 1e-5 * max(1.0, abs(float(y)))
    if (k > sv.size or score is None or abs(full - score) > 1e-3 * max(1.0, abs(score))
            or not close(rec.get("sv_max"), sv[0]) or not close(rec.get("sv_min"), sv[-1])
            or rec.get("n_clipped") is None or int(rec["n_clipped"]) != int((sv < SV_EPS).sum())):
        return None
    return ST.truncated_vjs(sv, k, SV_EPS)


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
    if rule in ("voe", "pc_oracle"):            # vals_vjs 자리에 VoE·PC 점수 (클수록 좋음)
        best = None
        for k, v in vals_vjs:
            if best is None or v > best[1]:
                best = (k, v)
        return best[0]
    best = None
    for k, v in vals_vjs:                       # 같은 값이면 앞 후보
        if best is None or sign * v > sign * best[1]:
            best = (k, v)
    return best[0]


def _fmean(xs):
    """유한한 값만 평균 (VJS 를 아직 안 잰 arm 은 None)."""
    xs = [float(x) for x in xs if x not in ("", None) and math.isfinite(float(x))]
    return statistics.fmean(xs) if xs else None


def read_voe(path, cands):
    """vjepa_proxy.voe_bon score 의 csv → {cand_video: {voe, video_fp}}. 점수가 이 후보 묶음 (candidates.csv 지문) 에서 나왔고 유한해야 함 (Codex voe_bon r2)."""
    from utils_local.physical_aware.vjepa_proxy.extract import file_sha
    meta = path[:-4] + ".json"
    if not os.path.exists(meta) or json.load(open(meta)).get("cands_sha") != file_sha(cands):
        raise SystemExit(f"[b24] {path}: 다른 후보 묶음의 VoE 점수 (voe_score 를 다시)")
    out = {}
    for r in csv.DictReader(open(path, newline="")):
        v = float(r["voe"])
        if not math.isfinite(v):
            raise SystemExit(f"[b24] {path}: 유한하지 않은 VoE ({r['cand_video']})")
        out[r["cand_video"]] = {"voe": v, "video_fp": r["video_fp"]}
    return out


def read_pc_cand(d, slots, vfp):
    """후보 열마다 videophy_eval 결과 → {cand_video: PC 원점수}. 평가 때 영상 sha256 (record 지문) 이 cand_fp.json 과 같은 것만 (2026-12-02)."""
    out, bad, evs = {}, [], set()
    ks = sorted({int(r["cand_k"]) for rs in slots.values() for r in rs})
    for k in ks:
        pv = os.path.join(d, f"c{k}", "eval", "videophy_per_video.csv")
        fpj = os.path.join(d, f"c{k}", "record", "videophy_fingerprint.json")
        if not (os.path.exists(pv) and os.path.exists(fpj)):
            raise SystemExit(f"[b24] pc_oracle: {pv} 또는 {fpj} 없음 (후보 VideoPhy 단계를 먼저)")
        sc = read_videophy(pv)
        fj = json.load(open(fpj))
        if fj.get("bench") != "videophy":
            raise SystemExit(f"[b24] pc_oracle: {fpj} 는 VideoPhy (videocon_physics) 평가가 아님 ({fj.get('bench')})")
        evs.add(json.dumps([fj.get("ckpt"), fj.get("code")], sort_keys=True))     # 열마다 같은 평가기 ckpt·공식 code 여야 (Codex pc_oracle r2)
        fv = {os.path.basename(p): f.get("sha256") for p, f in fj.get("videos", {}).items()}
        for rs in slots.values():
            for r in rs:
                if int(r["cand_k"]) != k:
                    continue
                name = os.path.basename(r["cand_video"])
                pc = sc.get(stem(name), {}).get("pc")
                if pc is None or fv.get(name) is None or fv.get(name) != vfp.get(r["cand_video"]):
                    bad.append(r["cand_video"]); continue
                out[r["cand_video"]] = float(pc)
    if len(evs) != 1:
        raise SystemExit(f"[b24] pc_oracle: 후보 열마다 평가기 ckpt·code 지문이 다름 ({len(evs)} 가지) → 같은 평가기로 다시")
    if bad:
        raise SystemExit(f"[b24] pc_oracle: PC 가 없거나 영상 지문이 다른 후보 {len(bad)} 개 (예 {bad[:3]}) → 후보 VideoPhy 를 같은 명령으로 이어서")
    return out


def cmd_cand_captions(a):
    """후보 열 c<k> 마다 videophy_eval 용 caption csv (video = 파일 이름, caption = prompt) → <out_dir>/c<k>/captions.csv (tmp → rename)."""
    rows = list(csv.DictReader(open(a.cands, newline="")))
    by = {}
    for r in rows:
        by.setdefault(int(r["cand_k"]), []).append({"video": os.path.basename(r["cand_video"]), "caption": r["prompt"]})
    for k, rs in sorted(by.items()):
        if len({x["video"] for x in rs}) != len(rs):
            raise SystemExit(f"[b24] c{k}: 같은 파일 이름이 두 번")
        os.makedirs(os.path.join(a.out_dir, f"c{k}"), exist_ok=True)
        W.write_csv(os.path.join(a.out_dir, f"c{k}", "captions.csv"), rs, ["video", "caption"])
    print(f"[b24] 후보 caption {len(rows)} 개 ({len(by)} 열) → {a.out_dir}", flush=True)
    return 0


def cmd_select(a):
    from utils_local.jepa_reward.wan import file_fp
    if not a.selection.endswith(".csv"):
        raise SystemExit(f"[b24] --selection 은 .csv: {a.selection}")
    slots, n = read_cands(a.cands)
    wm = W.read_jsonl(a.wm_scores)
    need_vjs = a.rule == "vjs" or aprx_k(a.rule) is not None      # VJS 를 아직 안 잰 후보 묶음에서도 base·wmreward·voe 는 고를 수 있게 (2026-11-29)
    vj = read_vjs(a.vjs) if os.path.isdir(a.vjs) else {}
    voe = read_voe(a.voe_scores, a.cands) if a.voe_scores else {}
    if a.rule == "voe" and not voe:
        raise SystemExit("[b24] --rule voe 에는 --voe_scores 가 필요")
    if a.rule == "pc_oracle" and not a.pc_cand_dir:
        raise SystemExit("[b24] --rule pc_oracle 에는 --pc_cand_dir 가 필요")
    vrec = read_vjs_rec(a.vjs) if aprx_k(a.rule) else {}
    fp_path = os.path.join(os.path.dirname(os.path.abspath(a.cands)), "cand_fp.json")
    vfp = json.load(open(fp_path)) if os.path.exists(fp_path) else None
    if vfp is None:
        raise SystemExit(f"[b24] {fp_path} 없음 (cand_list 단계) → VJS 가 어느 영상의 점수인지 확인할 수 없음")
    cur_fp = cand_fps([r for rs in slots.values() for r in rs], a.cand_root)
    if a.rule == "pc_oracle":                    # 평가 때 sha == 지금 파일 sha == cand_fp.json (Codex pc_oracle r1)
        stale = [k for k, v in cur_fp.items() if vfp.get(k) != v]
        if stale:
            raise SystemExit(f"[b24] pc_oracle: cand_fp.json 과 지금 후보 영상이 다름 {len(stale)} 개 (예 {stale[:3]}) → cand_list 를 다시")
    pcs = read_pc_cand(a.pc_cand_dir, slots, cur_fp) if a.rule == "pc_oracle" else {}
    os.makedirs(os.path.join(a.gen_out), exist_ok=True); os.makedirs(a.results, exist_ok=True)
    sel, lst, caps, n_copy, bad = [], [], [], 0, []
    from tqdm import tqdm
    for (pid, s), rs in tqdm(sorted(slots.items()), desc=f"b24 select {a.rule}", unit="slot", mininterval=30, file=sys.stdout):
        rs = sorted(rs, key=lambda r: int(r["cand_k"]))
        vw, vv, vo, vp = [], [], [], []
        for r in rs:
            k = int(r["cand_k"]); p = os.path.join(a.cand_root, r["cand_video"])
            x = wm.get(r["cand_video"])
            if x is None or x.get("video_fp") != file_fp(p) or not math.isfinite(float(x.get("surprise", float("nan")))):
                bad.append(f"wmreward:{r['cand_video']}"); continue
            has_vjs = stem(r["cand_video"]) in vj and vfp.get(r["cand_video"]) == cur_fp[r["cand_video"]]
            if need_vjs and not has_vjs:
                bad.append(f"vjs:{r['cand_video']}"); continue
            if a.rule == "voe":
                y = voe.get(r["cand_video"])
                if y is None or y["video_fp"] != file_fp(p):
                    bad.append(f"voe:{r['cand_video']}"); continue
            vw.append((k, float(x["surprise"]))); vv.append((k, vj[stem(r["cand_video"])] if has_vjs else float("nan")))
            if voe:
                vo.append((k, voe[r["cand_video"]]["voe"] if r["cand_video"] in voe else float("nan")))
            if pcs:
                vp.append((k, pcs[r["cand_video"]]))
        if len(vw) != n:
            continue
        va = None
        if aprx_k(a.rule):                         # 근사 top-k VJS: 같은 측정의 sv 에서 (새 GPU 계산 없음)
            va = [(kk, read_sv_topk(a.vjs, rs[kk]["cand_video"], vrec.get(stem(rs[kk]["cand_video"]), {}), aprx_k(a.rule))) for kk, v in vv]
            miss = [rs[kk]["cand_video"] for kk, v in va if v is None]
            if miss:
                bad.extend(f"sv:{m}" for m in miss); continue
        k = pick("vjs", vw, va, a.vjs_sign) if va is not None else (pick("voe", vw, vo) if a.rule == "voe" else
                                                                     pick("pc_oracle", vw, vp) if a.rule == "pc_oracle" else pick(a.rule, vw, vv, a.vjs_sign))
        ch = rs[k]
        name = video_id(ch["prompt"], s) + ".mp4"
        dst = os.path.join(a.results, name)
        n_copy += W.copy_if_diff(os.path.join(a.cand_root, ch["cand_video"]), dst)
        row = {"prompt_id": pid, "slot_seed": s, "video": name, "chosen_k": k, "chosen_seed": ch["cand_seed"], "chosen_video": ch["cand_video"],
               "chosen_surprise": dict(vw)[k], "chosen_vjs": dict(vv)[k], "n_cand": n,
               "wm_k": W.choose(vw), "vjs_k": pick("vjs", vw, vv, a.vjs_sign) if all(math.isfinite(v) for _, v in vv) else ""}
        if voe:
            row["chosen_voe"] = dict(vo)[k]; row.update({f"voe_c{kk}": dict(vo)[kk] for kk in range(n)})
        if pcs:
            row["chosen_pc_cand"] = dict(vp)[k]; row.update({f"pc_cand_c{kk}": dict(vp)[kk] for kk in range(n)})
        for kk in range(n):
            row[f"surprise_c{kk}"] = dict(vw)[kk]; row[f"vjs_c{kk}"] = dict(vv)[kk]
        if va is not None:
            row["chosen_aprx"] = dict(va)[k]
            for kk in range(n):
                row[f"aprx_c{kk}"] = dict(va)[kk]
        sel.append(row)
        lst.append({"video": os.path.relpath(dst, a.gen_out), "prompt_id": pid, "seed": s, "prompt": ch["prompt"]})
        caps.append({"video": name, "caption": ch["prompt"]})
    if bad:
        hint = " (sv: 이 VJS 측정에 맞는 sv/<id>.npy 가 없음 → vjs 폴더를 옮기고 measure --save_sv 1 로 다시)" if any(b.startswith("sv:") for b in bad) else ""
        raise SystemExit(f"[b24] 점수 (·sv) 가 없거나 영상과 다른 후보 {len(bad)} 개 (예 {bad[:3]}) → score·measure 를 같은 명령으로 이어서{hint}")
    cols = ["prompt_id", "slot_seed", "video", "chosen_k", "chosen_seed", "chosen_video", "chosen_surprise", "chosen_vjs", "n_cand", "wm_k", "vjs_k"] + \
        [f"{p}_c{k}" for k in range(n) for p in ("surprise", "vjs")] + \
        (["chosen_aprx"] + [f"aprx_c{k}" for k in range(n)] if aprx_k(a.rule) else []) + \
        (["chosen_voe"] + [f"voe_c{k}" for k in range(n)] if voe else []) + \
        (["chosen_pc_cand"] + [f"pc_cand_c{k}" for k in range(n)] if pcs else [])
    W.write_csv(a.selection, sel, cols)
    W.write_csv(os.path.join(a.gen_out, "list.csv"), lst, ["video", "prompt_id", "seed", "prompt"])
    W.write_csv(a.captions, caps, ["video", "caption"])
    from utils_local.physical_aware.b20_rank import sha256_file
    manifest = sha256_file(a.cands)[:16] + "_" + sha256_file(fp_path)[:16]      # 후보 표 + 후보 영상 지문 (표에서 arm 사이 같은 묶음인지; Codex r3)
    summ = {"rule": a.rule, "vjs_sign": a.vjs_sign, "pool_manifest": manifest, "n_slots": len(sel), "n_cand": n,
            "chosen_k_counts": {str(k): sum(1 for r in sel if r["chosen_k"] == k) for k in range(n)},
            "mean_chosen_surprise": statistics.fmean(r["chosen_surprise"] for r in sel),
            "mean_chosen_vjs": _fmean([r["chosen_vjs"] for r in sel]),
            "wm_vjs_same_choice": (sum(1 for r in sel if r["wm_k"] == r["vjs_k"]) / len(sel)) if all(r["vjs_k"] != "" for r in sel) else None,
            **({"voe_scores": a.voe_scores, "mean_chosen_voe": _fmean([r["chosen_voe"] for r in sel])} if voe else {}),
            **({"pc_cand_dir": a.pc_cand_dir, "mean_chosen_pc_cand": _fmean([r["chosen_pc_cand"] for r in sel])} if pcs else {})}
    _atomic_json(a.selection[:-4] + ".json", summ)
    print(f"[b24] select rule={a.rule}: slot {len(sel)}, 고른 후보 {summ['chosen_k_counts']}, 새로 복사 {n_copy} → {a.results}", flush=True)
    return 0


def cmd_table(a):
    arms, vp2s = {}, {}
    for x in a.arm:
        name, _, rest = x.partition("=")
        sel, _, vps = rest.partition(",")
        vp, _, vp2 = vps.partition(",")              # 셋째 (선택) = videophy2_per_video.csv (2026-11-24 main table)
        if not valid_rule(name) or not sel or not vp or "," in vp2:
            raise SystemExit(f"[b24] --arm 은 <{'|'.join(RULES)}|aprx_top<k>>=<selection.csv>,<videophy_per_video.csv>[,<videophy2_per_video.csv>]: {x}")
        if vp2 and not os.path.exists(vp2):
            raise SystemExit(f"[b24] {vp2} 없음 (videophy2 단계)")
        vp2s[name] = read_videophy(vp2) if vp2 else None
        sj = sel[:-4] + ".json"
        if not os.path.exists(sj):
            raise SystemExit(f"[b24] {sj} 없음 (select 단계)")
        sjd = json.load(open(sj))
        if sjd.get("rule") != name:                # arm 이름과 그 선택 규칙이 같아야 함 (Codex aprx_svtrunc r2)
            raise SystemExit(f"[b24] --arm {name} 의 selection 규칙이 {sjd.get('rule')!r} ({sj})")
        arms[name] = (list(csv.DictReader(open(sel, newline=""))), read_videophy(vp), sjd.get("pool_manifest"))
    if "base" not in arms:
        raise SystemExit("[b24] 표에는 base arm 이 있어야 함 (짝 비교 기준)")
    has_vp2 = all(v is not None for v in vp2s.values())
    if not has_vp2 and any(v is not None for v in vp2s.values()):
        raise SystemExit("[b24] VideoPhy-2 csv 는 모든 arm 에 주거나 모두 빼야 함")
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
                  "vjs": _fmean([r["chosen_vjs"] for r in rows]), "_s": {k: sc[k] for k in ok}}
        if has_vp2:                                   # VideoPhy-2 (1–5, 0 = 공식 parse 실패 → 공식 집계처럼 평균에 넣음; videophy_eval summarize 와 같음)
            s2 = {k: vp2s[n].get(stem(r["video"]), {}) for k, r in keyed[n].items()}
            miss[n] += sum(1 for d in s2.values() if d.get("pc") is None or d.get("sa") is None)
            ok2 = [k for k, d in s2.items() if d.get("pc") is not None and d.get("sa") is not None]
            res[n].update({"vp2_n_scored": len(ok2),
                           "vp2_sa_mean": statistics.fmean(s2[k]["sa"] for k in ok2) if ok2 else None,
                           "vp2_pc_mean": statistics.fmean(s2[k]["pc"] for k in ok2) if ok2 else None,
                           "vp2_sa_ge4": sum(s2[k]["sa"] >= 4 for k in ok2) / len(ok2) if ok2 else None,
                           "vp2_pc_ge4": sum(s2[k]["pc"] >= 4 for k in ok2) / len(ok2) if ok2 else None})
    if any(miss.values()) and a.require_all:
        print(f"[b24] VideoPhy (·VideoPhy-2) 점수가 빠진 slot: {miss} → 표를 쓰지 않음 (videophy 단계를 같은 명령으로 이어서)", flush=True)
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
            if "wmreward" in res:                  # 메인 비교 (ours − WMReward, 같은 slot 짝; Codex r1)
                w = res["wmreward"]["_s"]; kw = [kk for kk in x if kk in w]
                res[n][f"{m}_minus_wmreward"] = statistics.fmean((x[kk][m] >= 0.5) - (w[kk][m] >= 0.5) for kk in kw) if kw else None
                res[n][f"{m}_raw_minus_wmreward"] = statistics.fmean(x[kk][m] - w[kk][m] for kk in kw) if kw else None
    for n in res:
        res[n].pop("_s")
    out = {"arms": res, "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수"
           + ("; vp2_* = VideoPhy-2 AutoRater (1–5) 평균·≥4 비율 (parse 실패 0 포함, 공식 집계)" if has_vp2 else ""), "rules": {"base": "후보 0", "wmreward": W.SELECT_RULE, "vjs": "argmax(sign·VJS), ties -> first", "voe": "argmax(VoE surprise 점수 = 후보 묶음 전체 rank 평균 of −max surprise, context 4·8·12), ties -> first", "pc_oracle": "argmax(후보 VideoPhy PC 원점수), ties -> first (oracle 상한; VideoPhy PC 칸은 순환)",
                                                         **{n: f"argmax(sign·S_{aprx_k(n)}), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first" for n in res if aprx_k(n)}}}
    os.makedirs(a.out_dir, exist_ok=True)
    _atomic_json(os.path.join(a.out_dir, "b24_table.json"), out)
    cols = ["arm", "n_slots", "n_scored", "pc", "sa", "pc_minus_base", "sa_minus_base", "pc_raw_mean", "sa_raw_mean", "pc_raw_minus_base",
            "sa_raw_minus_base", "pc_pass_win", "pc_pass_tie", "pc_pass_loss", "surprise", "vjs"]
    v2c = ["vp2_n_scored", "vp2_sa_mean", "vp2_pc_mean", "vp2_sa_ge4", "vp2_pc_ge4"] if has_vp2 else []
    v2c += ["pc_minus_wmreward", "sa_minus_wmreward", "pc_raw_minus_wmreward", "sa_raw_minus_wmreward"] if "wmreward" in res else []
    _atomic_csv(os.path.join(a.out_dir, "b24_table.csv"), cols + v2c,
                [[n, v["n_slots"], v["n_scored"], v["pc"], v["sa"], v["pc_minus_base"], v["sa_minus_base"], v["pc_raw_mean"], v["sa_raw_mean"],
                  v["pc_raw_minus_base"], v["sa_raw_minus_base"], *v["pc_win_tie_loss_vs_base"], v["surprise"], v["vjs"]] + [v[c] for c in v2c]
                 for n, v in res.items()])
    print("[b24] " + " | ".join(f"{n}: PC {v['pc']} (−base {v['pc_minus_base']}) SA {v['sa']} (−base {v['sa_minus_base']})" for n, v in res.items()), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("cand_list"); s.add_argument("--cands", required=True); s.add_argument("--cand_root", required=True); s.add_argument("--out", required=True)
    s.add_argument("--vjs", required=True, help="VJS 측정 폴더 (지문 없이 잰 점수가 있는지 확인)")
    s = sub.add_parser("select")
    s.add_argument("--rule", required=True, type=rule_type, help="base|wmreward|vjs|aprx_top<k>"); s.add_argument("--cands", required=True); s.add_argument("--cand_root", required=True)
    s.add_argument("--wm_scores", required=True); s.add_argument("--vjs", required=True); s.add_argument("--gen_out", required=True)
    s.add_argument("--results", required=True); s.add_argument("--captions", required=True); s.add_argument("--selection", required=True)
    s.add_argument("--vjs_sign", type=int, default=1, choices=[1], help="1 만 (VJS 클수록 좋음; Codex r1)")
    s.add_argument("--voe_scores", default="", help="voe arm: vjepa_proxy.voe_bon score 의 csv (cand_video, voe, video_fp)")
    s.add_argument("--pc_cand_dir", default="", help="pc_oracle arm: 후보 열마다 videophy_eval 한 폴더 (<dir>/c<k>/{eval,record})")
    s = sub.add_parser("cand_captions"); s.add_argument("--cands", required=True); s.add_argument("--out_dir", required=True)
    s = sub.add_parser("table"); s.add_argument("--arm", action="append", required=True); s.add_argument("--out_dir", required=True)
    s.add_argument("--require_all", type=int, default=1, choices=[0, 1])
    a = ap.parse_args(argv)
    return {"cand_list": cmd_cand_list, "select": cmd_select, "table": cmd_table, "cand_captions": cmd_cand_captions}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
