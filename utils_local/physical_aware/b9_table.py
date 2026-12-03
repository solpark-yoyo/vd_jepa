"""B9 arm 표 (CPU): arm 마다 VideoPhy SA·PC, VideoPhy-2 SA·PC, 정확 VJS, 움직임 (u_mag) 과 PGML 식 지표를 모으고,
기준 arm (--refs, 기본 videorepa = SOTA baseline 방법 VideoREPA 재학습, base = flow matching 만 LoRA, baseline = 학습 없음) 대비
같은 prompt·seed 짝 차이를 검정한다.

  python -m utils_local.physical_aware.b9_table --cond_dir workdir/<MODE>/physical_aware/B9/<cond> --arms baseline,base,videorepa,aprx_vjs_loss \
      [--refs videorepa,base,baseline] [--verdict_ref videorepa] [--verdict_arms aprx_vjs_loss,vjs_rw,vjs_rw_contrastive,vjs_draft]
      [--jepa_sign 1] [--min_valid 0.05] [--min_reg_n 6]
읽는 것 (cond 폴더 아래, arm 마다; 없는 파일은 그 지표만 빈칸):
  record/<arm>/gen/list.csv               video, prompt_id, seed, prompt (jepa_reward.gen)
  record/<arm>/vjs/scores.jsonl           정확 VJS (jepa_score.measure)
  eval/<arm>/<--metrics_name>             u_mag·LPMC·PGML·CLIP (physical_aware.b5_metrics; 기본 metrics.jsonl, B9.sh 는 CLIP model 별 이름)
  eval/<arm>/videophy_per_video.csv       VideoPhy (VideoCon-Physics) sa·pc 0–1   (physbench.videophy_eval --bench videophy)
  eval/<arm>/videophy2_per_video.csv      VideoPhy-2 AutoRater sa·pc 1–5          (--bench videophy2)
새 workdir 규칙 (2026-11-19, utils_local/common/wd_layout.py): --cond_dir 대신 --arm_dir <arm>=<method 폴더> (arm 마다) 와 --setting <평가 설정>,
  --out_dir <표 폴더 (wd_table)>. 그때 arm 마다 읽는 자리: <method>/record/<prompt_name>/<N>/{gen/list.csv, vjs/scores.jsonl},
  <method>/eval/physical_aware/videophy/<N>/videophy_per_video.csv, …/videophy2/<N>/videophy2_per_video.csv,
  …/pgml_metrics/<N>/<--metrics_name>. record/<prompt_name>/generation.txt 가 --setting 과 다르면 멈춤. 통계·판정은 --cond_dir 와 같음.
쓰는 것 (<out_dir>, 기본 <cond>/eval/): B9_table.csv (arm 요약 줄 + (arm, ref, 지표) 짝 검정 줄), B9_table.json, B9_table.png, B9_pairs.csv.
짝 검정 = b5_compare.summarize_metric (부호 검정·Wilcoxon, 양쪽, 보정 없음), 움직임 보정 = b5_arms.motion_adjust
  (Δmetric = a + b·Δu_mag 회귀 절편 a 와 그 t 검정 p; 짝 < --min_reg_n 이면 |Δu_mag| < 중앙값 짝만의 부호 검정).
  움직임 보정은 대상 지표와 따로 u_mag 의 유효성 (양쪽 valid_frac ≥ --min_valid) 을 검사한다.
SA·PC 정의 (DEFINITION, 검정·요약·판정·shell 머리말 모두 같음): VideoPhy SA·PC 의 짝 검정과 판정은 video 별 원점수 (0–1) 의 짝 차이.
  arm 요약에는 원점수 평균 (videophy_SA_raw_mean·videophy_PC_raw_mean) 과 VideoREPA 표의 ≥0.5 비율 (videophy_SA·videophy_PC) 을 같이 적는다.
판정 (사용자 규칙 2026-11-17: B 가설은 SOTA baseline VideoREPA 를 정량으로 이겨야 함; base·baseline 대비만으로는 부족):
  arm 마다 (arm − --verdict_ref, 기본 videorepa) 예 = PC 원점수 짝 차이 평균 > 0 이고 오른 짝 > 내린 짝이고 부호 검정 p<0.05, SA 원점수 짝 차이 평균 ≥ 0,
  u_mag 보정 PC 효과 (회귀 절편; 짝 < min_reg_n 이면 판단 불가) > 0. 같은 (prompt_id, seed) 가 겹치거나 짝의 prompt 본문이 다르면 멈춤.
  판정 통계 (PC·SA 짝 차이, PC 보정) 는 모두 같은 짝 집합 = 두 arm 모두 PC·SA 가 유한한 짝 (교집합) 에서 구함.
  그 짝이 --min_pairs 보다 적거나 보정 효과가 식별 안 되면 (Δu_mag 분산 0 등, b5_arms.motion_adjust strict) 판단 불가 (결측을 0 으로 두지 않음).
  --verdict_ref arm 이 없으면 (arms 에 없음) 판단 불가.
  전체 판정 ("verdict") = 판정 arm (--proxy_arm + --verdict_arms 중 arms 에 있는 것; 기본 VJS loss 4 arm) 중 하나라도 예 → 예,
  예가 없고 판단 불가가 하나라도 있으면 → 판단 불가, 모두 아니오 → 아니오. arm 별 결과는 "verdict"["per_arm"] 와 "verdicts" (− verdict_ref 비교가 있는 arm 모두).
  같은 규칙의 − base·− baseline 결과 (2 차 줄) 는 "verdicts_vs"[ref]. arm 마다 − verdict_ref 의 VideoPhy-2 PC·SA, LPMC, PGML translation,
  CLIP temporal·text 짝 차이는 "secondary_vs_ref" (판정에 넣지 않음).
  arm 요약의 u_mag·LPMC·PGML 평균은 valid_frac ≥ --min_valid 인 video 만.
"best": arm 요약 기준 VideoPhy PC (원점수 평균, 높을수록) · PGML translation (평균, 낮을수록) 이 가장 좋은 arm, 그리고 base·verdict_ref 대비 짝 차이 기준
  (PC 짝 차이 평균 최대, PGML 짝 차이 평균 최소; 짝 n·부호 p 같이) — 기술 통계일 뿐 판정이 아님."""
import argparse
import csv
import json
import os
import statistics

from utils_local.jepa_reward.reward import read_scores
from utils_local.physical_aware.b2_compare import clean
from utils_local.physical_aware.b5_arms import motion_adjust
from utils_local.physical_aware.b5_compare import fin, summarize_metric, valid_ok
from utils_local.physical_aware.b5_metrics import read_done

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# (key, 이름, direction (None = jepa_sign), LPMC valid gate)
METRICS = [("videophy_sa", "VideoPhy SA (0–1)", 1, False), ("videophy_pc", "VideoPhy PC (0–1)", 1, False),
           ("videophy2_sa", "VideoPhy-2 SA (1–5)", 1, False), ("videophy2_pc", "VideoPhy-2 PC (1–5)", 1, False),
           ("jepa_score", "exact VJS", None, False), ("u_mag", "Motion magnitude", 0, True),
           ("lpmc_trans", "LPMC translation", -1, True), ("pgml_trans", "PGML translation", -1, True),
           ("clip_temp", "CLIP Temporal", 1, False), ("clip_text", "CLIP text score", 1, False)]


def _per_video(path, prefix):
    out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            for k in ("sa", "pc"):
                try:
                    out.setdefault(os.path.basename(r["video"]), {})[f"{prefix}_{k}"] = float(r[k])
                except (TypeError, ValueError):
                    pass
    return out


def arm_paths(cond, arm, arm_dirs=None, setting=None):
    """arm 의 읽을 자리 {rec, vp, vp2, met}. arm_dirs (arm → method 폴더) 가 있으면 새 workdir 규칙 (wd_layout), 없으면 옛 <cond>/{record,eval}/<arm>."""
    if arm_dirs:
        from utils_local.common import wd_layout as W
        from utils_local.physical_aware.b14_report import need_same_gen
        m = arm_dirs[arm]
        need_same_gen(m, setting, "b9_table")                  # 폴더 이름에 없는 seed·해상도·step 이 다른 결과를 섞지 않음
        return {"rec": W.record_dir(m, setting), "vp": W.eval_dir(m, "videophy", setting), "vp2": W.eval_dir(m, "videophy2", setting),
                "met": W.eval_dir(m, "pgml_metrics", setting)}
    rec, ev = os.path.join(cond, "record", arm), os.path.join(cond, "eval", arm)
    return {"rec": rec, "vp": ev, "vp2": ev, "met": ev}


def load_arm(cond, arm, metrics_name="metrics.jsonl", paths=None):
    """→ (rows: list.csv, vals: video basename → {지표})."""
    P = paths or arm_paths(cond, arm)
    rec = P["rec"]
    lp = os.path.join(rec, "gen", "list.csv")
    rows = list(csv.DictReader(open(lp))) if os.path.exists(lp) else []
    vals = {}
    for k, v in read_done(os.path.join(P["met"], metrics_name)).items():
        vals.setdefault(os.path.basename(k), {}).update(v)
    for k, s in read_scores(os.path.join(rec, "vjs", "scores.jsonl")).items():
        vals.setdefault(os.path.basename(k), {})["jepa_score"] = s
    for f, pre, d in (("videophy_per_video.csv", "videophy", P["vp"]), ("videophy2_per_video.csv", "videophy2", P["vp2"])):
        for k, v in _per_video(os.path.join(d, f), pre).items():
            vals.setdefault(k, {}).update(v)
    return rows, vals


def check_arm_conditions(cond, arms, metrics_name, paths=None):
    """arm 사이 생성 조건 (record/<arm>/gen/gen_conf.json, LoRA 말고) 과 측정 조건 (vjs·b5 지표 condition.json) 이 같은지 (Codex r2).
    파일이 일부 arm 에만 있거나 값이 다르면 멈춤 (모두 없으면 확인 생략: 옛 결과·시험)."""
    drop = {"lora_sha", "rank", "legacy_adopted", "clip_error"}
    P = paths or {a: arm_paths(cond, a) for a in arms}
    for name, rel in (("생성 gen_conf", lambda a: os.path.join(P[a]["rec"], "gen", "gen_conf.json")),
                      ("VJS condition", lambda a: os.path.join(P[a]["rec"], "vjs", "condition.json")),
                      ("b5 지표 condition", lambda a: os.path.join(P[a]["met"], os.path.dirname(metrics_name), "condition.json"))):
        ps = {a: rel(a) for a in arms}
        have = {a: p for a, p in ps.items() if os.path.exists(p)}
        if not have:
            continue
        if len(have) != len(ps):
            raise SystemExit(f"[b9_table] {name} 이 일부 arm 에만 있음: 없는 arm {sorted(set(ps) - set(have))}")
        js = {a: {k: v for k, v in json.load(open(p)).items() if k not in drop} for a, p in have.items()}
        a0 = arms[0]
        bad = [a for a in arms if js[a] != js[a0]]
        if bad:
            d = {k: (js[a0].get(k), js[bad[0]].get(k)) for k in set(js[a0]) | set(js[bad[0]]) if js[a0].get(k) != js[bad[0]].get(k)}
            raise SystemExit(f"[b9_table] {name} 이 arm 사이에 다름 ({a0} vs {bad[0]}): {d}")


def check_evaluator_fp(arms, paths):
    """arm 사이 평가기가 같은지: record 의 videophy*_fingerprint.json 의 ckpt (Codex r1). 모두 없으면 확인 생략 (옛 결과·시험), 일부만 있으면 멈춤.
    지문 판 (fp_version) 이 다르면 files hash 의 계산이 달라 경로만 비교."""
    for pre in ("videophy", "videophy2"):
        ps = {a: os.path.join(paths[a]["rec"], "videophy", f"{pre}_fingerprint.json") for a in arms}
        have = {a: p for a, p in ps.items() if os.path.exists(p)}
        if not have:
            continue
        if len(have) != len(ps):
            raise SystemExit(f"[b9_table] {pre} 평가기 지문이 일부 arm 에만 있음: 없는 arm {sorted(set(ps) - set(have))}")
        ck = {a: json.load(open(p)).get("ckpt") or {} for a, p in have.items()}
        a0 = arms[0]
        for a in arms:
            same_ver = ck[a].get("fp_version") == ck[a0].get("fp_version")
            if ck[a].get("path") != ck[a0].get("path") or (same_ver and ck[a].get("files") != ck[a0].get("files")):
                raise SystemExit(f"[b9_table] {pre} 평가기가 arm 사이에 다름 ({a0}: {ck[a0]} vs {a}: {ck[a]})")


def pairs_of(ref, arm):
    """두 arm 을 (prompt_id, seed) 로 짝 → b5_compare 꼴 [{prompt_id, seed, base: ref 값, lora: arm 값}]."""
    (rr, rv), (ar, av) = ref, arm
    key = lambda r: (r["prompt_id"], str(r["seed"]))
    for side in (rr, ar):                                    # 짝 키가 겹치면 n 이 부풀려짐 → 멈춤 (Codex r1)
        ks = [key(r) for r in side]
        if len(ks) != len(set(ks)):
            raise SystemExit(f"[b9_table] list.csv 에 같은 (prompt_id, seed) 가 둘 이상: {sorted({k for k in ks if ks.count(k) > 1})[:3]}")
    am = {key(r): r for r in ar}
    out = []
    for r in rr:
        k = key(r)
        if k in am:
            if r.get("prompt") is not None and am[k].get("prompt") is not None and r["prompt"] != am[k]["prompt"]:
                raise SystemExit(f"[b9_table] 짝 {k} 의 prompt 본문이 다름 (같은 prompt 전제가 깨짐)")
            out.append({"prompt_id": k[0], "seed": k[1], "base": rv.get(os.path.basename(r["video"]), {}),
                        "lora": av.get(os.path.basename(am[k]["video"]), {})})
    return out


DEFINITION = ("VideoPhy SA·PC: 짝 검정·판정 = video 별 원점수 (0–1) 의 짝 차이 (같은 prompt·seed, 부호 검정 양쪽); "
              "arm 요약 = 원점수 평균 (videophy_*_raw_mean) 과 ≥0.5 비율 (videophy_SA·videophy_PC, VideoREPA 표). "
              "u_mag 보정 = Δ원점수 ~ Δu_mag 회귀 절편 (u_mag 양쪽 valid_frac ≥ min_valid 인 짝만, 식별 불가면 없음). "
              "판정 = PC·SA 둘 다 유효한 공통 짝 (교집합) 에서. "
              "판정 기준 arm = --verdict_ref (기본 videorepa = SOTA baseline VideoREPA; B 가설은 VideoREPA 를 정량으로 이겨야 함, base·baseline 대비는 2 차 줄). "
              "전체 판정 = 판정 arm (기본 VJS loss: aprx_vjs_loss·vjs_rw·vjs_rw_contrastive·vjs_draft) 중 하나라도 − verdict_ref 에서 예면 예.")

VERDICT_ARMS = "aprx_vjs_loss,vjs_rw,vjs_rw_contrastive,vjs_draft"   # 전체 판정에 드는 VJS loss arm (기본)
SECONDARY = ("videophy2_pc", "videophy2_sa", "lpmc_trans", "pgml_trans", "clip_temp", "clip_text")   # − verdict_ref 2 차 줄 (판정 밖)


GATED = {k for k, _, _, g in METRICS if g}                 # u_mag·LPMC·PGML: valid_frac ≥ min_valid 인 video 만 (짝 검정과 같은 gate)


def arm_summary(rows, vals, min_valid=0.05):
    v = [vals.get(os.path.basename(r["video"]), {}) for r in rows]
    col = lambda k: [x[k] for x in v if fin(x.get(k)) and (k not in GATED or valid_ok(x, min_valid))]
    rate = lambda xs, t: sum(x >= t for x in xs) / len(xs) if xs else None
    mean = lambda xs: statistics.fmean(xs) if xs else None
    s1, p1, s2, p2 = col("videophy_sa"), col("videophy_pc"), col("videophy2_sa"), col("videophy2_pc")
    both = [x for x in v if fin(x.get("videophy2_sa")) and fin(x.get("videophy2_pc"))]
    return {"n_videos": len(rows),
            "videophy_SA": rate(s1, 0.5), "videophy_PC": rate(p1, 0.5), "videophy_SA_raw_mean": mean(s1), "videophy_PC_raw_mean": mean(p1),
            "videophy_n": len(p1),
            "videophy2_SA_mean": mean(s2), "videophy2_PC_mean": mean(p2), "videophy2_SA_ge4": rate(s2, 4), "videophy2_PC_ge4": rate(p2, 4),
            "videophy2_both_ge4": (sum(x["videophy2_sa"] >= 4 and x["videophy2_pc"] >= 4 for x in both) / len(both)) if both else None,
            "videophy2_n": len(p2), "vjs_mean": mean(col("jepa_score")), "u_mag_mean": mean(col("u_mag")),
            "lpmc_trans_mean": mean(col("lpmc_trans")), "pgml_trans_mean": mean(col("pgml_trans")),
            "clip_temp_mean": mean(col("clip_temp")), "clip_text_mean": mean(col("clip_text"))}


def compare(ref, arm, jepa_sign=1.0, min_valid=0.05, min_reg_n=6):
    pairs = pairs_of(ref, arm)
    out = {}
    for key, name, direction, gate in METRICS:
        dr = (1 if jepa_sign >= 0 else -1) if direction is None else direction
        s = summarize_metric(pairs, key, dr, gate, min_valid)
        s["name"] = name; s["adj"] = motion_adjust(pairs, key, gate, min_valid, min_reg_n, u_gate=True, strict=True)
        out[key] = s
    return len(pairs), out


def joint_stats(pairs, min_valid=0.05, min_reg_n=6):
    """판정용: 두 arm 모두 VideoPhy PC·SA 가 유한한 짝 (교집합) 만으로 PC·SA 짝 차이와 PC 보정."""
    ok = lambda d: fin(d.get("videophy_pc")) and fin(d.get("videophy_sa"))
    jp = [p for p in pairs if ok(p["base"]) and ok(p["lora"])]
    pc = summarize_metric(jp, "videophy_pc", 1, False, min_valid)
    sa = summarize_metric(jp, "videophy_sa", 1, False, min_valid)
    for x in (pc, sa):
        x.pop("diffs", None)
    return {"n": len(jp), "pc": pc, "sa": sa, "pc_adj": motion_adjust(jp, "videophy_pc", False, min_valid, min_reg_n, u_gate=True, strict=True)}


def verdict(res, proxy, ref="base", min_pairs=6, alpha=0.05):
    """미리 정한 판정 (DEFINITION). → {verdict: 예|아니오|판단 불가, reason, n_pc, n_sa, …}. 결측·부족은 판단 불가 (0 으로 두지 않음)."""
    c = [x for x in res["comparisons"] if x["arm"] == proxy and x["ref"] == ref]
    if not c:
        return {"arm": proxy, "ref": ref, "verdict": "판단 불가", "reason": f"{proxy} − {ref} 비교 없음 ({ref} 또는 {proxy} arm 이 없음)"}
    m = c[0]["metrics"]; j = c[0]["joint"]; pc, sa, adj = dict(j["pc"]), j["sa"], j["pc_adj"]
    if pc["n"] > 0 and pc["n_up"] + pc["n_down"] == 0 and not fin(pc["sign_p"]):   # 유효 짝이 모두 동률 → p = 1 (표본 없음과 구분; Codex r2)
        pc["sign_p"] = 1.0
    out = {"arm": proxy, "ref": ref, "n_pairs": c[0]["n_pairs"], "n_joint": j["n"], "n_pc": m["videophy_pc"]["n"], "n_sa": m["videophy_sa"]["n"],
           "min_pairs": min_pairs,
           "pc_mean_diff": pc["mean_diff"], "pc_n_up": pc["n_up"], "pc_n_down": pc["n_down"], "pc_sign_p": pc["sign_p"], "sa_mean_diff": sa["mean_diff"], "sa_sign_p": sa["sign_p"],
           "pc_adj_method": adj["method"], "pc_adj_n": adj["n"], "pc_adj_effect": adj["effect"], "pc_adj_p": adj["p"]}
    short = []
    if j["n"] < min_pairs:
        short.append(f"PC·SA 둘 다 유효한 공통 짝 {j['n']} < {min_pairs} (PC {m['videophy_pc']['n']}, SA {m['videophy_sa']['n']})")
    if not fin(pc["mean_diff"]) or not fin(pc["sign_p"]) or not fin(sa["mean_diff"]):
        short.append("PC·SA 짝 차이를 못 구함")
    if adj["method"] != "regression" or not fin(adj["effect"]):   # 회귀 보정만 인정 (짝 < min_reg_n 의 subset 근사는 판단 불가; Codex r1)
        short.append(f"u_mag 보정 PC 효과를 회귀로 못 구함 ({adj['method']}, n={adj['n']}: u_mag 유효 짝 < min_reg_n 또는 Δu_mag 로 식별 불가)")
    if short:
        out.update(verdict="판단 불가", reason="; ".join(short)); return out
    checks = {"pc_up": pc["mean_diff"] > 0 and pc["n_up"] > pc["n_down"], "pc_sig": pc["sign_p"] < alpha, "sa_not_down": sa["mean_diff"] >= 0, "pc_adj_up": adj["effect"] > 0}
    out.update(checks=checks, verdict="예" if all(checks.values()) else "아니오",
               reason="모두 만족" if all(checks.values()) else "못 미침: " + ", ".join(k for k, v in checks.items() if not v))
    return out


def best_arms(res, refs=("base",)):
    """기술 통계: 요약 평균과 ref (base·verdict_ref) 대비 짝 차이로 VideoPhy PC (높을수록)·PGML translation (낮을수록) 이 가장 좋은 arm."""
    def pick(vals, hi):
        v = {a: x for a, x in vals.items() if fin(x)}
        return (max if hi else min)(v, key=v.get) if v else None
    out = {"videophy_pc_raw_mean": pick({a: s["videophy_PC_raw_mean"] for a, s in res["arms"].items()}, True),
           "pgml_trans_mean": pick({a: s["pgml_trans_mean"] for a, s in res["arms"].items()}, False)}
    for ref in dict.fromkeys(refs):
        vb = {c["arm"]: c["metrics"] for c in res["comparisons"] if c["ref"] == ref}
        for key, hi in (("videophy_pc", True), ("pgml_trans", False)):
            a = pick({x: m[key]["mean_diff"] for x, m in vb.items()}, hi)
            out[f"{key}_vs_{ref}"] = None if a is None else {"arm": a, "mean_diff": vb[a][key]["mean_diff"], "n": vb[a][key]["n"],
                                                              "sign_p": vb[a][key]["sign_p"], "adj_effect": vb[a][key]["adj"]["effect"],
                                                              "adj_p": vb[a][key]["adj"]["p"]}
    return out


def secondary(res, arm, ref):
    """− ref 의 2 차 줄 (판정 밖): VideoPhy-2 PC·SA, LPMC, PGML translation, CLIP temporal·text 짝 차이."""
    c = [x for x in res["comparisons"] if x["arm"] == arm and x["ref"] == ref]
    if not c:
        return None
    return {k: {f: c[0]["metrics"][k][f] for f in ("name", "direction", "n", "mean_diff", "n_up", "n_down", "sign_p")}
            | {"adj_effect": c[0]["metrics"][k]["adj"]["effect"], "adj_p": c[0]["metrics"][k]["adj"]["p"]} for k in SECONDARY}


def overall_verdict(res, judged, ref, proxy, min_pairs):
    """전체 판정: judged arm 중 하나라도 (− ref) 예 → 예; 예가 없고 판단 불가가 있으면 (또는 judged 없음) 판단 불가; 모두 아니오 → 아니오.
    옛 읽는 쪽 (B9.sh·b12_table: verdict·reason·arm·n_joint·pc_* 등) 을 위해 대표 arm (첫 예 arm, 없으면 proxy, 없으면 첫 arm) 의 줄을 위에 펼침."""
    per = {a: verdict(res, a, ref, min_pairs) for a in judged}
    yes = [a for a, v in per.items() if v["verdict"] == "예"]
    if not per:
        return {"verdict": "판단 불가", "reason": f"판정 arm 없음 (--proxy_arm·--verdict_arms 가 --arms 에 없음)", "ref": ref,
                "judged_arms": [], "winning_arms": [], "per_arm": {}}
    rep = yes[0] if yes else (proxy if proxy in per else next(iter(per)))
    out = dict(per[rep])
    if yes:
        v, why = "예", f"{', '.join(yes)} 가 {ref} 를 이김"
    elif any(x["verdict"] == "판단 불가" for x in per.values()):
        v, why = "판단 불가", "예 arm 없음, 판단 불가 arm: " + ", ".join(f"{a} ({x['reason']})" for a, x in per.items() if x["verdict"] == "판단 불가")
    else:
        v, why = "아니오", f"모든 판정 arm 이 {ref} 를 못 이김: " + "; ".join(f"{a} ({x['reason']})" for a, x in per.items())
    out.update(verdict=v, reason=why, ref=ref, judged_arms=list(per), winning_arms=yes,
               per_arm={a: {"verdict": x["verdict"], "reason": x["reason"]} for a, x in per.items()})
    return out


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    comps = [(c["arm"], c["ref"]) for c in res["comparisons"]]
    fig, axs = plt.subplots(2, 5, figsize=(max(17, 1.1 * len(comps) + 6), 6.8), squeeze=False)
    for ax, (key, name, *_ ) in zip(axs.flat, METRICS):
        ys, labels, cols = [], [], []
        for c in res["comparisons"]:
            m = c["metrics"][key]
            ys.append(m["mean_diff"] if fin(m["mean_diff"]) else 0.0)
            p = m["sign_p"]; ap = m["adj"]["p"]
            labels.append(f"{c['arm']}−{c['ref']}\np={p:.2g}" + (f" adj {ap:.2g}" if fin(ap) else "") if fin(p) else f"{c['arm']}−{c['ref']}\nn/a")
            cols.append({"base": "#2850c8", "baseline": "#e08a1e"}.get(c["ref"], "#2a9d55"))
        ax.bar(range(len(ys)), ys, color=cols); ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(ys))); ax.set_xticklabels(labels, rotation=90, fontsize=6); ax.tick_params(labelsize=6)
        ax.set_title(name + " (arm − ref, mean)", fontsize=8)
    fig.suptitle("B9: LoRA loss comparison — paired mean differences (green: vs VideoREPA / verdict ref, blue: vs base LoRA, orange: vs baseline); sign p, u_mag-adjusted p", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond_dir", default="", help="옛 B9 cond 폴더 (record/<arm>, eval/<arm>); 새 규칙은 --arm_dir·--setting")
    ap.add_argument("--arm_dir", action="append", default=[], help="<arm>=<method 폴더> (새 workdir 규칙, arm 마다; --setting 과 같이)")
    ap.add_argument("--setting", default="", help="평가 설정 이름 (wd_layout.setting; --arm_dir 와 같이)")
    ap.add_argument("--arms", required=True, help="쉼표 목록")
    ap.add_argument("--refs", default="videorepa,base,baseline", help="기준 arm (쉼표). --verdict_ref 가 arms 에 있는데 빠졌으면 맨 앞에 더함")
    ap.add_argument("--out_dir", default="", help="없으면 <cond_dir>/eval")
    ap.add_argument("--jepa_sign", type=float, default=1.0); ap.add_argument("--min_valid", type=float, default=0.05)
    ap.add_argument("--min_reg_n", type=int, default=6)
    ap.add_argument("--metrics_name", default="metrics.jsonl", help="eval/<arm>/ 아래 b5_metrics 출력 이름 (CLIP model 별)")
    ap.add_argument("--proxy_arm", default="aprx_vjs_loss", help="판정 arm (옛 인자; --verdict_arms 앞에 더함, 대표 줄)")
    ap.add_argument("--verdict_arms", default=VERDICT_ARMS, help="전체 판정 arm (쉼표; arms 에 있는 것만): 하나라도 − verdict_ref 에서 예면 예")
    ap.add_argument("--verdict_ref", default="videorepa", help="판정 기준 arm (사용자 규칙: SOTA baseline VideoREPA)")
    ap.add_argument("--min_pairs", type=int, default=6)
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(",") if x]
    if len(arms) != len(set(arms)):
        raise SystemExit(f"[b9_table] --arms 에 같은 arm 이 둘 이상: {a.arms}")
    refs = list(dict.fromkeys(x for x in a.refs.split(",") if x in arms))
    if a.verdict_ref in arms and a.verdict_ref not in refs:     # 옛 호출 (--refs base,baseline) 도 판정 기준 비교를 만들게
        refs.insert(0, a.verdict_ref)
    judged = [x for x in dict.fromkeys([a.proxy_arm] + a.verdict_arms.split(",")) if x and x in arms and x != a.verdict_ref]
    arm_dirs = None
    if a.arm_dir:
        if a.cond_dir or not a.setting or not a.out_dir:
            raise SystemExit("[b9_table] --arm_dir 는 --setting·--out_dir 와 같이, --cond_dir 없이")
        arm_dirs = {}
        for x in a.arm_dir:
            k, sep, v = x.partition("=")
            if not sep or not k or not v or k in arm_dirs:
                raise SystemExit(f"[b9_table] --arm_dir 는 <arm>=<method 폴더> 꼴, arm 마다 한 번: {x}")
            arm_dirs[k] = v
        miss = [x for x in arms if x not in arm_dirs]
        if miss:
            raise SystemExit(f"[b9_table] --arm_dir 가 없는 arm: {miss}")
    elif not a.cond_dir:
        raise SystemExit("[b9_table] --cond_dir 또는 --arm_dir (+ --setting) 가 필요")
    paths = {arm: arm_paths(a.cond_dir, arm, arm_dirs, a.setting) for arm in arms}
    check_arm_conditions(a.cond_dir, arms, a.metrics_name, paths)
    check_evaluator_fp(arms, paths)
    data = {arm: load_arm(a.cond_dir, arm, a.metrics_name, paths[arm]) for arm in arms}
    res = {"arms": {arm: arm_summary(*data[arm], a.min_valid) for arm in arms}, "refs": refs, "comparisons": [], "jepa_sign": a.jepa_sign,
           "definition": DEFINITION, "metrics_name": a.metrics_name, "setting": a.setting or None,
           "arm_dirs": {k: os.path.relpath(v, ROOT_DIR) if os.path.isabs(v) else v for k, v in (arm_dirs or {}).items()} or None,
           "note": "짝 = 같은 prompt·seed. 부호 검정·Wilcoxon 양쪽, 다중 비교 보정 없음. adj = Δmetric ~ Δu_mag 회귀 절편 (짝 적으면 subset)."}
    prow = []
    for ref in refs:
        for arm in arms:
            need = ref == a.verdict_ref and arm in judged                  # 판정 짝 (판정 arm − verdict_ref) 은 refs 순서와 무관하게 늘 만듦 (Codex r1)
            if arm == ref or (not need and arm in refs and refs.index(arm) > refs.index(ref)):   # 기준끼리는 한 방향만 (base − baseline)
                continue
            n, mt = compare(data[ref], data[arm], a.jepa_sign, a.min_valid, a.min_reg_n)
            res["comparisons"].append({"arm": arm, "ref": ref, "n_pairs": n, "metrics": mt,
                                       "joint": joint_stats(pairs_of(data[ref], data[arm]), a.min_valid, a.min_reg_n),
                                       "sign_p_lt_0.05": [s["name"] for s in mt.values() if fin(s["sign_p"]) and s["sign_p"] < 0.05],
                                       "adj_p_lt_0.05": [s["name"] for s in mt.values() if fin(s["adj"]["p"]) and s["adj"]["p"] < 0.05]})
            for p in pairs_of(data[ref], data[arm]):
                row = {"arm": arm, "ref": ref, "prompt_id": p["prompt_id"], "seed": p["seed"]}
                for k, *_ in METRICS:
                    xb, xl = p["base"].get(k), p["lora"].get(k)
                    row[f"{k}_diff"] = (xl - xb) if fin(xb) and fin(xl) else None
                prow.append(row)
    out = a.out_dir or os.path.join(a.cond_dir, "eval")
    os.makedirs(out, exist_ok=True)
    f6 = lambda x: "" if x is None else (f"{x:.6g}" if isinstance(x, float) else x)
    with open(os.path.join(out, "B9_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        sk = list(next(iter(res["arms"].values())))
        w.writerow(["kind", "arm"] + sk)
        for arm, s in res["arms"].items():
            w.writerow(["arm", arm] + [f6(s[k]) for k in sk])
        w.writerow([])
        cols = ["kind", "arm", "ref", "metric", "key", "direction", "n", "mean_ref", "mean_arm", "mean_diff", "n_up", "n_down", "sign_p", "wilcoxon_p",
                "adj_method", "adj_n", "adj_effect", "adj_p"]
        w.writerow(cols)
        for c in res["comparisons"]:
            for k, s in c["metrics"].items():
                w.writerow(["pair", c["arm"], c["ref"], s["name"], k, f6(s["direction"]), s["n"], f6(s["mean_base"]), f6(s["mean_lora"]),
                            f6(s["mean_diff"]), s["n_up"], s["n_down"], f6(s["sign_p"]), f6(s["wilcoxon_p"]),
                            s["adj"]["method"], s["adj"]["n"], f6(s["adj"]["effect"]), f6(s["adj"]["p"])])
    with open(os.path.join(out, "B9_pairs.csv"), "w", newline="") as f:
        cols = list(prow[0]) if prow else ["arm", "ref"]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in prow:
            w.writerow({k: f6(v) for k, v in r.items()})
    for c in res["comparisons"]:
        for s in c["metrics"].values():
            s.pop("diffs", None)
    vr = a.verdict_ref
    res["verdict_ref"] = vr
    res["verdict"] = overall_verdict(res, judged, vr, a.proxy_arm, a.min_pairs)
    res["verdicts_vs"] = {ref: {arm: verdict(res, arm, ref, a.min_pairs) for arm in arms
                                if arm != ref and any(c["arm"] == arm and c["ref"] == ref for c in res["comparisons"])}
                          for ref in dict.fromkeys([vr] + refs)}
    res["verdicts"] = res["verdicts_vs"][vr]                  # − verdict_ref (판정 기준); 그 비교가 있는 arm 만
    res["secondary_vs_ref"] = {arm: secondary(res, arm, vr) for arm in res["verdicts"]}
    res["best"] = best_arms(res, ("base", vr))
    res["verdict"]["rule"] = (f"arm 마다 예 = arm − {vr}: VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝, 부호 검정 p<0.05, SA 원점수 짝 차이 평균 ≥ 0, "
                              f"u_mag 회귀 보정 PC 효과 > 0; 통계는 PC·SA 둘 다 유효한 공통 짝에서, 그 짝 < {a.min_pairs} 이거나 보정 불가면 판단 불가. "
                              f"전체 = 판정 arm {judged} 중 하나라도 예면 예 (예 없고 판단 불가 있으면 판단 불가, 모두 아니오면 아니오). "
                              f"사용자 규칙 (2026-11-17): B 가설은 SOTA baseline VideoREPA 를 이겨야 함; − base·− baseline 은 2 차 줄 (verdicts_vs)")
    res = clean(res)
    json.dump(res, open(os.path.join(out, "B9_table.json"), "w"), ensure_ascii=False, indent=1, allow_nan=False)
    try:
        plot(res, os.path.join(out, "B9_table.png"))
    except Exception as e:                    # 그림 실패는 표와 무관; 옛 그림은 새 표와 어긋나므로 지움 (Codex r1)
        print(f"[b9_table] 그림 건너뜀: {e}")
        if os.path.exists(os.path.join(out, "B9_table.png")):
            os.remove(os.path.join(out, "B9_table.png")); print("[b9_table] 옛 B9_table.png 를 지움 (이번 표와 다름)")
    for arm, s in res["arms"].items():
        print(f"[b9_table] {arm:<14} n {s['n_videos']}  VideoPhy SA {s['videophy_SA']} PC {s['videophy_PC']}  VideoPhy-2 SA {s['videophy2_SA_mean']} "
              f"PC {s['videophy2_PC_mean']}  VJS {s['vjs_mean']}  u_mag {s['u_mag_mean']}  PGML {s['pgml_trans_mean']}")
    for ref, vs in res["verdicts_vs"].items():
        for arm, v in vs.items():
            print(f"[b9_table] {arm} − {ref}{' (판정)' if ref == vr else ''}: {v['verdict']} ({v['reason']})")
    for arm, sv in res["secondary_vs_ref"].items():
        if sv:
            print(f"[b9_table] {arm} − {vr} 2 차: " + "  ".join(f"{k} Δ{x['mean_diff']} (n {x['n']}, p {x['sign_p']})" for k, x in sv.items()))
    print(f"[b9_table] best: {json.dumps(res['best'], ensure_ascii=False)}")
    print(f"[b9_table] 판정 (− {vr}, 판정 arm {judged}) {res['verdict']['verdict']}: {res['verdict']['reason']}")
    print(f"[b9_table] -> {out}/B9_table.{{csv,json,png}}, B9_pairs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
