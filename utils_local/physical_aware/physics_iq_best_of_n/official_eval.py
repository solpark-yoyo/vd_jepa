"""Physics-IQ best-of-N: 후보 영상 전부의 공식 Physics-IQ (original) 지표. CPU.

  python -m utils_local.physical_aware.physics_iq_best_of_n.official_eval --scenes <scenes.csv> --exp <exp> --n_cand 8 --num_workers 4

부르는 공식 함수 (baselines/physics-IQ-benchmark/physiq, 고치지 않음):
  binary_mask_generator.generate_mask (생성 영상 mask; 임시 폴더) → calculate_and_write_metrics_to_csv._build_view_paths · process_view (영상 하나 = scenario × 시점).
  실제 영상 = split-videos/testing/<fps>FPS (take-1·2), 실제 mask = video-masks/real/<fps>FPS (bucket 의 것; 없으면 만들지 않고 멈춤).
영상별 값 (열): sp·wsp = spatial / weighted spatial IoU (v1 = take-1 과), st·mse = frame 값의 평균 (공식 csv 처럼 frame 값을 소수 4 자리로 반올림한 뒤),
  var_* = take-1 대 take-2 의 같은 값 (physical variance; 실제 영상만의 값이라 후보끼리 같음).
영상 하나의 점수 piq_raw = 100·[((st/var_st)+(sp/var_sp)+(wsp/var_wsp))/3 − (mse − var_mse)] = 공식 original 합산 식 (calculate_iq_score) 을 영상 하나에 적용.
  공식 정의는 198 개 평균들의 비이며 영상별 점수는 공식에 없음. 자르지 않은 값을 씀 (GeoPhys 공개 후보 점수표도 −1.2–171.3 으로 100 을 넘음). Oracle·Spearman 은 이것으로.
이어 하기: 영상마다 지문 fp = 영상 · 실제 영상·mask 4 개의 sha256 + 공식 code 3 파일 sha256 + fps·EVAL_VER·cv2·numpy 판. 하나라도 다르면 다시 잼.
출력: eval/raw.jsonl (영상마다 한 줄, frame 값 포함), eval/candidate_scores.csv (열 fp = raw 의 지문)
"""
import argparse
import concurrent.futures
import contextlib
import hashlib
import io
import json
import multiprocessing
import os
import sys
import tempfile

import numpy as np

from utils_local.common import shard as SH
from utils_local.physical_aware.physics_iq_best_of_n import gen as GEN
from utils_local.physical_aware.physics_iq_best_of_n import scenes as SC

EVAL_VER = 1                                  # 이 파일의 계산이 바뀌면 올림
METRICS = ("sp", "st", "wsp", "mse")
VALS = METRICS + tuple("var_" + m for m in METRICS)
KEYS = {"sp": "spatial_iou_v1", "st": "spatiotemporal_iou_v1", "wsp": "weighted_spatial_iou_v1", "mse": "v1_mse",
        "var_sp": "variance_spatial", "var_st": "variance_spatiotemporal_iou", "var_wsp": "variance_weighted_spatial", "var_mse": "variance_mse"}   # 공식 이름
LISTS = ("st", "mse", "var_st", "var_mse")
CSV_COLS = ("video", "gen_name", "id", "k", "view", "category", "scenario") + VALS + ("piq_raw", "fp")


def official():
    if SC.BENCH not in sys.path:
        sys.path.insert(0, SC.BENCH)
    from physiq import binary_mask_generator as M
    from physiq import calculate_and_write_metrics_to_csv as C
    from physiq import calculate_iq_score as S
    return M, C, S


def piq(d):
    """공식 original 식 (100 배, 자르지 않음). d[...] 는 스칼라 또는 같은 모양 배열."""
    return 100 * ((d["st"] / d["var_st"] + d["sp"] / d["var_sp"] + d["wsp"] / d["var_wsp"]) / 3 - (d["mse"] - d["var_mse"]))


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def real_dirs(data_root, fps):
    return os.path.join(data_root, "split-videos", "testing", f"{fps}FPS"), os.path.join(data_root, "video-masks", "real", f"{fps}FPS")


def view_paths(s, cand_dir, mask_dir, data_root, fps):
    _, C, _ = official()
    return C._build_view_paths(s["scenario"], s["view"], s["id"], s["id_take2"], fps, real_dirs(data_root, fps)[0], cand_dir, real_dirs(data_root, fps)[1], mask_dir)


def code_fp(fps):
    import cv2
    M, C, S = official()
    return [EVAL_VER, fps, cv2.__version__, np.__version__] + [sha(m.__file__) for m in (M, C, S)]


def scene_fp(s, data_root, fps, code):
    vp = view_paths(s, "", "", data_root, fps)
    return hashlib.sha256(json.dumps([code, s["id"], s["id_take2"], s["view"], s["scenario"]] + [sha(p) for p in (vp.real_v1, vp.real_v2, vp.mask_v1, vp.mask_v2)]).encode()).hexdigest()


def item_fp(sfp, video_sha):
    return hashlib.sha256(f"{sfp}|{video_sha}".encode()).hexdigest()


def eval_one(job):
    """(영상 하나) 공식 mask → 공식 지표. 반환: {공식 이름: 값 (list 또는 float)}"""
    s, video, cand, data_root, fps, sfp = job
    import cv2
    cv2.setNumThreads(1)
    M, C, _ = official(); p = os.path.join(cand, video); h = sha(p)
    with tempfile.TemporaryDirectory(prefix="piq_") as td, contextlib.redirect_stdout(io.StringIO()) as out:
        M.generate_mask(p, os.path.join(td, s["gen_name"]), is_real=False)
        vp = view_paths(s, os.path.dirname(p), td, data_root, fps)
        if not os.path.isfile(vp.mask_generated):
            raise RuntimeError(f"{video}: 공식 mask 가 안 만들어짐: {out.getvalue()[-300:]}")
        m = C.process_view(vp, s["view"], 0, fps * 5, fps * 5)
    if m is None:
        raise RuntimeError(f"{video}: 공식 process_view 가 None (실제 영상이 비었음)")
    val = {k: (lambda x: [float(v) for v in x] if isinstance(x, list) else float(x))(m[f"{o}_{s['view']}"]) for k, o in KEYS.items()}
    if sha(p) != h:
        raise RuntimeError(f"{video}: 재는 동안 영상이 바뀜")
    return {"id": video, "sha": h, "fp": item_fp(sfp, h), "val": val, "n_frames": len(val["st"])}


def summarize(val):
    """frame list → 평균 (공식 parse_list_of_floats 의 4 자리 반올림 뒤), 스칼라는 그대로 + piq_raw."""
    _, _, S = official()
    d = {k: (float(np.mean(S.parse_list_of_floats(val[k]))) if k in LISTS else float(val[k])) for k in VALS}
    with np.errstate(divide="ignore", invalid="ignore"):
        d["piq_raw"] = float(piq({k: np.float64(v) for k, v in d.items()}))
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True); ap.add_argument("--exp", required=True); ap.add_argument("--data_root", default=os.path.join(SC.ROOT, "datasets", "PhysicsIQ"))
    ap.add_argument("--n_cand", type=int, default=16); ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--num_workers", type=int, default=4, help="공식 주의: process 하나가 최대 약 9 GB RAM")
    SC.add_out_args(ap)
    a = ap.parse_args(argv); SC.check_out(a, a.exp)
    sc = SC.read_csv(a.scenes); cand, ev = os.path.join(a.exp, "results", "cand"), os.path.join(a.exp, "eval"); raw = os.path.join(ev, "raw.jsonl")
    jobs = [(s, GEN.cand_video(s["gen_name"], k), k) for s in sc for k in range(a.n_cand)]
    need = [os.path.join(cand, v) for _, v, _ in jobs]
    for s in sc:
        vp = view_paths(s, cand, cand, a.data_root, a.fps); need += [vp.real_v1, vp.real_v2, vp.mask_v1, vp.mask_v2]
    miss = [p for p in need if not os.path.isfile(p)]
    if miss:
        print(f"[eval] 입력 없음 {len(miss)} 개 (예 {miss[0]}) → gen·data 다운로드가 끝난 뒤 다시", file=sys.stderr, flush=True); return 3
    os.makedirs(ev, exist_ok=True)
    have = {r["id"]: r for r in SH.read_jsonl(raw) if SH.all_finite(r) and "val" in r}
    code = code_fp(a.fps); sfp = {s["gen_name"]: scene_fp(s, a.data_root, a.fps, code) for s in sc}
    have = {v: have[v] for s, v, _ in jobs if v in have and have[v].get("fp") == item_fp(sfp[s["gen_name"]], sha(os.path.join(cand, v)))}
    todo = [(s, v, cand, a.data_root, a.fps, sfp[s["gen_name"]]) for s, v, _ in jobs if v not in have]; bad = []
    with SH.progress(len(jobs), len(jobs) - len(todo), "official_eval", "video") as bar, open(raw, "a", encoding="utf-8") as f:
        with concurrent.futures.ProcessPoolExecutor(max(1, a.num_workers), mp_context=multiprocessing.get_context("spawn")) as ex:
            futs = {ex.submit(eval_one, j): j[1] for j in todo}
            for fu in concurrent.futures.as_completed(futs):
                try:
                    r = fu.result()
                except Exception as e:
                    bad.append(futs[fu]); print(f"[eval] 실패 {futs[fu]}: {e!r}", flush=True); continue
                f.write("\n" + json.dumps(r) + "\n"); f.flush(); have[r["id"]] = r; bar.update(1)
    if bad:
        print(f"[eval] 실패 {len(bad)} 개 → 같은 명령으로 이어서", flush=True); return 1
    rows = [dict({c: s[c] for c in ("gen_name", "id", "view", "category", "scenario")}, video=v, k=k, fp=have[v]["fp"], **summarize(have[v]["val"])) for s, v, k in jobs]
    SC.atomic_csv(os.path.join(ev, "candidate_scores.csv"), CSV_COLS, rows)
    nf = sum(not np.isfinite(r["piq_raw"]) for r in rows)
    print(f"[Done] official_eval {len(rows)} 영상 → {ev}/candidate_scores.csv" + (f" (piq_raw 가 유한하지 않은 영상 {nf}: 실제 영상의 variance IoU 가 0)" if nf else ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
