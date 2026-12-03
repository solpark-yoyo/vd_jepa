"""leading singular value 로 자른 truncated VJS 가 full VJS 보다 물리 타당성과 더 맞는가 (261201 meeting TODO "[vd_jepa: main] leading sgv").

주장 (미리 정함): top-k (k = 1,2,4,8,16) truncated VJS 가 full VJS 보다 물리 타당성 (VideoPhy PC · IntPhys 2 정답 label) 과 더 강하게 맞는다.
CPU 만. GPU 측정 (jepa_score.measure --save_sv 1 · VideoPhy) 은 앞 단계 (leading_sgv_body.sh 등) 가 끝낸 것을 읽음.

  python -m utils_local.physical_aware.truncated_vjs motion --list <list.csv> --videos_dir <clips> --out <record>/<db>/motion.jsonl [--batch_size 8]
  python -m utils_local.physical_aware.truncated_vjs db     --name <db> --scores_dir <measure out> --videophy <videophy_per_video.csv> --out_dir <eval>/<db>
         [--list <list.csv (video[,label,scene])>] [--wmreward <scores.jsonl>] [--motion <jsonl>] [--ks 1,2,4,8,16] [--n_boot 10000] [--seed 0]
  python -m utils_local.physical_aware.truncated_vjs table  --db_dirs <eval>/<db> … --select_db openvid --out_dir <results>

점수 (방향은 기존 규칙 그대로: VJS 클수록 타당 — b21_corr.DEFINITION; WMReward reward = −surprise — b21_corr.read_wmreward):
  Full = measure 의 score (= Σ log max(σ, 1e-6), 모든 σ; 저장한 sv 로 다시 계산해 맞는지 대조), Top-k = 공유 함수 jepa_score.sv_trunc.truncated_vjs.
비교 A (연속 기준, DB 마다): Spearman ρ(점수, PC).
  핵심 검정 Δρ_k = ρ(Top-k, PC) − ρ(Full, PC):
   · paired bootstrap (영상 단위; list 에 scene 열이 있으면 장면 단위 cluster bootstrap) B = --n_boot, seed 고정, 95 % percentile CI
     (Efron & Tibshirani 1993).
   · 주 검정 p_boot0: 같은 bootstrap 분포를 관측값만큼 옮긴 H0 (Δρ = 0) 분포에서 단측 p = (1 + #{Δρ* − Δρ̂ ≥ Δρ̂}) / (B + 1)
     (Hall & Wilson 1991, Biometrics 47:757; 두 상관의 차 자체를 검정, 장면 cluster 반영). 독립 단위 < 10 이면 없음 (Codex sv r3·r4).
   · 변수 하나 (PC) 를 공유하는 두 상관 비교: Williams 의 t (Williams 1959, JRSS-B 21:396; Steiger 1980, Psychol. Bull. 87:245 의 식 (7) T2),
     순위로 바꾼 값에 적용 (Spearman), df = n − 3, 단측 (Top-k > Full). 독립 영상을 가정 → cluster 가 있으면 참고값.
   · k 5 개는 Holm (Holm 1979, Scand. J. Stat. 6:65) 보정 (p_boot0 · Williams 각각).
비교 B (정답 label 기준; list 에 label·scene 이 있고 장면마다 Possible·Impossible 짝이 있을 때 = sgv_order pick --pairs 1):
   · 짝 정답률 = 짝 안에서 Possible 점수 > Impossible 점수 비율 (동점 0.5), 우연 (0.5) 대비 sign test (단측).
   · Top-k 대 Full: 짝 점수 (1 · 동점 0.5 · 0) 차 d 의 짝지은 부호 뒤집기 순열 검정 (Fisher–Pitman, 통계량 Σd; 동점이 없으면 McNemar exact
     (McNemar 1947) 와 같음 — 동점이 있어 McNemar 를 일반화; Codex sv r5·r6), 단측·양측, k 5 개 Holm.
   · AUROC (Possible = 1, 영상 전부) 차이: DeLong 검정 (DeLong, DeLong & Clarke-Pearson 1988, Biometrics 44:837) 을 같은 장면 묶음에 맞춘
     Obuchowski (1997, Biometrics 53:567) cluster 분산으로 (auc_test 열), 단측·양측, Holm. 장면 cluster bootstrap ΔAUROC 95 % CI 도 같이.
   · 같은 장면 영상이 묶인 DB 에서 영상 독립을 가정한 p (rho_p · Williams · partial) 는 참고값 (indep_p_reference_only = 1);
     ρ > 0 은 같은 방식의 장면 cluster bootstrap p (p_rho_boot0) 로.
why 분석:
   (1) 상위 k 에너지 비율 E_k = Σ_{i≤k} σ² / Σ σ² 와 PC 의 Spearman ρ
   (2) WMReward (있는 DB 만): ρ(Top-k, WMReward) · ρ(Full, WMReward), 그리고 WMReward 자체를 점수 행으로 (ρ(WM, PC), 짝 정답률, AUROC)
   (3) "확률 높음 ≠ 물리" 대조: 움직임 크기 m 을 통제한 partial Spearman ρ(점수, PC | m) (순위 Pearson 의 1 차 partial, df n − 3),
       ρ(점수, m) 도. m = --motion jsonl (b5_metrics 의 u_mag (valid_frac ≥ 0.05 일 때) 또는 이 파일 motion 단계의 motion = 이웃 frame 평균 절대 밝기 차).
선택 편향 방지 (table): 가장 좋은 k (Δρ 최대) 를 --select_db (기본 openvid) 에서만 고르고, 그 k 하나로 다른 DB 를 보정 없이 검정 (sel_*) +
   모든 k Holm (holm_*) 둘 다 표에 남김.
출력 (tmp → rename; 매번 입력에서 다시 계산, 같은 입력·설정이면 건너뜀 = conf.json):
  <out_dir>/truncvjs_videos.csv (영상별 값), truncvjs_rows.csv (점수 행 × 지표), truncvjs_metrics.json (전부 + 정의), conf.json
  table: <out_dir>/truncated_vjs_beats_full_vjs.{csv,json} (DB × 점수 행)
값이 빠진 영상 (score·sv·PC) 이 있으면 쓰지 않고 exit 3, Full 이 sv 로 다시 계산한 값과 다르면 exit 3.
"""
import argparse
import csv
import hashlib
import re
import json
import math
import os
import sys

import numpy as np
from scipy import stats

from utils_local.common.progress import pbar
from utils_local.jepa_score import sv_trunc as SV

DEFINITION = ("VJS 클수록 타당 (b21_corr), WMReward reward = −surprise; Top-k = 내림차순 σ 앞 k 개의 Σ log max(σ,1e-6) (jepa_score.sv_trunc); "
              "비교 A = Spearman ρ(점수, PC), Δρ_k paired (cluster) bootstrap CI + centered bootstrap 단측 p (Hall & Wilson 1991) + Williams t (순위, df n−3), k 전부 Holm; "
              "비교 B (짝 설계일 때만) = 짝 정답률 (동점 0.5) + 짝 부호 뒤집기 순열 (Fisher–Pitman; 동점 없으면 McNemar exact) + ΔAUROC z 검정 (장면 묶음이면 Obuchowski 1997 cluster 분산, 아니면 DeLong 1988) + 장면 cluster bootstrap CI, k 전부 Holm; "
              "선택 = select_db 에서 Δρ 최대 k")
MIN_VALID = 0.05   # b5_metrics u_mag 의 valid_frac gate (b12_pairs.MIN_VALID 와 같음)


# ---------------------------------------------------------------- 입출력
def stem(p):
    return os.path.splitext(os.path.basename(str(p)))[0]


_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _out_ok(path):
    """결과는 <ROOT>/workdir 아래에만 (Codex batch r15·r17: 직접 실행으로 밖에 쓰거나 지우지 않게; 우회 env 없음)."""
    rp = os.path.realpath(path)
    if not rp.startswith(os.path.join(_ROOT, "workdir") + os.sep):
        raise SystemExit(f"[tvjs] 결과 자리가 workdir 밖: {path} → 멈춤")


def _atomic(path, write):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        write(f)
    os.replace(tmp, path)


def _write_csv(path, rows, cols):
    _atomic(path, lambda f: (csv.writer(f).writerow(cols), csv.writer(f).writerows([[_cell(r.get(c)) for c in cols] for r in rows])))


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if not math.isfinite(v) else repr(v)
    return v


def _fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _sha_file(path, bs=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def _sha_inputs(d, vids):
    """재개 지문 (Codex sv r5): scores*.jsonl 내용 + 쓰는 영상의 sv 파일 내용 sha (크기·시각이 아니라 내용)."""
    h = hashlib.sha256()
    for fn in sorted(os.listdir(d)):
        if fn.startswith("scores") and fn.endswith(".jsonl"):
            h.update(f"{fn}:{_sha_file(os.path.join(d, fn))}\n".encode())
    for v in vids:
        h.update(f"{v}:{_sha_file(SV.sv_file(d, v))}\n".encode())
    last = SV.measure_last_rows(d)   # 실제로 고른 줄 (파일 시각 순서가 바뀌면 다른 줄이 됨; Codex batch r19)
    h.update(json.dumps({v: last.get(v) for v in vids}, sort_keys=True, default=str).encode())
    return h.hexdigest()


def read_windows(d):
    """measure 행 (SV.measure_last_rows: measure 와 같은 마지막 줄, 유한 score) → {id: (lo, hi, fps, vjs_short) 또는 None}.
    transform ≠ none 이면 원본 순서 구간 영상과 다른 입력 → 빠짐 (Codex batch r16·r18)."""
    last = {k: r for k, r in SV.measure_last_rows(d).items() if SV.finite_score(r) and (r.get("transform") or "none") == "none"}
    return {k: ((int(min(r["frames"])), int(max(r["frames"])), float(r["native_fps"]),
                 int(bool(r.get("short")) or (r.get("eof_filled") or 0) > 0)) if r.get("frames") and r.get("native_fps") else None)
            for k, r in last.items()}   # 넷째 = VJS 측정의 short·eof_filled (끝 frame 되풀이) → 짧은 구간과 같이 다룸 (Codex batch r12)

def read_scores(d):
    """measure scores*.jsonl → {id: score}: measure 의 이어 하기와 같은 마지막 줄 (수정 시각 순) 의 유한 score 만 (Codex batch r18)."""
    return {k: float(r["score"]) for k, r in SV.measure_last_rows(d).items() if SV.finite_score(r)}

COLLIDE = {}   # 파일 → 서로 다른 원래 이름이 같은 stem 으로 겹친 stem 집합 (Codex r5: 덮어써 잘못 결합하지 않게)


def _note(path, seen, k, full):
    if seen.setdefault(k, full) != full:
        COLLIDE.setdefault(path, set()).add(k)


def read_pc(path):
    out, seen = {}, {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        try:
            v = float(r["pc"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(v):
            k = stem(r["video"])
            if k in out and out[k] != v:   # 같은 영상의 PC 가 둘 → 행 순서에 따라 달라짐 → 멈춤 표시 (Codex batch r14)
                COLLIDE.setdefault(path, set()).add(k)
            _note(path, seen, k, r["video"]); out[k] = v
    return out


def read_vp_record(path):
    """VideoPhy 공식 출력 (record/videophy_pc.csv: videopath, caption, score) → {절대 경로: score} (마지막 유한 값)."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) > 2 and r[0] != "videopath":
                try:
                    x = float(r[2])
                except ValueError:
                    continue
                if math.isfinite(x) and 0.0 <= x <= 1.0:   # VideoPhy 집계와 같은 유효 범위 (Codex batch r19)
                    out[os.path.realpath(r[0])] = x
    return out


def wm_file_fp(path, chunk=1 << 20):
    """wmreward_bon 이 scores.jsonl 의 video_fp 로 적는 지문 (= utils_local.jepa_reward.wan.file_fp: 크기 + 앞·뒤 chunk sha256 앞 16; torch import 를 피해 같은 계산을 여기에)."""
    if not os.path.isfile(path):
        return None
    n = os.path.getsize(path); h = hashlib.sha256(str(n).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if n > chunk:
            f.seek(max(chunk, n - chunk)); h.update(f.read(chunk))
    return h.hexdigest()[:16]


def read_wmreward(path, clips_dir=None):
    """wmreward_bon score 출력 jsonl (cand_video, surprise, video_fp) → {stem: −surprise} (b21_corr.read_wmreward 와 같은 방향).
    clips_dir 를 주면 행의 video_fp = 지금 clips_dir/<파일 이름> 의 지문인 행만 씀 (구간 영상을 다시 만든 뒤 옛 점수가 섞이지 않게; Codex batch r7).
    영상마다 마지막으로 맞는 행."""
    out, seen = {}, {}
    if not path:
        return out
    cur = {}
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and _fin(r.get("surprise")) and r.get("cand_video"):
            if clips_dir is not None:
                b = os.path.basename(r["cand_video"])
                if b not in cur:
                    cur[b] = wm_file_fp(os.path.join(clips_dir, b))
                if cur[b] is None or r.get("video_fp") != cur[b]:
                    continue
            _note(path, seen, stem(r["cand_video"]), r["cand_video"]); out[stem(r["cand_video"])] = -float(r["surprise"])
    return out

def _jsonl_rows(path):
    """jsonl 을 줄마다 (bytes 로 읽어 줄 단위 UTF-8 해독; 끊겨 잘린 마지막 줄·깨진 줄은 버림 — Codex batch r14)."""
    with open(path, "rb") as f:
        for raw in f:
            try:
                r = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(r, dict):
                yield r


def read_motion(path, clips_dir=None, max_side=None, low=None):
    """jsonl → {stem: 움직임}. 이 파일 motion 단계 (id, motion, src) 또는 b5_metrics (id, u_mag, valid_frac ≥ 0.05). id 마다 마지막 줄.
    clips_dir 를 주면 그 줄의 src = 지금 clips_dir/<파일 이름> 의 sha 인 줄만 (영상이 바뀐 뒤 옛 움직임을 붙이지 않게; Codex batch r15)."""
    last, seen, cur = {}, {}, {}
    if not path:
        return {}
    for r in _jsonl_rows(path):
        if r.get("id") is not None:
            if clips_dir is not None:
                b = os.path.basename(r["id"])
                if b not in cur:
                    q = os.path.join(clips_dir, b); cur[b] = _src_fp(q) if os.path.isfile(q) else None
                src = r.get("src")
                ok_ = (cur[b] is not None and src == cur[b]) or (isinstance(src, dict) and src.get("video_fp") is not None
                                                               and src.get("video_fp") == wm_file_fp(os.path.join(clips_dir, b)))   # b5_metrics 의 src.video_fp (Codex batch r18)
                if not ok_:
                    continue
                if max_side is not None and "max_side" in r and r.get("max_side") != max_side:   # 다른 설정으로 잰 줄은 안 씀 (Codex batch r20)
                    continue
            _note(path, seen, stem(r["id"]), r["id"]); last[stem(r["id"])] = r
    out = {}
    for k, r in last.items():
        if _fin(r.get("motion")):
            out[k] = float(r["motion"])
        elif _fin(r.get("u_mag")) and _fin(r.get("valid_frac")) and r["valid_frac"] >= MIN_VALID:
            out[k] = float(r["u_mag"])
        elif low is not None and _fin(r.get("u_mag")) and _fin(r.get("valid_frac")):
            low.add(k)   # b5 의 유효 위치가 적어 일부러 뺀 것 (빠짐과 구분)
    return out


# ---------------------------------------------------------------- 움직임 (CPU, 이어 하기)
def _src_fp(path):
    """영상 파일 전체 sha256 (구간 영상은 작음; Codex r1: 중간만 바뀐 영상도 다시 잼)."""
    return _sha_file(path)


def motion_of(path, max_side=128):
    """이웃 frame 평균 절대 밝기 차 (0–1; gray, 긴 변 ≤ max_side 로 줄임 = 정수 stride). frame < 2 면 None."""
    import av
    prev, acc, n = None, 0.0, 0
    with av.open(path) as ic:
        for fr in ic.decode(ic.streams.video[0]):
            g = fr.to_ndarray(format="gray").astype(np.float32) / 255.0
            st = max(1, int(math.ceil(max(g.shape) / max_side)))
            g = g[::st, ::st]
            if prev is not None:
                acc += float(np.abs(g - prev).mean()); n += 1
            prev = g
    return acc / n if n else None


def _die_with_parent():
    """process worker initializer: 부모가 SIGKILL·OOM 으로 죽으면 worker 도 죽음 (상속한 lock fd 를 쥔 채 남지 않게; Linux prctl PR_SET_PDEATHSIG; Codex batch r13)."""
    import ctypes, signal
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)
    except OSError:
        pass
    if os.getppid() == 1:
        os._exit(1)


def _motion_job(args):
    vid, path, max_side = args
    try:
        return vid, motion_of(path, max_side), None
    except Exception as e:   # 영상 하나 실패는 그 줄에 적고 계속 (값 없음 → partial ρ 에서 빠짐)
        return vid, None, f"{type(e).__name__}: {e}"


def cmd_motion(a):
    vids = [r["video"] for r in csv.DictReader(open(a.list, newline="", encoding="utf-8"))]
    if a.clips_manifest and a.exclude_short:   # db 가 뺄 영상 (짧은 구간·VJS short/eof_filled, 짝이면 그 장면째) 은 움직임도 안 잼 (Codex batch r9·r12·r13)
        man = json.load(open(a.clips_manifest, encoding="utf-8"))
        win = read_windows(a.scores_dir) if a.scores_dir else {}
        rows_ = {r["video"]: r for r in csv.DictReader(open(a.list, newline="", encoding="utf-8"))}
        sh = {v for v in vids if man.get(v, {}).get("short") or (win.get(v) and win[v][3])
              or (man.get(v, {}).get("n_frames") is not None and man[v]["n_frames"] != man[v]["hi"] - man[v]["lo"] + 1)}
        bad = {rows_[v].get("scene") for v in sh if rows_[v].get("scene")}
        vids = [v for v in vids if v not in sh and not (rows_[v].get("scene") and rows_[v]["scene"] in bad)]
    for key, name in ((os.path.basename, "파일 이름"), (stem, "stem")):   # 같은 파일을 두 번 읽지 않게 (Codex sv r2)
        ks_ = [key(v) for v in vids]
        if len(set(ks_)) != len(ks_):
            print(f"[tvjs] 움직임: 목록에서 다른 영상이 같은 {name} → 멈춤", flush=True)
            return 2
    if not vids:   # 할 영상 없음 (목록이 비었거나 모두 뺌; Codex batch r15)
        print("[tvjs] 움직임: 잴 영상 없음", flush=True)
        return 0
    done = {}
    if os.path.exists(a.out):
        for r in _jsonl_rows(a.out):
            if r.get("id") is not None:
                done[r["id"]] = r
    jobs = []
    for v in vids:
        p = os.path.join(a.videos_dir, os.path.basename(v))
        if not os.path.exists(p):
            print(f"[tvjs] 움직임: 영상 없음 {p} → 앞 단계 (구간 자르기) 를 이어서", flush=True)
            return 3
        fp = _src_fp(p)
        r = done.get(v)
        if r and r.get("src") == fp and r.get("max_side") == a.max_side and _fin(r.get("motion")):
            continue
        jobs.append((v, p, a.max_side, fp))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if jobs and os.path.exists(a.out) and os.path.getsize(a.out) > 0:   # 끊긴 마지막 줄 (개행 없음) 뒤에 새 줄이 붙지 않게 (Codex r1)
        with open(a.out, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
    if jobs:
        from concurrent.futures import ProcessPoolExecutor   # worker crash → BrokenProcessPool 로 바로 실패 (무기한 대기 없음; Codex batch r11)
        bs = max(1, a.batch_size)
        with open(a.out, "a", encoding="utf-8") as f, ProcessPoolExecutor(max_workers=bs, initializer=_die_with_parent) as pool:
            bar = pbar(total=len(jobs), desc="[tvjs] 움직임", unit="영상")   # 진행 표시 (사용자 규칙 2026-11-27)
            for i in range(0, len(jobs), bs):   # batch 마다 기록 (끊겨도 끝난 batch 는 남음)
                chunk = jobs[i: i + bs]
                for (v, _, ms, fp), (_, m, err) in zip(chunk, list(pool.map(_motion_job, [(v, p, ms) for v, p, ms, _ in chunk]))):
                    f.write(json.dumps({"id": v, "motion": m, "src": fp, "max_side": ms, "error": err}, ensure_ascii=False) + "\n")
                f.flush(); os.fsync(f.fileno()); bar.update(len(chunk))
            bar.close()
    # 끝난 판정 = 이 영상 id · 지금 영상 지문 (src) · max_side 가 같은 마지막 줄의 유한 motion (이름이 같은 다른 영상 줄은 안 셈; Codex batch r14)
    last = {}
    for r in _jsonl_rows(a.out):
        if r.get("id") is not None:
            last[r["id"]] = r
    fail = [v for v in vids if not (v in last and _fin(last[v].get("motion")) and last[v].get("max_side") == a.max_side
                                    and last[v].get("src") == _src_fp(os.path.join(a.videos_dir, os.path.basename(v))))]
    if fail:   # 조용히 빠지지 않게 (Codex r5): 값이 없는 영상이 있으면 실패
        print(f"[tvjs] 움직임: 값이 없는 영상 {len(fail)} / {len(vids)} 개 ({fail[:3]}; 파일의 error 칸) → 멈춤", flush=True)
        return 3
    print(f"[tvjs] 움직임 {len(vids)} 영상 (새로 {len(jobs)}) → {a.out}", flush=True)
    return 0


# ---------------------------------------------------------------- 통계
def holm(ps):
    """Holm step-down 보정. 가설 수 m 은 미리 정한 전체 (len(ps)): 검정 불가 (None) 는 p = 1 로 세고 (Codex r3) 출력은 None 그대로."""
    m = len(ps); q = [1.0 if p is None else p for p in ps]
    out = [None] * m; run = 0.0
    for j, i in enumerate(sorted(range(m), key=lambda i: q[i])):
        run = max(run, min(1.0, (m - j) * q[i]))
        out[i] = None if ps[i] is None else run
    return out


def _f(x):
    return float(x) if x is not None and np.isfinite(x) else None


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, None
    r = stats.spearmanr(x, y)
    return _f(r.statistic), _f(r.pvalue)


def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else None


def williams_t(r12, r13, r23, n):
    """Williams (1959) T2, Steiger (1980) 식 (7): H1 ρ12 > ρ13 (변수 1 공유). → (t, 단측 p). 정의 안 되면 (None, None)."""
    if None in (r12, r13, r23) or n < 4:
        return None, None
    det = 1 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    den = 2 * ((n - 1) / (n - 3)) * det + rbar ** 2 * (1 - r23) ** 3
    if den <= 0:
        return None, None
    t = (r12 - r13) * math.sqrt((n - 1) * (1 + r23)) / math.sqrt(den)
    return float(t), float(stats.t.sf(t, n - 3))


def partial_spearman(x, y, z):
    """순위 Pearson 의 1 차 partial ρ(x, y | z), 양측 p (t, df n − 3)."""
    if len(x) < 4:
        return None, None
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    rxy, rxz, ryz = _pearson(rx, ry), _pearson(rx, rz), _pearson(ry, rz)
    if None in (rxy, rxz, ryz) or rxz ** 2 >= 1 or ryz ** 2 >= 1:
        return None, None
    r = (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    n = len(x)
    if abs(r) >= 1:
        return float(r), 0.0
    t = r * math.sqrt((n - 3) / (1 - r * r))
    return float(r), float(2 * stats.t.sf(abs(t), n - 3))


def _rank_rows(a):
    return stats.rankdata(a, axis=-1)


def boot_rhos(X, y, clusters, n_boot, seed, batch, desc="bootstrap ρ"):
    """X (m 점수 × n), y (n) → bootstrap 마다 ρ(X_i, y) (n_boot × m; 정의 안 되면 nan). clusters (n, 정수) 단위로 다시 뽑음."""
    rng = np.random.default_rng(seed)
    uc, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == c) for c in range(len(uc))]
    sizes = {len(mb) for mb in members}
    out = np.full((n_boot, X.shape[0]), np.nan)
    pos = 0
    bar = pbar(total=n_boot, desc=f"[tvjs] {desc}", unit="회")   # 진행 표시 (난수 소비 순서는 그대로)
    while pos < n_boot:
        b = min(batch, n_boot - pos)
        pick = rng.integers(0, len(uc), size=(b, len(uc)))
        if len(sizes) == 1:   # 크기가 같은 cluster (영상 하나씩·짝) → 한 번에
            M = np.stack(members)                      # (C, s)
            idx = M[pick].reshape(b, -1)               # (b, n)
            yb = _rank_rows(y[idx])                    # (b, n)
            Xb = _rank_rows(X[:, idx])                 # (m, b, n)
            yc = yb - yb.mean(-1, keepdims=True); Xc = Xb - Xb.mean(-1, keepdims=True)
            num = (Xc * yc).sum(-1); den = np.sqrt((Xc ** 2).sum(-1) * (yc ** 2).sum(-1))
            with np.errstate(invalid="ignore", divide="ignore"):
                out[pos: pos + b] = (num / den).T
        else:
            for j in range(b):
                idx = np.concatenate([members[c] for c in pick[j]])
                yr = stats.rankdata(y[idx])
                for i in range(X.shape[0]):
                    r = _pearson(stats.rankdata(X[i, idx]), yr)
                    out[pos + j, i] = np.nan if r is None else r
        pos += b; bar.update(b)
    bar.close()
    return out


def _auc_cov(y, sa, sb, clusters):
    """Obuchowski (1997, Biometrics 53:567) 의 cluster AUC 분산·공분산 (cluster 가 영상 하나씩이면 DeLong 1988 과 같은 꼴).
    → (θa, θb, var_a, var_b, cov_ab)."""
    y = np.asarray(y, int); cl = np.unique(clusters, return_inverse=True)[1]; I = int(cl.max()) + 1
    M, N = int((y == 1).sum()), int((y == 0).sum())
    out = []
    for s in (sa, sb):
        v10, v01, th = auc_components(y, s)
        d10 = np.zeros(I); d01 = np.zeros(I)
        np.add.at(d10, cl[y == 1], v10 - th); np.add.at(d01, cl[y == 0], v01 - th)   # Σ_k V10(X_ik) − m_i θ
        out.append((th, d10, d01))
    f = I / (I - 1)
    def c(a, b):
        return f * (np.sum(a[1] * b[1]) / M ** 2 + np.sum(a[2] * b[2]) / N ** 2 + (np.sum(a[1] * b[2]) + np.sum(b[1] * a[2])) / (M * N))
    return out[0][0], out[1][0], c(out[0], out[0]), c(out[1], out[1]), c(out[0], out[1])


MIN_BOOT_OK = 0.95   # 정의되는 (상수가 아닌) bootstrap 표본이 이 비율보다 적으면 CI·p 를 내지 않음 (조건부 분포가 됨; Codex batch r10)
MIN_CLUSTERS = 10   # 독립 단위 (장면·영상) 가 이보다 적으면 bootstrap p 를 내지 않음 (작은 표본의 거짓 유의; Codex sv r3·r4)


def boot_p0(stat_star, obs):
    """H0 (통계량 = 0) 아래 단측 p (통계량 > 0): bootstrap 분포를 관측값만큼 옮김 (centered; Hall & Wilson 1991, Biometrics 47:757,
    guideline 1). p = (1 + #{θ* − θ̂ ≥ θ̂}) / (B + 1). cluster (장면·영상) 단위 bootstrap 이므로 장면 안 의존을 반영 (Codex sv r4)."""
    d = stat_star[np.isfinite(stat_star)]
    if obs is None or not len(d):
        return None
    return float((1 + np.sum(d - obs >= obs)) / (len(d) + 1))


def auc_components(y, s):
    """DeLong 의 V10 (양성마다), V01 (음성마다), AUC. y: 1 = 양성. 동점 0.5."""
    s = np.asarray(s, float); y = np.asarray(y, int)
    P = s[y == 1]; N = s[y == 0]
    psi = (P[:, None] > N[None, :]).astype(float) + 0.5 * (P[:, None] == N[None, :])
    return psi.mean(1), psi.mean(0), float(psi.mean())


def delong(y, s1, s2, clusters=None):
    """두 상관된 AUC 차 (s1 − s2) 의 z 검정 → (auc1, auc2, z, 단측 p (s1 > s2), 양측 p).
    clusters 가 없으면 (또는 영상 하나씩이면) DeLong, DeLong & Clarke-Pearson (1988) 의 분산; 같은 장면 영상이 묶이면
    Obuchowski (1997) 의 cluster 분산 (장면 안 의존 반영; Codex r1). 분산이 0 이하면 검정 불가 → None (Codex r1)."""
    y = np.asarray(y, int)
    m, n = int((y == 1).sum()), int((y == 0).sum())
    if m < 2 or n < 2:
        return None
    if clusters is None or len(np.unique(clusters)) == len(y):
        v10a, v01a, a1 = auc_components(y, s1); v10b, v01b, a2 = auc_components(y, s2)
        S10 = np.cov(np.vstack([v10a, v10b])); S01 = np.cov(np.vstack([v01a, v01b]))
        var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / m + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / n
    else:
        if len(np.unique(clusters)) < 3:
            return None
        a1, a2, va, vb, cab = _auc_cov(y, s1, s2, clusters)
        var = va + vb - 2 * cab
    if not var > 1e-15:
        return None
    z = (a1 - a2) / math.sqrt(var)
    return a1, a2, float(z), float(stats.norm.sf(z)), float(2 * stats.norm.sf(abs(z)))


def boot_auc_diff(y, s1, s2, clusters, n_boot, seed, desc="bootstrap ΔAUROC"):
    """cluster bootstrap ΔAUC (s1 − s2) 95 % CI (짝의 비독립 반영)."""
    rng = np.random.default_rng(seed + 1)
    uc, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == c) for c in range(len(uc))]
    d = []
    sizes = {len(m) for m in members}
    bar = pbar(total=n_boot, desc=f"[tvjs] {desc}", unit="회")
    pos = 0
    while pos < n_boot:   # batch (Codex batch r17): 크기가 같은 cluster 면 표본 1000 개씩 순위 AUC (Mann–Whitney) 를 한 번에
        b = min(1000, n_boot - pos)
        pick = rng.integers(0, len(uc), size=(b, len(uc)))
        if len(sizes) == 1:
            idx = np.stack(members)[pick].reshape(b, -1)
            yy = y[idx]; m = yy.sum(1); nn = yy.shape[1] - m; ok = (m > 0) & (nn > 0)
            def auc(s):
                R = stats.rankdata(s[idx], axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    return ((R * yy).sum(1) - m * (m + 1) / 2) / (m * nn)
            d.extend((auc(s1) - auc(s2))[ok].tolist())
        else:
            for j in range(b):
                idx = np.concatenate([members[c] for c in pick[j]])
                yy = y[idx]
                if yy.min() == yy.max():
                    continue
                d.append(auc_components(yy, s1[idx])[2] - auc_components(yy, s2[idx])[2])
        pos += b; bar.update(b)
    bar.close()
    if not d or len(d) < MIN_BOOT_OK * n_boot:   # 한쪽 label 만 뽑힌 표본이 많으면 CI 안 냄 (Codex batch r10)
        return None, None
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def pair_perm(c_trunc, c_full, n_perm=10000, seed=0):
    """짝마다 점수 (맞힘 1 · 동점 0.5 · 틀림 0; pair_acc 와 같은 점수) 의 차 d = Top-k − Full 에 짝지은 부호 뒤집기 순열 검정
    (Fisher–Pitman paired permutation; H0: d 가 0 에 대해 대칭 = 두 점수의 짝 정답이 바꿔도 같음). 통계량 Σd (= 정답률 차 × 짝 수) 로 크기를 보존
    (Codex sv r5·r6: 부호만 세면 평균이 음수인데 유의가 나올 수 있음). 동점이 없으면 McNemar exact 와 같은 검정.
    → (Full 이 나은 짝 수, Top-k 가 나은 짝 수, 단측 p (Top-k 더), 양측 p). 0 이 아닌 d ≤ 20 개면 정확 (모든 부호), 아니면 Monte Carlo (seed 고정)."""
    d = np.asarray(c_trunc, float) - np.asarray(c_full, float)
    b = int(np.sum(d < 0)); c = int(np.sum(d > 0))
    nz = d[d != 0]
    if not len(nz):
        return b, c, 1.0, 1.0
    obs = float(nz.sum())
    if len(nz) <= 20:
        signs = ((np.arange(2 ** len(nz))[:, None] >> np.arange(len(nz))) & 1) * 2 - 1
        S = signs @ np.abs(nz)
        return b, c, float(np.mean(S >= obs - 1e-12)), float(np.mean(np.abs(S) >= abs(obs) - 1e-12))
    rng = np.random.default_rng(seed + 4)
    S = (rng.integers(0, 2, size=(n_perm, len(nz))) * 2 - 1) @ np.abs(nz)
    return (b, c, float((1 + np.sum(S >= obs - 1e-12)) / (n_perm + 1)), float((1 + np.sum(np.abs(S) >= abs(obs) - 1e-12)) / (n_perm + 1)))


# ---------------------------------------------------------------- DB 하나
LABEL_RE = re.compile(r"^([12])_(Possible|Impossible)$")   # IntPhys 2 metadata type


def _pairs(vids, label, scene, with_bad=False):
    """scene 마다 영상 2 개 = 같은 pair 번호의 <n>_Possible · <n>_Impossible 이면 짝 [(i_possible, i_impossible)] (Codex r4: 번호까지 검증).
    with_bad=True 면 (짝, 짝이 안 되는 장면 목록) — scene 이 있는데 이 꼴이 아닌 장면."""
    by = {}
    for i, v in enumerate(vids):
        if scene.get(v) is not None:
            by.setdefault(scene[v], []).append(i)
    out, bad = [], []
    for sc, ii in sorted(by.items()):
        m = [LABEL_RE.match(label.get(vids[i]) or "") for i in ii]
        if len(ii) == 2 and all(m) and m[0].group(1) == m[1].group(1) and {x.group(2) for x in m} == {"Possible", "Impossible"}:
            pi = ii[0] if m[0].group(2) == "Possible" else ii[1]
            out.append((pi, ii[1] if pi == ii[0] else ii[0]))
        else:
            bad.append(sc)
    return (out, bad) if with_bad else out


def analyse(name, vids, sc, svs, pc, ks, wm=None, motion=None, label=None, scene=None, n_boot=10000, seed=0, boot_batch=1000):
    """한 DB → (영상별 행, 점수 행, 요약 dict). vids 는 모든 값 (score·sv·pc) 이 있는 영상 id."""
    wm = wm or {}; motion = motion or {}; label = label or {}; scene = scene or {}
    n = len(vids)
    y = np.array([pc[stem(v)] for v in vids], float)
    full = np.array([sc[v] for v in vids], float)
    T = {k: np.array([SV.truncated_vjs(svs[v], k) for v in vids], float) for k in ks}
    E = {k: np.array([SV.topk_energy(svs[v], k) if SV.topk_energy(svs[v], k) is not None else np.nan for v in vids], float) for k in ks}
    scores = {"Full": full, **{f"Top-{k}": T[k] for k in ks}}
    wm_v = np.array([wm.get(stem(v), np.nan) for v in vids], float)
    has_wm = bool(np.isfinite(wm_v).sum() >= 3)
    if has_wm:
        scores["WMReward"] = wm_v
    mo = np.array([motion.get(stem(v), np.nan) for v in vids], float)
    cl_names = [f"scene:{scene[v]}" if scene.get(v) is not None else f"video:{i}" for i, v in enumerate(vids)]   # 이름공간을 나눔 (Codex sv r1)
    clusters = np.unique(cl_names, return_inverse=True)[1]

    rows = {nm: {"db": name, "score": nm, "n": n} for nm in scores}
    # 비교 A
    for nm, s in scores.items():
        ok = np.isfinite(s)
        r, p = spearman(s[ok], y[ok])
        rows[nm].update({"n": int(ok.sum()), "rho": r, "rho_p": p})
    tk = [f"Top-{k}" for k in ks]
    Xb = np.vstack([full] + [T[k] for k in ks])
    B = boot_rhos(Xb, y, clusters, n_boot, seed, boot_batch, desc=f"{name} bootstrap ρ")
    n_cl = int(len(np.unique(clusters)))
    rf = stats.rankdata(full); ry = stats.rankdata(y)
    for j, k in enumerate(ks):
        nm = f"Top-{k}"; d = B[:, j + 1] - B[:, 0]; d = d[np.isfinite(d)]
        r12, r13 = rows[nm]["rho"], rows["Full"]["rho"]
        rows[nm]["d_rho"] = None if None in (r12, r13) else r12 - r13
        okf = len(d) / max(1, n_boot); rows[nm].update({"n_boot_ok": int(len(d)), "boot_ok_frac": okf})
        if len(d) and okf >= MIN_BOOT_OK:
            rows[nm].update({"d_rho_lo": float(np.percentile(d, 2.5)), "d_rho_hi": float(np.percentile(d, 97.5))})
        rows[nm]["p_boot0"] = boot_p0(B[:, j + 1] - B[:, 0], rows[nm]["d_rho"]) if n_cl >= MIN_CLUSTERS and okf >= MIN_BOOT_OK else None
        rt = stats.rankdata(T[k])
        t, pw = williams_t(_pearson(rt, ry), _pearson(rf, ry), _pearson(rt, rf), n)
        rows[nm].update({"williams_t": t, "p_williams": pw})
    for key in ("p_boot0", "p_williams"):
        for nm, h in zip(tk, holm([rows[nm].get(key) for nm in tk])):
            rows[nm][f"holm_{key}"] = h
    # 같은 장면 영상이 묶인 DB: 영상 독립을 가정한 p (rho_p · Williams · partial) 는 참고값, ρ > 0 은 장면 cluster bootstrap p 로도 (Codex r1)
    clustered = bool(len(np.unique(clusters)) < n)
    for j, nm in enumerate(["Full"] + tk):   # ρ > 0 의 cluster bootstrap (centered) p (Codex sv r4)
        okf = float(np.isfinite(B[:, j]).mean())
        rows[nm]["p_rho_boot0"] = boot_p0(B[:, j], rows[nm]["rho"]) if n_cl >= MIN_CLUSTERS and okf >= MIN_BOOT_OK else None
    for nm in rows:
        rows[nm]["indep_p_reference_only"] = int(clustered)
    # why (1)(2)(3)
    for k in ks:
        r, p = spearman(E[k][np.isfinite(E[k])], y[np.isfinite(E[k])])
        rows[f"Top-{k}"].update({"energy_mean": _f(np.nanmean(E[k])), "energy_rho": r, "energy_rho_p": p})
    for nm, s in scores.items():
        if has_wm and nm != "WMReward":
            ok = np.isfinite(wm_v)
            r, p = spearman(s[ok], wm_v[ok]); rows[nm].update({"rho_wm": r, "rho_wm_p": p})
        ok = np.isfinite(mo) & np.isfinite(s)
        if ok.sum() >= 4:
            r, p = spearman(s[ok], mo[ok]); pr, pp = partial_spearman(s[ok], y[ok], mo[ok])
            rows[nm].update({"rho_motion": r, "rho_motion_p": p, "prho_pc_given_motion": pr, "prho_p": pp, "n_motion": int(ok.sum())})
    # 비교 B
    prs = _pairs(vids, label, scene)
    pairs_info = None
    if prs:
        ip = np.array([a for a, _ in prs]); ii = np.array([b for _, b in prs])
        # label 검증 (Codex r2): IntPhys 2 type (<번호>_Possible · <번호>_Impossible) 만 AUROC 에 넣음, 나머지 (없음·다른 값) 는 뺌
        lab = np.array([-1 if not LABEL_RE.match(label.get(v) or "") else 1 if label[v].endswith("_Possible") else 0 for v in vids])
        lv = lab >= 0
        corr = {}
        for nm, s in scores.items():
            ok = np.isfinite(s[ip]) & np.isfinite(s[ii])
            diff = s[ip][ok] - s[ii][ok]
            acc = float(((diff > 0) + 0.5 * (diff == 0)).mean()) if ok.any() else None
            nw = int((diff != 0).sum()); nc = int((diff > 0).sum())
            sign_p = float(stats.binomtest(nc, nw, 0.5, alternative="greater").pvalue) if nw else None
            corr[nm] = ((diff > 0) + 0.5 * (diff == 0)) if ok.all() else None   # 짝 점수 1 · 0.5 · 0
            rows[nm].update({"n_pairs": int(ok.sum()), "pair_acc": acc, "pair_sign_p": sign_p})
            okv = np.isfinite(s) & lv
            if okv.sum() >= 4 and lab[okv].min() != lab[okv].max():
                rows[nm]["auroc"] = auc_components(lab[okv], s[okv])[2]
        for k in ks:
            nm = f"Top-{k}"
            if corr.get(nm) is not None and corr.get("Full") is not None:
                b, c, p1, p2 = pair_perm(corr[nm], corr["Full"], n_boot, seed)
                rows[nm].update({"n_pairs_full_better": b, "n_pairs_topk_better": c, "p_pair_perm": p1, "p_pair_perm_2s": p2,
                                 "d_pair_acc": None if None in (rows[nm].get("pair_acc"), rows["Full"].get("pair_acc"))
                                 else rows[nm]["pair_acc"] - rows["Full"]["pair_acc"]})
            yl, cl_l = lab[lv], clusters[lv]
            if len(yl) >= 4 and yl.min() != yl.max():
                # ΔAUROC·cluster bootstrap CI 는 검정 성공과 상관없이 (Codex r2); 검정 (분산 0 이면 None) 은 따로
                rows[nm]["d_auroc"] = auc_components(yl, T[k][lv])[2] - auc_components(yl, full[lv])[2]
                lo, hi = boot_auc_diff(yl, T[k][lv], full[lv], cl_l, n_boot, seed, desc=f"{name} Top-{k} bootstrap ΔAUROC")
                rows[nm].update({"d_auroc_lo": lo, "d_auroc_hi": hi,
                                 "auc_test": "obuchowski_cluster" if len(np.unique(cl_l)) < len(yl) else "delong"})
                dl = delong(yl, T[k][lv], full[lv], cl_l)
                if dl:
                    rows[nm].update({"delong_z": dl[2], "p_delong": dl[3], "p_delong_2s": dl[4]})
        for key in ("p_pair_perm", "p_pair_perm_2s", "p_delong", "p_delong_2s"):   # 단측·양측 각각 Holm (Codex sv r7)
            for nm, h in zip(tk, holm([rows[nm].get(key) for nm in tk])):
                rows[nm][f"holm_{key}"] = h
        pairs_info = {"n_label_invalid": int((~lv).sum()), "n_pairs": len(prs), "n_scenes": len(set(scene[vids[a]] for a, _ in prs))}
    vrows = []
    for i, v in enumerate(vids):
        r = {"video": v, "pc": y[i], "label": label.get(v), "scene": scene.get(v), "full": full[i], "wmreward": _f(wm_v[i]), "motion": _f(mo[i])}
        r.update({f"top{k}": T[k][i] for k in ks}); r.update({f"energy{k}": _f(E[k][i]) for k in ks})
        vrows.append(r)
    summary = {"db": name, "n": n, "n_clusters": int(len(np.unique(clusters))), "ks": ks, "n_boot": n_boot, "seed": seed,
               "has_wmreward": has_wm, "n_motion": int(np.isfinite(mo).sum()), "pairs": pairs_info}
    return vrows, [rows[nm] for nm in scores], summary


ROW_COLS = ["db", "score", "n", "rho", "rho_p", "p_rho_boot0", "indep_p_reference_only", "d_rho", "d_rho_lo", "d_rho_hi", "p_boot0", "holm_p_boot0", "boot_ok_frac",
            "williams_t", "p_williams", "holm_p_williams",
            "n_pairs", "pair_acc", "pair_sign_p", "d_pair_acc", "n_pairs_full_better", "n_pairs_topk_better", "p_pair_perm", "holm_p_pair_perm", "p_pair_perm_2s", "holm_p_pair_perm_2s",
            "auroc", "d_auroc", "d_auroc_lo", "d_auroc_hi", "auc_test", "p_delong", "holm_p_delong", "p_delong_2s", "holm_p_delong_2s",
            "energy_mean", "energy_rho", "energy_rho_p", "rho_wm", "rho_wm_p", "rho_motion", "rho_motion_p", "prho_pc_given_motion", "prho_p",
            "n_motion", "n_boot_ok"]


def _parse_ks(s):
    ks = sorted({int(x) for x in s.split(",") if x.strip()})
    if not ks or ks[0] < 1:
        raise SystemExit(f"[tvjs] --ks 는 1 이상 정수 (ks={ks})")
    return ks


def _outs(d):
    return [os.path.join(d, f) for f in ("truncvjs_rows.csv", "truncvjs_videos.csv", "truncvjs_metrics.json", "conf.json")]


def _invalidate(paths):
    for o in paths:
        if os.path.exists(o):
            os.remove(o)


def cmd_db(a):
    COLLIDE.clear()
    ks = _parse_ks(a.ks)
    if a.n_boot < 100 or a.boot_batch < 1 or not (math.isfinite(a.full_rtol) and a.full_rtol >= 0):
        raise SystemExit("[tvjs] --n_boot 은 100 이상, --boot_batch 는 1 이상, --full_rtol 은 유한한 0 이상")
    sc = read_scores(a.scores_dir)
    label, scene = {}, {}
    if a.list:
        lr = list(csv.DictReader(open(a.list, newline="", encoding="utf-8")))
        vids = [r["video"] for r in lr]
        for r in lr:
            if r.get("label"):
                label[r["video"]] = r["label"]
            if r.get("scene"):
                scene[r["video"]] = r["scene"]
    else:
        vids = sorted(sc)
    try:
        SV.check_sv_names(vids)
    except ValueError as e:
        _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: {e} → 멈춤", flush=True); return 2
    st = [stem(v) for v in vids]
    if len(set(st)) != len(st):
        _invalidate(_outs(a.out_dir))   # 옛 결과가 남지 않게 (Codex sv r1)
        print(f"[tvjs] {a.name}: 영상 이름 (stem) 이 겹침 → PC·WMReward 를 이름으로 못 맞춤 (멈춤)", flush=True)
        return 2
    if a.expect_n and len(vids) != a.expect_n:   # 입력 표본 수 검증 (Codex r3)
        _invalidate(_outs(a.out_dir))
        print(f"[tvjs] {a.name}: 영상 {len(vids)} 개 ≠ 기대 {a.expect_n} 개 → 멈춤", flush=True)
        return 2
    if a.expect_pairs and len(_pairs(vids, label, scene)) != a.expect_pairs:   # 빼기 전 짝 수로 검증 (Codex batch r3)
        _invalidate(_outs(a.out_dir))
        print(f"[tvjs] {a.name}: Possible·Impossible 짝 {len(_pairs(vids, label, scene))} 개 ≠ 기대 {a.expect_pairs} 개 → 멈춤", flush=True)
        return 2
    if not a.clips_manifest and not a.unverified:   # 검증 묶음 필수 (Codex batch r18); 검증 없이 보려면 --unverified 1 (summary.verified=false, table 은 독립 검증에서 뺌)
        _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: --clips_manifest 등 검증 묶음이 필요 (검증 없이는 --unverified 1)", flush=True); return 2
    if a.videophy_fp and not a.clips_manifest:   # 지문은 구간 기록과 대조 → 기록 없이 주면 검사가 빠짐 (Codex batch r9)
        _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: --videophy_fp 는 --clips_manifest 와 함께", flush=True); return 2
    excluded = []
    if a.clips_manifest:   # PC 가 본 구간 = VJS 구간인지 (Codex batch r2): 모든 영상의 구간 기록 필수, 짧은 구간은 멈춤 또는 (--exclude_short 1) 그 장면째 뺌
        if not os.path.exists(a.clips_manifest):
            _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: clips manifest 없음 {a.clips_manifest} → 멈춤", flush=True); return 3
        man = json.load(open(a.clips_manifest, encoding="utf-8"))
        nomf = [v for v in vids if v not in man or man[v].get("n_frames") is None]
        if nomf:
            _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: 구간 기록이 없는 영상 {len(nomf)} 개 ({nomf[:3]}) → 멈춤", flush=True); return 3
        # manifest 구간 = 지금 score 행의 VJS 구간, 구간 영상 파일 = manifest 의 out_sha (VideoPhy 가 본 영상; Codex batch r3)
        win = read_windows(a.scores_dir)
        cdir = os.path.dirname(a.clips_manifest)
        vfp = {}
        if a.videophy_fp:   # VideoPhy 가 점수를 낼 때 본 영상의 sha (videophy_eval 의 <record>/videophy_fingerprint.json) = 지금 구간 영상 (Codex batch r4)
            if not os.path.exists(a.videophy_fp):
                _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: VideoPhy 지문 없음 {a.videophy_fp} → 멈춤", flush=True); return 3
            vfp = {os.path.basename(k): e.get("sha256") for k, e in json.load(open(a.videophy_fp, encoding="utf-8")).get("videos", {}).items()}
        vsha = None
        if a.video_sha:   # 구간 영상의 원본 = VJS 를 잰 원본 (fp 단계 video_sha.json; Codex batch r16)
            if not os.path.exists(a.video_sha):
                _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: 원본 sha 기록 없음 {a.video_sha} → 멈춤", flush=True); return 3
            vsha = json.load(open(a.video_sha, encoding="utf-8"))
        if not (a.videophy_fp and a.video_sha and a.videophy_record):   # 검증 묶음은 모두 필요 (Codex batch r17)
            _invalidate(_outs(a.out_dir))
            print(f"[tvjs] {a.name}: --clips_manifest 를 주면 --videophy_fp · --video_sha · --videophy_record 도 (같은 원본·구간·실행 검증)", flush=True); return 2
        cdir0 = os.path.realpath(os.path.dirname(a.clips_manifest))
        fpv = json.load(open(a.videophy_fp, encoding="utf-8")).get("videos", {})
        if any(os.path.realpath(os.path.dirname(k)) != cdir0 for k in fpv):
            _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: VideoPhy 지문의 영상 폴더가 이 구간 영상 폴더가 아님 → 멈춤", flush=True); return 2
        raw = read_vp_record(a.videophy_record)   # 표의 PC = 이 실행의 공식 출력 줄인지 내용으로 (Codex batch r17)
        pcv = read_pc(a.videophy)
        badr = [v for v in vids if not abs(raw.get(os.path.join(cdir0, os.path.basename(v)), float("nan")) - pcv.get(stem(v), float("nan"))) <= 1e-9]
        if badr:
            _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: VideoPhy 표의 PC 가 이 실행의 기록과 다름 {len(badr)} 개 ({badr[:3]}) → 멈춤", flush=True); return 2
        for dn, dd in (("WMReward", a.wm_clips_dir), ("움직임", a.motion_clips_dir)):   # 그 영상 폴더 = PC 를 잰 구간 영상 (out_sha; Codex batch r17)
            if dd:
                offd = [v for v in vids if not os.path.isfile(os.path.join(dd, os.path.basename(v)))
                        or _sha_file(os.path.join(dd, os.path.basename(v))) != man[v].get("out_sha")]
                if offd:
                    _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: {dn} 영상 폴더 ({dd}) 가 PC 구간 영상과 다름 {len(offd)} 개 → 멈춤", flush=True); return 2
        off = [v for v in vids if win.get(v) is None or (man[v].get("lo"), man[v].get("hi")) != win[v][:2]
               or (vsha is not None and (not man[v].get("src_sha") or not vsha.get(v) or man[v]["src_sha"] != vsha[v]))   # 둘 다 있어야 (Codex batch r19)
               or not (_fin(man[v].get("fps")) and man[v]["fps"] > 0 and _fin(win[v][2]) and win[v][2] > 0) or abs(float(man[v]["fps"]) - win[v][2]) > 1e-9
               or (a.videophy_fp and (not man[v].get("out_sha") or vfp.get(os.path.basename(v)) != man[v]["out_sha"]))   # 둘 다 있어야 (Codex batch r5)
               or man[v].get("out_sha") is None or not os.path.exists(os.path.join(cdir, os.path.basename(v)))
               or _sha_file(os.path.join(cdir, os.path.basename(v))) != man[v]["out_sha"]]
        if off:
            _invalidate(_outs(a.out_dir))
            print(f"[tvjs] {a.name}: 구간 영상이 지금 VJS 구간·기록과 다름 {len(off)} 개 ({off[:3]}) → 멈춤 (clip 단계를 같은 명령으로 다시)", flush=True)
            return 2
        short = {v for v in vids if man[v].get("short") or man[v]["n_frames"] != man[v]["hi"] - man[v]["lo"] + 1 or win[v][3]}
        if short and not a.exclude_short:
            _invalidate(_outs(a.out_dir))
            print(f"[tvjs] {a.name}: VJS 구간보다 짧은 구간 영상 {len(short)} 개 → 멈춤 (빼려면 --exclude_short 1 / TV_EXCLUDE_SHORT=1)", flush=True)
            return 2
        bad_sc = {scene[v] for v in short if scene.get(v) is not None}
        excluded = sorted(v for v in vids if v in short or scene.get(v) in bad_sc)   # 짝은 장면째
        vids = [v for v in vids if v not in set(excluded)]
        scene = {v: c for v, c in scene.items() if v in set(vids)}; label = {v: c for v, c in label.items() if v in set(vids)}
        if len(vids) < 3:
            _invalidate(_outs(a.out_dir)); print(f"[tvjs] {a.name}: 짧은 구간을 빼니 영상 {len(vids)} 개 → 멈춤", flush=True); return 2
    if scene and len(scene) != len(vids):   # scene 이 일부만 있으면 짝이 빠지거나 독립 단위가 틀어짐 (Codex sv r3)
        _invalidate(_outs(a.out_dir))
        print(f"[tvjs] {a.name}: scene 열이 빈 영상 {len(vids) - len(scene)} 개 → 멈춤 (모든 행에 scene 이 있어야 함)", flush=True)
        return 2
    prs, bad_sc = _pairs(vids, label, scene, with_bad=True)
    sizes = {}
    for v in vids:
        if scene.get(v) is not None:
            sizes[scene[v]] = sizes.get(scene[v], 0) + 1
    if scene and max(sizes.values()) == 1:   # 장면마다 하나 (one_per_scene) → 짝 설계가 아님: 비교 B 없이, 장면 = 독립 단위 (Codex sv r4)
        bad_sc = []
    if scene and bad_sc:   # scene 열이 있는데 짝 꼴이 아닌 장면 → 짝 정답률·짝 검정 가 틀어짐 → 멈춤 (Codex r4)
        _invalidate(_outs(a.out_dir))
        print(f"[tvjs] {a.name}: 같은 pair 번호의 Possible·Impossible 짝이 아닌 장면 {len(bad_sc)} 개 ({bad_sc[:3]}) → 멈춤", flush=True)
        return 2
    pc = read_pc(a.videophy)
    badpc = sorted(k for k, v in pc.items() if not 0.0 <= v <= 1.0)
    if badpc:   # VideoPhy PC 는 0–1 확률 (Codex r4)
        _invalidate(_outs(a.out_dir))
        print(f"[tvjs] {a.name}: PC 가 0–1 밖인 영상 {len(badpc)} 개 ({badpc[:3]}) → 멈춤", flush=True)
        return 2
    miss = [v for v in vids if v not in sc or stem(v) not in pc or not os.path.exists(SV.sv_file(a.scores_dir, v))]
    if miss:
        _invalidate(_outs(a.out_dir))   # 옛 결과를 이번 실행의 결과로 오인하지 않게 (Codex r1)
        print(f"[tvjs] {a.name}: score·sv·PC 가 빠진 영상 {len(miss)} 개 ({miss[:3]} …) → 앞 단계를 이어서 (옛 결과는 지움)", flush=True)
        return 3
    family = a.family or a.name.split("_")[0]
    conf = {"name": a.name, "family": family, "expect_n": a.expect_n, "expect_pairs": a.expect_pairs, "ks": ks, "n_boot": a.n_boot, "seed": a.seed, "full_rtol": a.full_rtol, "definition": DEFINITION,
            "code_sha": _sha_file(__file__), "sv_code_sha": _sha_file(SV.__file__),
            "list": _sha_file(a.list) if a.list else None, "videophy": _sha_file(a.videophy),
            "scores": _sha_inputs(a.scores_dir, vids), "wmreward": _sha_file(a.wmreward) if a.wmreward else None,
            "motion": _sha_file(a.motion) if a.motion else None,
            "clips_manifest": _sha_file(a.clips_manifest) if a.clips_manifest else None, "exclude_short": a.exclude_short,
            "videophy_fp": _sha_file(a.videophy_fp) if a.videophy_fp else None, "wm_clips_dir": a.wm_clips_dir or None, "motion_clips_dir": a.motion_clips_dir or None, "motion_max_side": a.motion_max_side,
            "motion_clip_fps": ({v: (_src_fp(os.path.join(a.motion_clips_dir, os.path.basename(v))) if os.path.isfile(os.path.join(a.motion_clips_dir, os.path.basename(v))) else None)
                                 for v in vids} if a.motion_clips_dir else None),   # 영상이 바뀌면 다시 계산 (Codex batch r16)
            "video_sha": _sha_file(a.video_sha) if a.video_sha and os.path.exists(a.video_sha) else None, "unverified": a.unverified,
            # WMReward 를 잰 영상의 지금 지문 (영상이 바뀌면 재개하지 않고 다시 계산; Codex batch r8)
            "wm_clip_fps": ({v: wm_file_fp(os.path.join(a.wm_clips_dir, os.path.basename(v))) for v in vids} if a.wm_clips_dir else None)}
    outs = _outs(a.out_dir); cp = outs[3]
    if all(os.path.exists(o) for o in outs) and json.load(open(cp, encoding="utf-8")) == conf:
        print(f"[tvjs] {a.name}: 같은 입력·설정의 결과가 있음 → 건너뜀", flush=True)
        return 0
    _invalidate(outs)   # 옛 결과를 새 결과로 오인하지 않게 먼저 지움 (매번 다시 만드는 CPU 표)
    svs = {v: SV.load_sv(a.scores_dir, v) for v in pbar(vids, desc=f"[tvjs] {a.name} sv 읽기", unit="영상")}
    bad = [v for v in vids if svs[v].size < ks[-1]]
    if bad:
        print(f"[tvjs] {a.name}: sv 개수 < k={ks[-1]} 인 영상 {len(bad)} 개 ({bad[:2]})", flush=True)
        return 2
    rows_m = SV.measure_last_rows(a.scores_dir)
    mism = [(v, sc[v], SV.full_vjs(svs[v])) for v in vids if abs(sc[v] - SV.full_vjs(svs[v])) > a.full_rtol * max(1.0, abs(sc[v]))
            or not SV.sv_matches_row(svs[v], rows_m.get(v, {}))]   # 배열의 최대·최소도 그 줄과 같아야 (Codex batch r21)
    if mism:
        print(f"[tvjs] {a.name}: measure score 와 sv 로 다시 계산한 full VJS 가 다름 {len(mism)} 개 (예 {mism[0]}) → sv·score 가 같은 측정인지 확인", flush=True)
        return 3
    if a.motion and not a.motion_clips_dir:   # 움직임도 영상 지문 대조 필수 (줄의 src = 영상 sha; Codex batch r17)
        _invalidate(outs); print(f"[tvjs] {a.name}: --motion 은 --motion_clips_dir (움직임을 잰 영상 폴더) 와 함께", flush=True); return 2
    if a.wmreward and not a.wm_clips_dir:   # WMReward 는 영상 지문 대조 필수 (Codex batch r15)
        _invalidate(outs); print(f"[tvjs] {a.name}: --wmreward 는 --wm_clips_dir (WMReward 를 잰 영상 폴더) 와 함께", flush=True); return 2
    lowv = set()
    wm, mo = read_wmreward(a.wmreward, a.wm_clips_dir or None), read_motion(a.motion, a.motion_clips_dir or None, a.motion_max_side, lowv)
    if a.motion:   # 영상마다 움직임이 다 있어야 (같은 설정·지금 영상; b5 의 valid_frac 미달은 따로 셈; Codex batch r20)
        mmiss = [v for v in vids if stem(v) not in mo and stem(v) not in lowv]
        if mmiss:
            _invalidate(outs); print(f"[tvjs] {a.name}: 움직임 값이 없는 영상 {len(mmiss)} 개 ({mmiss[:3]}; 지금 영상·max_side {a.motion_max_side} 기준) → 멈춤", flush=True); return 2
    mine = set(st)
    hit = {f: sorted(c & mine) for f, c in COLLIDE.items() if c & mine}
    if hit:   # 서로 다른 영상이 같은 이름 (stem) 으로 겹치면 값을 이름으로 못 맞춤 (Codex r5)
        _invalidate(outs)
        print(f"[tvjs] {a.name}: 입력 파일에서 서로 다른 영상이 같은 이름으로 겹침 {hit} → 멈춤", flush=True)
        return 2
    vrows, rows, summ = analyse(a.name, vids, sc, svs, pc, ks, wm, mo, label, scene, a.n_boot, a.seed, a.boot_batch)
    summ["verified"] = bool(a.clips_manifest); summ["family"] = family; summ["excluded_short"] = excluded; summ["video_stems"] = sorted(stem(v) for v in vids)
    # 원본 영상 sha (clips manifest 의 src_sha) 와 장면: 이름이 바뀐 같은 영상·같은 장면도 겹침으로 (Codex batch r15)
    summ["src_shas"] = sorted({man[v]["src_sha"] for v in vids if a.clips_manifest and man.get(v, {}).get("src_sha")}) if a.clips_manifest else []
    summ["scenes"] = sorted({f"{family}:{scene[v]}" for v in vids if scene.get(v) is not None})
    vcols = list(vrows[0].keys())
    _write_csv(outs[1], vrows, vcols)
    _write_csv(outs[0], rows, ROW_COLS)
    _atomic(outs[2], lambda f: json.dump({"definition": DEFINITION, "summary": summ, "rows": rows}, f, indent=1, ensure_ascii=False))
    _atomic(cp, lambda f: json.dump(conf, f, indent=1))
    print(f"[tvjs] {a.name}: {summ['n']} 영상 → {a.out_dir}", flush=True)
    return 0


# ---------------------------------------------------------------- DB 묶음 표
def cmd_table(a):
    _invalidate([os.path.join(a.out_dir, f) for f in ("truncated_vjs_beats_full_vjs.csv", "truncated_vjs_beats_full_vjs.json")])
    allrows, summ = [], {}
    if len({os.path.realpath(d) for d in a.db_dirs}) != len(a.db_dirs):   # Codex batch r17
        print("[tvjs] --db_dirs 에 같은 폴더가 두 번 → 표 안 씀", flush=True); return 2
    for d in a.db_dirs:
        p = os.path.join(d, "truncvjs_metrics.json")
        if not os.path.exists(p):
            print(f"[tvjs] {p} 없음 → 그 DB 의 db 단계를 이어서", flush=True)
            return 3
        j = json.load(open(p, encoding="utf-8"))
        if j["summary"]["db"] in summ:
            print(f"[tvjs] DB 이름 {j['summary']['db']} 이 두 번 → 표 안 씀", flush=True); return 2
        summ[j["summary"]["db"]] = j["summary"]; allrows += j["rows"]
    # 선택 편향 방지: select_db 에서 Δρ 최대 k 를 고르고, 다른 DB 는 그 k 하나를 보정 없이 검정
    if not summ.get(a.select_db, {}).get("verified", False):   # 검증 안 된 DB 로 k 를 고르지 않음 (Codex batch r18)
        print(f"[tvjs] k 를 고를 DB '{a.select_db}' 가 검증 묶음 없이 분석됨 → 표 안 씀", flush=True); return 3
    sel = [r for r in allrows if r["db"] == a.select_db and r["score"].startswith("Top-") and r.get("d_rho") is not None]
    if not sel:   # 고를 수 없으면 독립 DB 검정이 빠진 표가 됨 → 멈춤 (Codex r1)
        print(f"[tvjs] k 를 고를 DB '{a.select_db}' 의 Top-k Δρ 가 없음 (DB 이름·입력 확인) → 표 안 씀", flush=True)
        return 3
    sel_score = max(sel, key=lambda r: r["d_rho"])["score"]
    lack = sorted(d for d in summ if d != a.select_db and not any(r["db"] == d and r["score"] == sel_score for r in allrows))
    if lack:   # 고른 k 가 없는 검증 DB → 그 검정이 빠진 표가 됨 (Codex sv r2)
        print(f"[tvjs] 고른 k ({sel_score}) 의 행이 없는 DB {lack} (DB 마다 --ks 를 같게) → 표 안 씀", flush=True)
        return 3
    sel_fam = summ[a.select_db].get("family", a.select_db)
    for r in allrows:
        r["selected_k"] = sel_score
        r["is_selected"] = int(r["score"] == sel_score) if sel_score else None
        fam = summ[r["db"]].get("family", r["db"])
        # 고른 DB 와 같은 영상 (이름) 이 하나라도 겹치면 원천이 같은 것으로 (생성 DB 를 잘못 가리킨 경우 등; Codex batch r13)
        if r["db"] != a.select_db and any(set(summ[r["db"]].get(k, [])) & set(summ[a.select_db].get(k, [])) for k in ("video_stems", "src_shas", "scenes")):
            fam = sel_fam
        # 고른 DB 와 같은 원천 data (예 intphys2 · intphys2_pairs 는 장면이 겹칠 수 있음) 는 독립 검정이 아님 (Codex r3)
        r["sel_role"] = "select" if r["db"] == a.select_db else ("same_family" if fam == sel_fam else ("unverified" if not summ[r["db"]].get("verified") else "test"))
        r["sig_holm_boot0"] = None if r.get("holm_p_boot0") is None else int(r["holm_p_boot0"] < 0.05 and (r.get("d_rho") or 0) > 0)
        r["sig_holm_pair"] = None if r.get("holm_p_pair_perm") is None else int(r["holm_p_pair_perm"] < 0.05 and (r.get("d_pair_acc") or 0) > 0)   # 방향 = 정답률 차 (Σd 와 같은 부호; Codex sv r7)
        r["sig_sel_boot0"] = (int(r["p_boot0"] < 0.05 and (r.get("d_rho") or 0) > 0) if r["score"] == sel_score and r["sel_role"] == "test"
                             and r.get("p_boot0") is not None else None)
    cols = ROW_COLS[:2] + ["is_selected", "sel_role", "sig_sel_boot0", "sig_holm_boot0", "sig_holm_pair"] + ROW_COLS[2:]
    _write_csv(os.path.join(a.out_dir, "truncated_vjs_beats_full_vjs.csv"), allrows, cols)
    _atomic(os.path.join(a.out_dir, "truncated_vjs_beats_full_vjs.json"),
            lambda f: json.dump({"definition": DEFINITION, "select_db": a.select_db, "selected_k": sel_score, "dbs": summ, "rows": allrows},
                                f, indent=1, ensure_ascii=False))
    print(f"[tvjs] 표 {len(allrows)} 행 ({len(summ)} DB, 고른 k = {sel_score} @ {a.select_db}) → {a.out_dir}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("motion"); s.add_argument("--list", required=True); s.add_argument("--videos_dir", required=True); s.add_argument("--out", required=True)
    s.add_argument("--batch_size", type=int, default=8, help="동시에 읽는 영상 수 (process)"); s.add_argument("--max_side", type=int, default=128)
    s.add_argument("--clips_manifest", default=""); s.add_argument("--exclude_short", type=int, default=0, choices=[0, 1], help="짧은 구간 영상은 건너뜀 (db 의 --exclude_short 와 같게)")
    s.add_argument("--scores_dir", default="", help="VJS 측정 폴더 (주면 score 행의 short·eof_filled 도 짧은 구간으로)")
    s = sub.add_parser("db"); s.add_argument("--name", required=True); s.add_argument("--scores_dir", required=True); s.add_argument("--videophy", required=True)
    s.add_argument("--out_dir", required=True); s.add_argument("--list", default=""); s.add_argument("--wmreward", default=""); s.add_argument("--motion", default="")
    s.add_argument("--ks", default="1,2,4,8,16"); s.add_argument("--n_boot", type=int, default=10000); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--boot_batch", type=int, default=1000, help="bootstrap 을 한 번에 계산하는 수 (메모리)")
    s.add_argument("--family", default="", help="같은 원천 data 묶음 이름 (k 를 고른 DB 와 같은 묶음이면 독립 검정이 아님; 기본 = name 의 '_' 앞)")
    s.add_argument("--expect_n", type=int, default=0, help="영상 수가 이와 다르면 exit 2 (0 = 검사 안 함)")
    s.add_argument("--expect_pairs", type=int, default=0, help="짝 (장면) 수가 이와 다르면 exit 2 (0 = 검사 안 함)")
    s.add_argument("--clips_manifest", default="", help="PC 를 잰 구간 영상의 clips.json (주면 모든 영상 구간 기록 필수, 짧은 구간은 멈춤)")
    s.add_argument("--exclude_short", type=int, default=0, choices=[0, 1], help="짧은 구간 영상 (짝이면 장면째) 을 빼고 분석 (summary.excluded_short)")
    s.add_argument("--motion_max_side", type=int, default=128, help="motion 단계의 --max_side 와 같아야 (다른 설정 줄은 안 씀)")
    s.add_argument("--motion_clips_dir", default="", help="움직임을 잰 영상 폴더 (주면 motion 줄의 src = 지금 영상 sha 인 줄만 씀)")
    s.add_argument("--wm_clips_dir", default="", help="WMReward 를 잰 영상 폴더 (주면 행의 video_fp = 지금 영상 지문인 행만 씀)")
    s.add_argument("--video_sha", default="", help="fp 단계의 video_sha.json (주면 구간 영상의 원본 = VJS 를 잰 원본인지)")
    s.add_argument("--unverified", type=int, default=0, choices=[0, 1], help="검증 묶음 없이 분석 (summary.verified=false; table 의 독립 검증 칸·k 고르기에서 뺌)")
    s.add_argument("--videophy_record", default="", help="videophy_eval 의 <record>/videophy_pc.csv (표의 PC = 이 실행의 공식 출력인지)")
    s.add_argument("--videophy_fp", default="", help="videophy_eval 의 <record>/videophy_fingerprint.json (주면 PC 를 낸 영상 sha = 지금 구간 영상인지)")
    s.add_argument("--full_rtol", type=float, default=1e-4, help="measure score 대 sv 로 다시 계산한 full VJS 허용 상대 차")
    s = sub.add_parser("table"); s.add_argument("--db_dirs", nargs="+", required=True); s.add_argument("--select_db", default="openvid")
    s.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    _out_ok(a.out if a.cmd == "motion" else a.out_dir)
    if a.cmd == "db":   # 입력을 읽다 예외가 나도 옛 결과가 남아 table 이 읽지 않게 (Codex sv r9)
        try:
            return cmd_db(a)
        except BaseException:
            _invalidate(_outs(a.out_dir))
            raise
    return {"motion": cmd_motion, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
