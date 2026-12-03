"""VJS 의 leading singular value 분석 (GT [보조 실험], 2026-11-20): 앞쪽 singular value 몇 개까지 물리 정보가 많은지.

  python -m utils_local.physical_aware.sgv_order pick  --dataset intphys2|openvid --data_root <…> --n 10 --seed 0 --out <record>/list.csv
  python -m utils_local.physical_aware.sgv_order fp    --list <list.csv> --data_root <…> --out <record>/video_sha.json
  python -m utils_local.physical_aware.sgv_order clip  --list <list.csv> --data_root <…> --scores_dir <measure out> --out_dir <record>/clips
  python -m utils_local.physical_aware.sgv_order table --list <list.csv> --scores_dir <measure out> --videophy <videophy_per_video.csv>
         --ks 1,2,4,8,16,32,64,128 --out_dir <eval> [--ndcg_k 3]

pick: 영상 n 개와 caption. VideoPhy 공식 prompt 에서 PC 는 "Does this video follow the physical laws?" 로 caption 을 쓰지 않고, caption 은 SA 에만 쓰임
      (utils_local/third_party/VideoREPA/evaluation/videophy/utils/prepare_data.py; Codex r4). 이 실험의 표는 PC 만 씀.
  openvid  = <data_root>/pilot_clips/*.mp4 를 이름 순 앞 n 개, caption = <data_root>/OpenVid-1M.csv 의 caption (공식 caption).
             --openvid_pool jepa_sample: <data_root>/jepa_sample/sample_seed=0.csv (공식 caption·길이) 에서 길이 ≥ --min_seconds 인 것 중 seed 무작위 n 개.
  intphys2 = <data_root>/metadata.csv 에서 type (1_Possible·2_Impossible) 마다 n/2 개 (seed 고정 무작위), caption 은 IntPhys 2 에 없으므로
             metadata 로 만든 고정 틀: "A rendered 3D scene from the {game_name} test of object {condition} ({env})." (SA 에만 들어가고 PC 표에는 영향 없음).
             --pairs 1: 장면 n 개 × 같은 pair 번호의 Possible·Impossible 짝 (영상 2n; list 에 scene 열) — truncated VJS 실험의 짝 정답률용.
             --one_per_scene 1: 장면 (SceneIndex, 변형 4 개) n 개를 seed 무작위로 골라 장면마다 변형 하나 (같은 층화 수; 순위 상관의 독립 관측).
fp:   원본 영상 sha256 을 처음에 적고, 다시 돌릴 때 다르면 exit 2 (재개 때 바뀐 영상의 옛 VJS 와 새 PC 를 섞지 않게; Codex r3).
clip: VJS 가 실제로 본 구간 (measure scores.jsonl 의 frames = native index, 가장 앞 ~ 가장 뒤) 을 native fps 그대로 잘라 mp4 (libx264 crf 18 yuv420p)
      로 씀 → VideoPhy PC 가 VJS 와 같은 시간 구간을 봄 (Codex r3: 영상 전체 대 가운데 T/fps 초 차이 제거). 다시 인코딩하므로 화소는 원본과 아주 조금 다름.
      clips.json 에 영상마다 원본 sha·구간을 적고, 같은 것은 건너뜀 (tmp → rename).
table: 영상마다 full VJS (= measure 의 score = Σ_i log max(σ_i, 1e-6), 모든 singular value) 와 근사 top-k VJS (S_k = Σ_{i≤k} log max(σ_i, 1e-6),
  sv/<id>.npy 를 내림차순으로) 를 PC 순서와 비교. 순서 비교 metric (영상 n 개, 같은 값은 평균 순위):
    Kendall τ_b, Spearman ρ  — EvalCrafter (Liu et al., CVPR 2024) 의 사람 평가 정렬, VideoScore (He et al., EMNLP 2024) 의 metric 대 사람 상관에서 쓰는 순위 상관
    NDCG@k (Järvelin & Kekäläinen, TOIS 2002) — 위쪽 (PC 가 높은 영상) 순서를 더 무겁게 (relevance = PC 를 0–1 로 다시 맞춘 값)
  출력 (tmp → rename): sgv_order.csv (행 = full_vjs · approx_top{k}, 열 = n · kendall_tau_b · p · spearman_rho · p · ndcg@k),
  sgv_order.json (같은 값 + 영상별 값), sgv_videos.csv (영상별 PC·full VJS·S_k). 값이 빠진 영상이 있으면 쓰지 않고 exit 3.
"""
import argparse
import csv
import json
import math
import os
import random
import sys

import numpy as np
from scipy import stats

from utils_local.jepa_score import sv_trunc as _svt

EPS = _svt.EPS


def _atomic(path, write):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        write(f)
    os.replace(tmp, path)


def cmd_pick(a):
    if a.dataset == "openvid" and a.openvid_pool == "jepa_sample":
        # 2026-11-24 (A6000 100 개): pilot_clips 가 20 개뿐 → jepa_sample (OpenVid 1000 개, 공식 caption·fps·길이 = sample_seed=0.csv)
        # 에서 길이 ≥ --min_seconds 인 것 중 seed 고정 무작위 n 개 (후보는 파일 이름 순으로 정렬한 뒤 뽑음 → 같은 seed 면 같은 목록)
        meta = list(csv.DictReader(open(os.path.join(a.data_root, "jepa_sample", "sample_seed=0.csv"), newline="", encoding="utf-8")))
        cand = sorted({m["video"]: m for m in meta if float(m["seconds"]) >= a.min_seconds
                       and os.path.exists(os.path.join(a.data_root, "jepa_sample", m["video"]))}.values(), key=lambda m: m["video"])
        if a.exclude:   # 2026-11-29 (V-JEPA proxy 보류 영상): 이미 쓴 목록 (video 열, jepa_sample/<이름>) 의 영상은 후보에서 뺌. 없으면 전과 같은 목록
            used = {os.path.basename(r["video"]) for r in csv.DictReader(open(a.exclude, newline="", encoding="utf-8"))}
            if not used:
                raise SystemExit(f"[sgv] --exclude 목록이 비었음: {a.exclude}")
            cand = [m for m in cand if os.path.basename(m["video"]) not in used]
        rows = [(os.path.join("jepa_sample", m["video"]), m["caption"].strip(), "") for m in random.Random(a.seed).sample(cand, min(len(cand), a.n))]
    elif a.dataset == "openvid":
        clips = sorted(f for f in os.listdir(os.path.join(a.data_root, "pilot_clips")) if f.endswith(".mp4"))[: a.n]
        want, caps = set(clips), {}
        with open(os.path.join(a.data_root, "OpenVid-1M.csv"), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["video"] in want:
                    caps[r["video"]] = r["caption"].strip()
        rows = [(os.path.join("pilot_clips", c), caps.get(c, ""), "") for c in clips]
    elif a.pairs:
        # 2026-11-25 (truncated VJS 실험 비교 B): 장면 n 개 × 같은 pair 번호의 Possible·Impossible 짝 2 개 = 영상 2n 개.
        # IntPhys 2 의 짝 (같은 장면·같은 pair 번호) 은 물리 사건만 다르게 만든 대조 영상 → 짝 안에서 Possible 을 더 높게 매기는지 (짝 정답률).
        # 장면은 seed 무작위, pair 번호 1·2 는 반씩 (n//2 + n%2 개가 1) 을 seed 무작위로 배정. list 에 scene 열 (SceneIndex) 을 더함.
        rng = random.Random(a.seed)
        meta = list(csv.DictReader(open(os.path.join(a.data_root, "metadata.csv"), newline="", encoding="utf-8")))
        scenes = {}
        for m in meta:
            scenes.setdefault(m["SceneIndex"], {})[m["type"]] = m
        keys = sorted((k for k, v in scenes.items() if len(v) == 4), key=int)
        if len(keys) < a.n:
            raise SystemExit(f"[sgv] 변형 4 개가 다 있는 장면이 {len(keys)} 개 (< {a.n})")
        idxs = ["1"] * (a.n - a.n // 2) + ["2"] * (a.n // 2)
        rng.shuffle(idxs)
        rows = []
        for k, idx in zip(rng.sample(keys, a.n), idxs):
            for plaus in ("Possible", "Impossible"):
                m = scenes[k][f"{idx}_{plaus}"]
                rows.append((m["file_name"], f"A rendered 3D scene from the {m['game_name']} test of object {m['condition']} ({m['env']}).",
                             m["type"], k))
    elif a.one_per_scene:
        # 2026-11-24 (Codex n100 r1 MAJOR): 같은 장면 (SceneIndex; 장면마다 1_·2_ × Possible·Impossible 4 변형) 의 변형을 여러 개 뽑으면
        # 순위 상관 검정이 독립 관측이 아님 → 장면 n 개를 seed 무작위로 고르고 장면마다 변형 하나. 변형 종류 수는 아래 층화와 같게
        # (타당 n//2 · 위반 n−n//2, 그 안에서 pair 번호 반씩), 어느 장면이 어느 변형인지는 seed 무작위.
        rng = random.Random(a.seed)
        meta = list(csv.DictReader(open(os.path.join(a.data_root, "metadata.csv"), newline="", encoding="utf-8")))
        scenes = {}
        for m in meta:
            scenes.setdefault(m["SceneIndex"], {})[m["type"]] = m
        keys = sorted((k for k, v in scenes.items() if len(v) == 4), key=int)
        if len(keys) < a.n:
            raise SystemExit(f"[sgv] 변형 4 개가 다 있는 장면이 {len(keys)} 개 (< {a.n})")
        types = []
        for plaus, n_g in (("Possible", a.n // 2), ("Impossible", a.n - a.n // 2)):
            for j, idx in enumerate(("1", "2")):
                types += [f"{idx}_{plaus}"] * (n_g // 2 + (j < n_g % 2))
        rng.shuffle(types)
        rows = []
        for k, t in zip(rng.sample(keys, a.n), types):
            m = scenes[k][t]
            rows.append((m["file_name"], f"A rendered 3D scene from the {m['game_name']} test of object {m['condition']} ({m['env']}).", m["type"], k))
    else:
        rng = random.Random(a.seed)
        meta = list(csv.DictReader(open(os.path.join(a.data_root, "metadata.csv"), newline="", encoding="utf-8")))
        rows = []
        # 타당·위반을 n//2 · n−n//2 로, 그 안에서 pair 번호 (1_·2_) 를 반씩 (pair 번호와 타당성이 묶이지 않게; Codex r1)
        for plaus, n_g in (("Possible", a.n // 2), ("Impossible", a.n - a.n // 2)):
            for j, idx in enumerate(("1", "2")):
                n_t = n_g // 2 + (j < n_g % 2)
                g = sorted((m for m in meta if m["type"] == f"{idx}_{plaus}"), key=lambda m: m["file_name"])
                for m in rng.sample(g, min(len(g), n_t)):
                    cap = f"A rendered 3D scene from the {m['game_name']} test of object {m['condition']} ({m['env']})."
                    rows.append((m["file_name"], cap, m["type"], m["SceneIndex"]))   # scene 기록 (같은 장면 변형이 섞일 수 있음; Codex sv r3)
    miss = [r[0] for r in rows if not r[1]]
    if miss:
        raise SystemExit(f"[sgv] caption 이 없는 영상: {miss[:3]} … (OpenVid csv 를 확인)")
    if len(rows) < a.n:
        raise SystemExit(f"[sgv] 영상이 {len(rows)} 개 (< {a.n})")
    head = ["video", "caption", "label"] + (["scene"] if rows and len(rows[0]) == 4 else [])
    _atomic(a.out, lambda f: (csv.writer(f).writerow(head), csv.writer(f).writerows(rows)))
    print(f"[sgv] {a.dataset}: {len(rows)} 영상 → {a.out}")
    return 0


def _sha(path, bs=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def _list(a):
    vids = [r["video"] for r in csv.DictReader(open(a.list, newline="", encoding="utf-8"))]
    base = [os.path.basename(v) for v in vids]
    if len(set(base)) != len(base):
        raise SystemExit("[sgv] 목록의 영상 파일 이름이 겹침 (VideoPhy caption 은 파일 이름으로 맞춤)")
    try:
        _svt.check_sv_names(vids)   # sv 파일 이름 겹침 (Codex db100 r3)
    except ValueError as e:
        raise SystemExit(f"[sgv] {e}")
    return vids


def cmd_fp(a):
    """원본 영상 sha256 을 기록 (처음) · 대조 (다시). 다르면 exit 2."""
    cur = {v: _sha(os.path.join(a.data_root, v)) for v in _list(a)}
    if os.path.exists(a.out):
        old = json.load(open(a.out, encoding="utf-8"))
        diff = sorted(v for v in cur if old.get(v) != cur[v])
        if diff or set(old) != set(cur):
            print(f"[sgv] 원본 영상이 처음 잰 것과 다름 {len(diff)} 개 ({diff[:2]} …) 또는 목록이 다름 → 섞지 않고 멈춤", flush=True)
            return 2
        return 0
    _atomic(a.out, lambda f: json.dump(cur, f, indent=1))
    return 0


def read_frames_used(d):
    """VJS 구간 = score 가 유한한 (성공한) 행의 frames 만 (read_scores 와 같은 행; Codex sv r5). 같은 영상의 성공 행끼리 구간이 다르면 멈춤."""
    out = {}
    for fn in sorted(os.listdir(d)):
        if fn.startswith("scores") and fn.endswith(".jsonl"):
            for line in open(os.path.join(d, fn), encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sc = r.get("score") if isinstance(r, dict) else None
                if not (isinstance(sc, (int, float)) and math.isfinite(sc)) or not r.get("frames") or not r.get("native_fps"):
                    continue
                w = (int(min(r["frames"])), int(max(r["frames"])), float(r["native_fps"]))
                if out.setdefault(r["id"], w) != w:
                    raise SystemExit(f"[sgv] {r['id']}: 성공한 VJS 행끼리 구간이 다름 {out[r['id']]} · {w} → 섞지 않고 멈춤")
    return out


def write_clip(src, dst, lo, hi, fps, allow_short=False):
    """src 의 native frame lo..hi 를 fps 로 dst (mp4, libx264 crf 18 yuv420p) 에. tmp → rename."""
    import av
    from fractions import Fraction
    from utils_local.jepa_score.videos import to_rgb
    tmp = f"{dst}.tmp.{os.getpid()}.mp4"
    n = 0
    with av.open(src) as ic, av.open(tmp, "w") as oc:
        ist = ic.streams.video[0]
        ost = oc.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        ost.width, ost.height, ost.pix_fmt = ist.codec_context.width, ist.codec_context.height, "yuv420p"
        ost.width -= ost.width % 2; ost.height -= ost.height % 2
        ost.options = {"crf": "18"}
        for i, fr in enumerate(ic.decode(ist)):
            if i < lo:
                continue
            if i > hi:
                break
            img = np.ascontiguousarray(to_rgb(fr)[: ost.height, : ost.width])   # measure 와 같은 RGB 변환 (Codex r4)
            for pkt in ost.encode(av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")):
                oc.mux(pkt)
            n += 1
        for pkt in ost.encode():
            oc.mux(pkt)
    if n != hi - lo + 1 and not allow_short:   # 영상이 hi 전에 끝나면 VJS 와 PC 구간이 달라짐 (Codex sv r2)
        os.remove(tmp)
        raise RuntimeError(f"구간 frame 이 모자람: {src} [{lo}, {hi}] 에서 {n} 개 (--allow_short 1 이면 기록하고 계속)")
    if n == 0:
        os.remove(tmp)
        raise RuntimeError(f"구간 frame 이 없음: {src} [{lo}, {hi}]")
    os.replace(tmp, dst)
    return n


def cmd_clip(a):
    """VJS 가 본 구간을 잘라 VideoPhy 입력으로. 구간을 모르는 영상 (VJS 아직) 이 있으면 exit 3."""
    vids = _list(a)
    used = read_frames_used(a.scores_dir)
    miss = [v for v in vids if v not in used]
    if miss:
        print(f"[sgv] VJS 구간 (frames) 을 모르는 영상 {len(miss)} 개 ({miss[:2]} …) → 앞 단계를 같은 명령으로 이어서", flush=True)
        return 3
    os.makedirs(a.out_dir, exist_ok=True)
    mp = os.path.join(a.out_dir, "clips.json")
    man = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    for v in vids:
        lo, hi, fps = used[v]
        src = os.path.join(a.data_root, v); dst = os.path.join(a.out_dir, os.path.basename(v))
        want = {"src_sha": _sha(src), "lo": lo, "hi": hi, "fps": fps, "codec": "libx264 crf 18 yuv420p", "rgb": "jepa_score.videos.to_rgb"}
        old = man.get(v, {})
        if os.path.exists(dst) and {k: old.get(k) for k in want} == want:
            # 이어 하기: 만든 구간 영상의 sha 도 대조 (Codex sv r2). 옛 manifest (out_sha 없음) 는 믿지 않고 원본에서 다시 만듦 (Codex sv r4)
            if not a.allow_short and (old.get("short") or (old.get("n_frames") is not None and old["n_frames"] != hi - lo + 1)):
                raise RuntimeError(f"예전에 --allow_short 1 로 만든 짧은 구간 영상: {dst} → 확인 뒤 --allow_short 1 로 다시 (Codex sv r3)")
            if old.get("out_sha") is not None and old["out_sha"] == _sha(dst):
                continue
            print(f"[sgv] 구간 영상의 sha 가 없거나 기록과 다름 → 원본에서 다시 만듦: {dst}", flush=True)
        want["n_frames"] = write_clip(src, dst, lo, hi, fps, allow_short=bool(a.allow_short))
        want["short"] = int(want["n_frames"] != hi - lo + 1)
        want["out_sha"] = _sha(dst)
        man[v] = want
        _atomic(mp, lambda f: json.dump(man, f, indent=1))
    print(f"[sgv] 구간 영상 {len(vids)} 개 → {a.out_dir}", flush=True)
    return 0


def read_scores(d):
    out = {}
    for fn in sorted(os.listdir(d)):
        if fn.startswith("scores") and fn.endswith(".jsonl"):
            for line in open(os.path.join(d, fn), encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("score") is not None and math.isfinite(r["score"]):
                    out[r["id"]] = float(r["score"])
    return out


def sv_file(d, vid):
    return _svt.sv_file(d, vid)


def approx(sv, k):
    """근사 top-k VJS = 공유 함수 utils_local.jepa_score.sv_trunc.truncated_vjs (2026-11-25 이동; 같은 계산)."""
    return _svt.truncated_vjs(sv, k, EPS)


def ndcg(pred, rel, k):
    """pred·rel: 같은 순서의 값 목록. pred 내림차순 앞 k 의 DCG / rel 내림차순 앞 k 의 DCG.
    pred 동점은 그 동점 묶음 안 순서의 기대값 (묶음 평균 gain × 그 자리 discount; McSherry & Najork, ECIR 2008) — 입력 순서에 안 묶임 (Codex r1)."""
    k = min(k, len(rel))
    gain = lambda r: (2 ** r) - 1
    disc = [1 / math.log2(j + 2) for j in range(len(rel))]
    groups = {}
    for p_, r_ in zip(pred, rel):
        groups.setdefault(p_, []).append(gain(r_))
    dcg, pos = 0.0, 0
    for p_ in sorted(groups, reverse=True):
        g = groups[p_]; m = sum(g) / len(g)
        dcg += m * sum(disc[j] for j in range(pos, min(pos + len(g), k)))
        pos += len(g)
        if pos >= k:
            break
    ideal = sorted((gain(r) for r in rel), reverse=True)[:k]
    idcg = sum(g * disc[j] for j, g in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else None


def compare(pred, pc, ndcg_k):
    kt = stats.kendalltau(pred, pc, variant="b"); sp = stats.spearmanr(pred, pc)
    lo, hi = min(pc), max(pc)
    rel = [(p - lo) / (hi - lo) if hi > lo else 0.0 for p in pc]
    f = lambda x: None if x is None or not math.isfinite(x) else float(x)
    return {"kendall_tau_b": f(kt.statistic), "kendall_p": f(kt.pvalue), "spearman_rho": f(sp.statistic), "spearman_p": f(sp.pvalue),
            f"ndcg@{ndcg_k}": ndcg(pred, rel, ndcg_k)}


def cmd_table(a):
    for fn in ("sgv_order.csv", "sgv_order.json", "sgv_videos.csv"):   # 실패한 다시 돌림의 결과로 옛 표를 오인하지 않게 (Codex r3·sv r9: 입력 읽기 전에)
        if os.path.exists(os.path.join(a.out_dir, fn)):
            os.remove(os.path.join(a.out_dir, fn))
    vids = _list(a)
    sc = read_scores(a.scores_dir)
    pc, src = {}, {}
    for r in csv.DictReader(open(a.videophy, newline="", encoding="utf-8")):
        try:
            v = float(r["pc"])
        except (KeyError, TypeError, ValueError):
            continue
        b = os.path.basename(r["video"])
        if src.setdefault(b, r["video"]) != r["video"]:   # 다른 경로의 같은 파일 이름 → 잘못 결합하지 않게 (Codex sv r1)
            print(f"[sgv] VideoPhy 표에서 다른 영상이 같은 파일 이름: {src[b]!r} · {r['video']!r} → 표를 쓰지 않음", flush=True)
            return 2
        pc[b] = v
    ks = sorted({int(x) for x in a.ks.split(",") if x.strip()})
    if not ks or ks[0] < 1 or a.ndcg_k < 1:
        raise SystemExit(f"[sgv] k 와 ndcg_k 는 1 이상 (ks={ks}, ndcg_k={a.ndcg_k})")
    rows, miss, bad = [], [], []
    for v in vids:
        f = sv_file(a.scores_dir, v)
        if v not in sc or os.path.basename(v) not in pc or not os.path.exists(f):
            miss.append(v); continue
        sv = np.load(f)
        p_v = pc[os.path.basename(v)]
        if sv.ndim != 1 or len(sv) < ks[-1] or not np.all(np.isfinite(sv)) or np.any(sv < 0) or not math.isfinite(p_v) or not 0.0 <= p_v <= 1.0:
            bad.append(f"{v} (sv {sv.shape}, PC {p_v})"); continue
        if abs(sc[v] - _svt.full_vjs(sv, EPS)) > 1e-4 * max(1.0, abs(sc[v])):   # score 와 sv 가 같은 측정인지 (Codex truncated r4)
            bad.append(f"{v} (score {sc[v]} ≠ sv 로 다시 계산 {_svt.full_vjs(sv, EPS)})"); continue
        rows.append({"video": v, "pc": pc[os.path.basename(v)], "full_vjs": sc[v], **{f"approx_top{k}": approx(sv, k) for k in ks}})
    if bad:
        print(f"[sgv] 값이 잘못된 영상 {len(bad)} 개: {bad[:2]} … (sv 는 1 차원·길이 ≥ 가장 큰 k·유한·0 이상, PC 는 0–1) → 표를 쓰지 않음", flush=True)
        return 2
    if miss:
        print(f"[sgv] full VJS·sv·PC 가 빠진 영상 {len(miss)} 개 ({miss[:2]} …) → 표를 쓰지 않음 (앞 단계를 같은 명령으로 이어서)", flush=True)
        return 3
    p = [r["pc"] for r in rows]
    res = {name: compare([r[name] for r in rows], p, a.ndcg_k) for name in ["full_vjs"] + [f"approx_top{k}" for k in ks]}
    # 같은 장면 영상이 여럿인 목록 (pick --pairs 1 의 scene 열) 은 영상 독립이 아님 → 영상 독립을 가정한 p 는 비움 (Codex truncated r3)
    scenes = [r.get("scene") for r in csv.DictReader(open(a.list, newline="", encoding="utf-8")) if r.get("scene")]
    if len(set(scenes)) < len(scenes):
        for v in res.values():
            v["kendall_p"] = v["spearman_p"] = None
    cols = ["proxy", "n", "kendall_tau_b", "kendall_p", "spearman_rho", "spearman_p", f"ndcg@{a.ndcg_k}"]
    _atomic(os.path.join(a.out_dir, "sgv_order.csv"),
            lambda f: (csv.writer(f).writerow(cols), csv.writer(f).writerows([[n, len(rows)] + [v[c] for c in cols[2:]] for n, v in res.items()])))
    _atomic(os.path.join(a.out_dir, "sgv_order.json"), lambda f: json.dump(
        {"definition": __doc__, "n": len(rows), "ks": ks, "eps": EPS, "ndcg_k": a.ndcg_k, "metrics": res, "videos": rows}, f, ensure_ascii=False, indent=1))
    vc = list(rows[0])
    _atomic(os.path.join(a.out_dir, "sgv_videos.csv"), lambda f: (csv.writer(f).writerow(vc), csv.writer(f).writerows([[r[c] for c in vc] for r in rows])))
    print(f"[sgv] 표 → {a.out_dir}/sgv_order.csv ({len(rows)} 영상, k = {ks})")
    return 0


def cmd_svcheck(a):
    """measure 는 scores.jsonl 에 있는 영상을 건너뛴다 → score 는 있는데 sv/ 가 없는 영상이 있으면 이어 하기로 채워지지 않음 (Codex r1). 있으면 exit 3."""
    vids = _list(a)
    sc = read_scores(a.scores_dir) if os.path.isdir(a.scores_dir) else {}
    bad = [v for v in vids if v in sc and not os.path.exists(sv_file(a.scores_dir, v))]
    if bad:
        print(f"[sgv] score 는 있는데 sv 가 없는 영상 {len(bad)} 개: {bad[:3]}", flush=True)
        return 3
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pick"); s.add_argument("--dataset", required=True, choices=["intphys2", "openvid"]); s.add_argument("--data_root", required=True)
    s.add_argument("--n", type=int, default=10); s.add_argument("--seed", type=int, default=0); s.add_argument("--out", required=True)
    s.add_argument("--openvid_pool", default="pilot", choices=["pilot", "jepa_sample"], help="openvid 후보: pilot_clips (이름 순 앞 n) · jepa_sample (seed 무작위)")
    s.add_argument("--exclude", default="", help="jepa_sample 후보에서 뺄 영상 목록 csv (video 열; 보류 영상 뽑기)")
    s.add_argument("--pairs", type=int, default=0, choices=[0, 1], help="intphys2: 장면 n 개 × 같은 pair 번호 Possible·Impossible 짝 (영상 2n, scene 열)")
    s.add_argument("--one_per_scene", type=int, default=0, choices=[0, 1], help="intphys2: 장면 (SceneIndex) 마다 변형 하나 (독립 관측)")
    s.add_argument("--min_seconds", type=float, default=0.0, help="jepa_sample 후보의 최소 길이 (초; VJS 창 T/fps)")
    s = sub.add_parser("table"); s.add_argument("--list", required=True); s.add_argument("--scores_dir", required=True); s.add_argument("--videophy", required=True)
    s.add_argument("--ks", default="1,2,4,8,16,32,64,128"); s.add_argument("--out_dir", required=True); s.add_argument("--ndcg_k", type=int, default=3)
    s = sub.add_parser("svcheck"); s.add_argument("--list", required=True); s.add_argument("--scores_dir", required=True)
    s = sub.add_parser("fp"); s.add_argument("--list", required=True); s.add_argument("--data_root", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("clip"); s.add_argument("--list", required=True); s.add_argument("--data_root", required=True)
    s.add_argument("--scores_dir", required=True); s.add_argument("--out_dir", required=True)
    s.add_argument("--allow_short", type=int, default=0, choices=[0, 1], help="영상이 구간 끝 전에 끝나도 (frame 모자람) 기록하고 계속")
    a = ap.parse_args(argv)
    if a.cmd == "pick" and a.n < 1:
        raise SystemExit("[sgv] --n 은 1 이상")
    if a.cmd == "pick" and a.pairs and a.one_per_scene:
        raise SystemExit("[sgv] --pairs 와 --one_per_scene 은 함께 못 씀")
    return {"pick": cmd_pick, "table": cmd_table, "svcheck": cmd_svcheck, "fp": cmd_fp, "clip": cmd_clip}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
