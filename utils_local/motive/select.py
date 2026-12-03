"""MOTIVE 학습 data 선택 (part C, 2026-11-29). 모든 규칙의 출력 = <out_dir>/{selected.csv (id 열 + rank …), selection.json}.

  python -m utils_local.motive.select motive --pool_grads <pool.npz> --query_grads <query.npz> --pool_list pool.csv --query_list queries.csv \
      --tau_pct 90 --frac 0.1 --out_dir <record/selection> [--name motive|motive_wo_motion_mask]
  python -m utils_local.motive.select random --pool_list pool.csv --frac 0.1 --seed 0 --out_dir <…>
  python -m utils_local.motive.select motion_mag --pool_list pool.csv --flow_dir <flow/<mode>> --frac 0.1 --out_dir <…>
  python -m utils_local.motive.select full --pool_list pool.csv --out_dir <…>
  python -m utils_local.motive.select voe --pool_list pool.csv --raw <…/vjepa_raw_v2> --video_root <dir> --frac 0.1 --out_dir <…>

motive: grads npz = {ids [N], G [N, D] f32, 행마다 L2 정규화, hp_fp} (utils_local.motive.grads merge). G_pool 은 pool.csv 의 id 순서로 맞춤 (빠진 id → 오류).
  확인 (Codex r1): pool·query npz 의 hp_fp (투영 seed·모델·t·mask 등 gradient 조건) 가 둘 다 있고 같아야 함, query npz 의 id 집합 = --query_list
  (lists.py queries.csv) 의 id 집합 (merge 에서 빠진 query 가 있으면 멈춤), 유형별 개수 = queries.csv 의 유형별 개수 (그 옆 lists.json 이 있고
  short 가 없으면 유형마다 n_per_type 개인지도). 유형별 개수는 selection.json 의 "query_types" 에 기록.
  I = G_pool @ G_queryᵀ (cos; ‖g‖ ≈ 1 을 확인, 계산은 float64), τ_q = np.percentile(I[:, q], tau_pct) (query 마다, 선형 보간 = numpy 기본),
  votes_n = Σ_q 1[I[n, q] > τ_q], K = max(1, floor(frac·N + 0.5)) (반올림; Python round 의 짝수 반올림은 쓰지 않음),
  순위 = (votes 큰 순, mean_inf = 평균_q I[n, q] 큰 순, id 오름차순). 출력: selected.csv (id, rank, votes, mean_inf; 앞 K 개), votes.csv (전부 + selected 0/1),
  influence.npy (float32 [N, Q], 행 = pool.csv 순서, 열 = query npz 순서) + influence_ids.json {pool, query}.
  motive_wo_motion_mask arm 은 같은 code 에 --mask none 으로 만든 grads 를 넣고 --name 만 바꿈.
random: np.random.default_rng(seed).permutation(N) 의 앞 K 개, 순열 순서 그대로 (rank = 순열 안 자리).
motion_mag: <flow_dir>/<id>.npz 의 'mag_mean' (part B flow.py) 큰 순 앞 K 개, 동점은 id 오름차순.
full: pool 전부 (pool.csv 순서).
voe (2026-11-29 사용자 추가 arm "ours (VoE surprise)"): V-JEPA 2 predictor surprise 가 가장 낮은 K 개. 새 surprise code 를 만들지 않고 main table voe arm 의
  code 를 그대로 씀: 원자료 = utils_local.physical_aware.vjepa_proxy.extract --raw_ver v2 --data_root <video_root> --list pool.csv (pool 모드, 원본 가운데 4 초,
  24 fps 열), 점수 = vjepa_proxy.voe_bon.max_surprise (cfg s4f_c4·s4f_c8_24·s4f_c12 = 24 fps 열 간격 4) 와 같은 집계
  VoE = mean_c rank(−S_c)/N (pool 전체 안 순위; 클수록 덜 놀람 = plugins.voe_surprise 와 같은 식). VoE 큰 순 앞 K 개, 동점은 id 오름차순.
  원자료가 없거나 clip 내용 (sha256) 이 바뀐 id 가 있으면 멈춤 (extract 를 같은 명령으로 이어서). selected.csv (id, rank, voe, s4, s8, s12), voe_scores.csv (전부).
  영 gradient 행 (norm < 1e-12; part B 가 motion mask 가 전부 0 인 clip 을 영 벡터로 저장, npz 'zero_ids'; Codex r2·r3): cos 가 정의되지 않음 →
  pool 의 영 행은 선택 대상에서 명시적으로 제외 (τ 계산에서 빼고 votes −1, mean_inf 빈칸, selected 0, 순위 맨 뒤; K 는 pool 전체 N 기준이고
  유효 행이 K 보다 적으면 멈춤), query 의 영 행이 하나라도 있으면 멈춤 (유효 query 수가 줄어든 다수결 금지). ‖g‖ ≈ 1 확인은 0 이 아닌 행에만,
  영 행·zero_ids 는 목록 (pool.csv 순서) 으로 거른 뒤 셈. 수·id 는 selection.json 의 zero_pool·zero_query·zero_pool_ids.
  유형별 query 수 (Codex r3): --query_list (queries_valid.csv) 의 유형별 수 = 같은 폴더 queries.csv (lists 가 뽑은 것) 의 유형별 수 (lists.json 의 short 와
  무관). valid 단계에서 빠진 query 가 있으면 멈춤, --allow_query_loss 1 이면 경고하고 selection.json 의 query_loss 에 기록.
  출력 폴더는 ROOT/workdir 아래만 (motive.outpath.check_out; Codex r4).
  query 출처 (lists.json 의 query_source; 지금은 keyword = 논문 Veo-3 query 대체·미검수) 를 selection.json 에 기록.
  voe 는 condition.json 이 raw_ver v2·pool 모드·center_sec 4.0·섭동 없음인지 확인.
wmreward (2026-11-30 baseline arm, WMReward CVPR 2026): utils_local.motive.wmreward_pool 의 scores.csv (id, surprise = 공식 V-JEPA 2 surprise, 클수록 놀람)
  → surprise 가 가장 낮은 K (공식 BoN np.argmin 과 같은 방향), 동점 id 순. 모든 pool clip 에 유한 점수가 있어야 하고, scores 의 video_sha 가
  지금 pool 영상 (--video_root) 의 전체 sha256 과 같아야 하며, 옆 condition.json 이 있어야 함.
  wmreward·vjepa_feat 의 fingerprint 에는 rule 함수 source sha256 (rule_code_sha) 이 들어감 → code 가 바뀌면 같은 out_dir 에서 멈춤 (옛 rule 은 넣지 않음:
  이미 만든 7 arm 결과를 무효화하지 않게; Codex r2). query 목록 (motive·vjepa_feat) 은 queries.csv 와 id → motion_type 대응까지 같아야 함.
  motion_mag: npz 의 flow_mode 가 flow_dir 폴더 이름 (pair·track0·delta) 과 같아야 함 (전체 flow conf_fp 재검증은 남은 문제).
  --window ft (voe·wmreward·vjepa_feat, 2026-12-02): 점수 구간을 FT 가 쓰는 처음 81/16 초로 (--video_root = ft_window.py 의 ftwin_clips, --src_root = 원본).
  원자료 condition 은 pool_root = 그 ftwin_clips·center_sec 0 이어야 하고, ftwin_clips 의 지문이 fingerprint 에 들어감. 기본 center 는 옛 동작·옛 지문 그대로.
  voe·vjepa_feat·wmreward 공통 (Codex r1): pool 옆 lists.json 의 min_seconds ≥ 원자료·점수의 center_sec (4 초) 이어야 함 (아니면 멈춤; a6000_12h 는 5.06 s).
  vjepa_feat 는 pool·query 원자료 condition.json 의 모든 key 가 같아야 하고 (없으면 멈춤), condition.json 이 npz 보다 늦게 쓰였으면 경고. selected.csv (id, rank, surprise), scores_all.csv.
vjepa_feat (2026-11-30 baseline arm, MOTIVE Table 1 "V-JEPA embeddings: selects most representative videos of motion patterns using V-JEPA features";
  논문에 모델·layer·pooling·규칙 없음 → 내 해석, 고정·기록): V-JEPA 2 ViT-L (WMReward 이식판 encoder = target_encoder) 마지막 layer token 의
  layer_norm(target) 평균 = vjepa_proxy.extract v2 원자료의 feat_<key> [W, 8 tubelet, 1024] 를 window·tubelet 평균 → L2 정규화 = clip embedding.
  --feat_key 기본 feat_s4f: 가운데 4 초를 24 fps 로 고른 열의 간격 4 (= 6 fps; V-JEPA 2 사전학습 frame 간격에 가까움), 시간 순, window 16 frame 을 4 칸씩
  (24 frame 열에서 window 3 개 = 4 초 전체를 덮음; 가운데 frame 이 window 에 더 자주 들어감). 다른 key: feat_s3f/s5f (간격 3·5), _w1 (1 칸씩), *r (거꾸로).
  --mode query (기본): clip–query cos → query 마다 τ = tau_pct percentile 초과 표 → majority vote top K (동점 평균 cos·id) = motive 와 같은 집계.
  --mode centroid: query 없이 pool 평균 embedding (정규화) 과 cos 큰 순. 원자료는 raw_ok (v2·clip sha256) 로 확인, pool·query 원자료 조건 같아야 함.
  출력: selected.csv, scores.csv (전부 + selected), cos.npy [N, Q|1] + cos_ids.json.
selection.json = {rule, name, K, N, (Q, tau_pct), frac, seed, inputs (파일 sha256), fingerprint, outputs (산출물 sha256)} — 마지막에 씀 (완료 표시).
  같은 입력 (fingerprint 같음) 이고 rule 별 필수 산출물 (motive: selected.csv·votes.csv·influence.npy·influence_ids.json, voe: selected.csv·
  voe_scores.csv, 그 밖: selected.csv) 이 모두 있고 sha256 이 같으면 아무것도 안 함 (빠졌거나 바뀌면 다시 계산), 다른 입력이면 오류로 멈춤 (조용히 덮어쓰지 않음; 다른 --out_dir 을 쓰거나 옛 것을 옮김).
  모든 파일은 tmp → os.replace.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

NORM_TOL = 1e-3
ZERO_NORM = 1e-12
REQUIRED = {"motive": ("selected.csv", "votes.csv", "influence.npy", "influence_ids.json"), "voe": ("selected.csv", "voe_scores.csv"),
            "vjepa_feat": ("selected.csv", "scores.csv", "cos.npy", "cos_ids.json"), "wmreward": ("selected.csv", "scores_all.csv")}
FEAT_KEY = "feat_s4f"
FLOW_MODES = ("pair", "track0", "delta")
FT_SEC = 81 / 16
_WINDOW = None                                                # --window ft 일 때만 {"name": "ft", …}: fingerprint 에 더함 (None = 옛 지문 그대로)
_FT_ROOT = None                                               # --window ft 의 --video_root (ftwin_clips)


def rule_code_sha(*fns):
    """새 rule (wmreward·vjepa_feat) 의 fingerprint 에 넣는 code 지문 = 그 rule 이 쓰는 함수 source 의 sha256 (Codex r2). select.py 전체가 아니라
    함수 source 만 (docstring·다른 rule 수정으로 바뀌지 않게). 옛 rule (motive·random·motion_mag·full·voe) 은 넣지 않음 → 이미 만든 7 arm 의
    selection.json 을 무효화하지 않음 (남은 문제: 옛 rule 의 code 를 바꾸면 그 arm 의 out_dir 을 지우고 다시)."""
    import inspect
    return hashlib.sha256("\n".join(inspect.getsource(f) for f in fns).encode()).hexdigest()[:16]


def required(rule):
    return REQUIRED.get(rule, ("selected.csv",))


def outputs_sha(out_dir, rule):
    return {f: sha_file(os.path.join(out_dir, f)) for f in required(rule)}


def sha_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_ids(pool_list):
    with open(pool_list, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if "id" not in (rd.fieldnames or []):
            raise SystemExit(f"[motive.select] {pool_list} header 에 'id' 열이 없음 ({rd.fieldnames})")
        ids = [r["id"] for r in rd]
    if not ids or any(not i for i in ids):
        raise SystemExit(f"[motive.select] {pool_list}: id 목록이 비었거나 빈 id 가 있음")
    if len(set(ids)) != len(ids):
        raise SystemExit(f"[motive.select] {pool_list}: id 가 겹침")
    return ids


def n_select(frac, n):
    if not 0 < frac <= 1:
        raise SystemExit(f"[motive.select] --frac 는 (0, 1]: {frac}")
    return max(1, min(n, int(math.floor(frac * n + 0.5))))


def grads_hp(path):
    """npz 의 hp_fp (gradient 조건 지문; 없으면 None)."""
    z = np.load(path, allow_pickle=False)
    return str(z["hp_fp"].tolist()) if "hp_fp" in z else None


def read_queries(path):
    """queries.csv → (ids, {id: motion_type}, {type: 수}). 그 옆 lists.json 이 있고 short 가 없으면 유형마다 n_per_type 개인지 확인."""
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        miss = [c for c in ("id", "motion_type") if c not in (rd.fieldnames or [])]
        if miss:
            raise SystemExit(f"[motive.select] {path} header 에 {miss} 열이 없음 ({rd.fieldnames})")
        rows = list(rd)
    ids = [r["id"] for r in rows]
    if not ids or any(not i for i in ids) or len(set(ids)) != len(ids):
        raise SystemExit(f"[motive.select] {path}: query id 목록이 비었거나 빈 값·중복")
    types = {r["id"]: r["motion_type"] for r in rows}
    cnt = {}
    for r in rows:
        cnt[r["motion_type"]] = cnt.get(r["motion_type"], 0) + 1
    return ids, types, cnt


def query_loss(path, cnt, allow, types=None):
    """유형별 query 수 = lists 가 뽑은 수 (같은 폴더의 queries.csv; lists.json 의 short 와 무관, Codex r3). path 가 queries_valid.csv 처럼
    valid 단계 뒤 목록이면 빠진 query 가 있는지 봄 → 있으면 멈춤 (allow 면 경고 + 반환값을 selection.json 의 query_loss 에 기록).
    같은 폴더에 queries.csv 가 없거나 path 자신이면 {} (비교할 것 없음)."""
    src = os.path.join(os.path.dirname(os.path.abspath(path)), "queries.csv")
    if not os.path.isfile(src) or os.path.samefile(src, path):
        return {}
    _, src_types, want = read_queries(src)
    if types is not None:                                     # id → motion_type 대응도 같아야 함 (Codex r2: 수만 같고 id·유형이 바뀐 경우)
        bad = sorted(i for i, t in types.items() if src_types.get(i) != t)
        if bad:
            raise SystemExit(f"[motive.select] {path}: queries.csv 에 없거나 유형이 다른 query {len(bad)} 개 (예 {[(i, types[i], src_types.get(i)) for i in bad[:3]]})")
    lost = {t: want[t] - cnt.get(t, 0) for t in want if cnt.get(t, 0) != want[t]}
    extra = sorted(set(cnt) - set(want))
    if extra:
        raise SystemExit(f"[motive.select] {path}: queries.csv 에 없는 유형 {extra}")
    if lost:
        msg = f"[motive.select] {path}: valid 단계에서 빠진 query (유형 → 수) {lost} (lists 의 queries.csv 기준 {want})"
        if not allow:
            raise SystemExit(msg + " → 다수결이 유형 사이에 불균형해짐; 그래도 쓰려면 --allow_query_loss 1")
        print(msg + " (--allow_query_loss 1: 경고만, selection.json 에 기록)", flush=True)
    return lost


def load_grads(path, want_ids=None):
    """npz {ids, G} → (ids, G float64). want_ids 를 주면 그 순서로 (빠진 id → 오류). 행 norm ≈ 1 확인."""
    z = np.load(path, allow_pickle=False)
    if "ids" not in z or "G" not in z:
        raise SystemExit(f"[motive.select] {path}: key 'ids'·'G' 가 있어야 함 ({list(z.keys())})")
    ids = [str(x) for x in z["ids"].tolist()]
    G = np.asarray(z["G"], dtype=np.float64)
    if G.ndim != 2 or G.shape[0] != len(ids) or len(set(ids)) != len(ids):
        raise SystemExit(f"[motive.select] {path}: G {G.shape} 와 ids {len(ids)} 가 맞지 않거나 id 가 겹침")
    if not np.isfinite(G).all():
        raise SystemExit(f"[motive.select] {path}: G 에 NaN·Inf")
    rec = sorted(str(x) for x in np.atleast_1d(z["zero_ids"]).tolist()) if "zero_ids" in z else None
    if want_ids is not None:                                  # 목록 순서로 먼저 거름 → 영 행·zero_ids 는 목록 안에서만 셈 (Codex r3 minor)
        pos = {i: k for k, i in enumerate(ids)}
        miss = [i for i in want_ids if i not in pos]
        if miss:
            raise SystemExit(f"[motive.select] {path}: pool 목록의 id {len(miss)} 개가 없음 (예 {miss[:3]})")
        G = G[[pos[i] for i in want_ids]]
        ids = list(want_ids)
        if rec is not None:
            keep = set(ids); rec = [i for i in rec if i in keep]
    nrm = np.linalg.norm(G, axis=1)
    zero = nrm < ZERO_NORM                                    # mask 가 전부 0 인 clip = 영 벡터 (part B; influence 0)
    nz = np.where(~zero)[0]
    if len(nz) and np.abs(nrm[nz] - 1).max() > NORM_TOL:
        k = int(nz[np.argmax(np.abs(nrm[nz] - 1))])
        raise SystemExit(f"[motive.select] {path}: 행이 L2 정규화돼 있지 않음 (id {ids[k]} norm {nrm[k]:.6f})")
    zero_ids = [ids[k] for k in np.where(zero)[0]]
    if rec is not None and rec != sorted(zero_ids):
        raise SystemExit(f"[motive.select] {path}: zero_ids ({len(rec)}) 와 실제 영 벡터 행 ({len(zero_ids)}) 이 다름")
    return ids, G, zero_ids


def motive_rank(ids, I, tau_pct, excl=None):
    """I [N, Q] → (order (자리 목록, 순위 순), votes [N], mean_inf [N], tau [Q]). excl [N] bool = 제외할 pool 행 (영 gradient:
    cos 가 정의되지 않음) → τ 계산에서 빼고 votes −1, mean_inf NaN, 순위 맨 뒤 (그 안은 id 순)."""
    if not 0 <= tau_pct <= 100:
        raise SystemExit(f"[motive.select] --tau_pct 는 [0, 100]: {tau_pct}")
    excl = np.zeros(len(ids), bool) if excl is None else np.asarray(excl, bool)
    tau = np.percentile(I[~excl], tau_pct, axis=0)            # query 마다, 유효 pool 행만
    votes = (I > tau[None, :]).sum(axis=1).astype(np.int64)
    mean_inf = I.mean(axis=1)
    votes[excl] = -1; mean_inf = np.where(excl, np.nan, mean_inf)
    order = sorted(range(len(ids)), key=lambda n: (bool(excl[n]), -int(votes[n]), -float(np.nan_to_num(mean_inf[n])), ids[n]))
    return order, votes, mean_inf, tau


def _tmp(path):
    return f"{path}.tmp.{os.getpid()}"


def write_csv(path, cols, rows):
    t = _tmp(path)
    with open(t, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    os.replace(t, path)


def write_json(path, obj):
    t = _tmp(path)
    with open(t, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(t, path)


def fingerprint(d):
    if _WINDOW is not None:                                   # selection.json 에도 적히게 spec 자체에 넣음
        d["window"] = _WINDOW
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def check_done(out_dir, fp, rule):
    """selection.json 이 있으면: 같은 fp + rule 별 필수 산출물이 모두 있고 sha256 이 기록과 같음 → True (아무것도 안 함);
    같은 fp 인데 산출물이 빠졌거나 바뀜 → False (같은 입력이므로 다시 계산해 덮어씀); 다른 fp → 멈춤. selection.json 이 없으면 False."""
    jp = os.path.join(out_dir, "selection.json")
    if not os.path.exists(jp):
        return False
    old = json.load(open(jp))
    if old.get("fingerprint") == fp:
        rec = old.get("outputs") or {}
        bad = [f for f in required(rule) if not os.path.isfile(os.path.join(out_dir, f)) or rec.get(f) != sha_file(os.path.join(out_dir, f))]
        if not bad:
            print(f"[motive.select] 이미 끝남 (같은 입력): {out_dir}")
            return True
        print(f"[motive.select] 같은 입력인데 산출물이 없거나 바뀜 {bad} → 다시 계산", flush=True)
        return False
    raise SystemExit(f"[motive.select] {jp} 는 다른 입력·설정으로 만들어짐 (fingerprint {old.get('fingerprint')} ≠ {fp}, rule {old.get('rule')}/{old.get('name')}) "
                     f"→ 덮어쓰지 않고 멈춤 (다른 --out_dir 을 쓰거나 옛 폴더를 옮김)")


def _src_sha(query_list):
    p = os.path.join(os.path.dirname(os.path.abspath(query_list)), "queries.csv")
    return sha_file(p) if os.path.isfile(p) else None


def run_motive(a):
    ids = read_ids(a.pool_list)
    spec = {"rule": "motive", "name": a.name, "tau_pct": a.tau_pct, "frac": a.frac, "allow_query_loss": a.allow_query_loss,
            "inputs": {"pool_list": sha_file(a.pool_list), "pool_grads": sha_file(a.pool_grads), "query_grads": sha_file(a.query_grads),
                       "query_list": sha_file(a.query_list), "queries_src": _src_sha(a.query_list)}}
    fp = fingerprint(spec)
    if check_done(a.out_dir, fp, "motive"):
        return 0
    hp_p, hp_q = grads_hp(a.pool_grads), grads_hp(a.query_grads)
    if hp_p is None or hp_q is None or hp_p != hp_q:
        raise SystemExit(f"[motive.select] pool·query gradient 조건 (hp_fp) 이 없거나 다름: pool {hp_p} query {hp_q} → 같은 grads 설정으로 다시 만듦")
    want_q, qtypes, qcnt = read_queries(a.query_list)
    qloss = query_loss(a.query_list, qcnt, a.allow_query_loss, qtypes)
    _, Gp, zp_ids = load_grads(a.pool_grads, ids)
    qids, Gq, zq_ids = load_grads(a.query_grads)
    zp, zq = len(zp_ids), len(zq_ids)
    if zq:                                                    # 영 query 는 투표하지 못함 → 유효 query 수가 줄어든 다수결을 하지 않음 (Codex r3)
        raise SystemExit(f"[motive.select] query gradient 가 영 벡터 {zq} 개 (예 {zq_ids[:3]}) → 그 query 의 mask·grads 를 확인하고 다시")
    excl = np.isin(np.array(ids), np.array(zp_ids)) if zp else np.zeros(len(ids), bool)
    lj = os.path.join(os.path.dirname(os.path.abspath(a.query_list)), "lists.json")
    qsrc = json.load(open(lj, encoding="utf-8")).get("query_source", "unknown") if os.path.isfile(lj) else "unknown (lists.json 없음)"
    if set(qids) != set(want_q):
        miss, extra = sorted(set(want_q) - set(qids)), sorted(set(qids) - set(want_q))
        raise SystemExit(f"[motive.select] query gradient id 가 {a.query_list} 와 다름: 빠짐 {len(miss)} (예 {miss[:3]}), 목록 밖 {len(extra)} (예 {extra[:3]})")
    if Gp.shape[1] != Gq.shape[1]:
        raise SystemExit(f"[motive.select] 투영 차원이 다름: pool {Gp.shape[1]} query {Gq.shape[1]}")
    overlap = set(ids) & set(qids)
    if overlap:
        raise SystemExit(f"[motive.select] query 가 pool 안에 있음 {len(overlap)} 개 (예 {sorted(overlap)[:3]}) → lists.py 의 목록을 확인")
    K = n_select(a.frac, len(ids))                            # K 는 pool 전체 N 기준 (모든 arm 같은 K)
    if K > len(ids) - zp:                                     # percentile 전에 (Codex r1: 유효 행 0 이면 빈 배열 percentile)
        raise SystemExit(f"[motive.select] 유효 (영이 아닌) pool gradient {len(ids) - zp} 개 < K {K} → 영 gradient clip 을 확인")
    I = Gp @ Gq.T
    order, votes, mean_inf, tau = motive_rank(ids, I, a.tau_pct, excl)
    rank = {n: r + 1 for r, n in enumerate(order)}
    os.makedirs(a.out_dir, exist_ok=True)
    t = _tmp(os.path.join(a.out_dir, "influence.npy"))
    with open(t, "wb") as f:
        np.save(f, I.astype(np.float32))
    os.replace(t, os.path.join(a.out_dir, "influence.npy"))
    write_json(os.path.join(a.out_dir, "influence_ids.json"), {"pool": ids, "query": qids})
    write_csv(os.path.join(a.out_dir, "votes.csv"), ["id", "rank", "votes", "mean_inf", "selected"],
              [[ids[n], rank[n], int(votes[n]), "" if excl[n] else f"{mean_inf[n]:.9g}", int(rank[n] <= K and not excl[n])] for n in range(len(ids))])
    write_csv(os.path.join(a.out_dir, "selected.csv"), ["id", "rank", "votes", "mean_inf"],
              [[ids[n], r + 1, int(votes[n]), f"{mean_inf[n]:.9g}"] for r, n in enumerate(order[:K])])
    write_json(os.path.join(a.out_dir, "selection.json"),
               dict(spec, K=K, N=len(ids), Q=len(qids), hp_fp=hp_p, query_types=qcnt, tau=[float(x) for x in tau], tie_break="votes desc, mean_inf desc, id asc",
                    K_rule="max(1, floor(frac*N+0.5))", percentile="numpy linear", zero_pool=zp, zero_query=zq, zero_pool_ids=zp_ids, zero_rule="pool 영 gradient = 제외 (votes -1, 순위 맨 뒤); query 영 = 멈춤",
                    query_loss=qloss,
                    query_source=qsrc, fingerprint=fp, outputs=outputs_sha(a.out_dir, "motive")))
    print(f"[Done] motive.select {a.name}: K {K}/{len(ids)} (Q {len(qids)}, τ {a.tau_pct} pct, votes 최대 {int(votes.max())}) → {a.out_dir}")
    return 0


def run_simple(a):
    ids = read_ids(a.pool_list)
    spec = {"rule": a.cmd, "name": a.name or a.cmd, "inputs": {"pool_list": sha_file(a.pool_list)}}
    if a.cmd in ("random", "motion_mag"):
        spec["frac"] = a.frac
    if a.cmd == "random":
        spec["seed"] = a.seed
    if a.cmd == "motion_mag":
        mags = []
        for i in ids:
            p = os.path.join(a.flow_dir, i + ".npz")
            if not os.path.exists(p):
                raise SystemExit(f"[motive.select] flow 파일이 없음: {p}")
            z = np.load(p, allow_pickle=False)
            if "mag_mean" not in z:
                raise SystemExit(f"[motive.select] {p} 에 'mag_mean' 이 없음")
            fm = os.path.basename(os.path.normpath(a.flow_dir))
            if "flow_mode" in z.files and fm in FLOW_MODES and str(z["flow_mode"]) != fm:   # flow/<mode> 폴더와 npz 의 mode (Codex r2; 전체 conf_fp 는 남은 문제)
                raise SystemExit(f"[motive.select] {p}: flow_mode {str(z['flow_mode'])} ≠ 폴더 {fm}")
            m = float(np.asarray(z["mag_mean"]).reshape(()))
            if not math.isfinite(m):
                raise SystemExit(f"[motive.select] {p}: mag_mean 이 유한하지 않음 ({m})")
            mags.append(m)
        spec["inputs"]["mag_mean"] = hashlib.sha256(json.dumps([[i, m] for i, m in zip(ids, mags)]).encode()).hexdigest()
    fp = fingerprint(spec)
    if check_done(a.out_dir, fp, a.cmd):
        return 0
    N = len(ids)
    if a.cmd == "full":
        K, order = N, list(range(N))
    else:
        K = n_select(a.frac, N)
        if a.cmd == "random":
            order = [int(x) for x in np.random.default_rng(a.seed).permutation(N)[:K]]
        else:
            order = sorted(range(N), key=lambda n: (-mags[n], ids[n]))[:K]
    os.makedirs(a.out_dir, exist_ok=True)
    if a.cmd == "motion_mag":
        write_csv(os.path.join(a.out_dir, "selected.csv"), ["id", "rank", "mag_mean"], [[ids[n], r + 1, f"{mags[n]:.9g}"] for r, n in enumerate(order)])
    else:
        write_csv(os.path.join(a.out_dir, "selected.csv"), ["id", "rank"], [[ids[n], r + 1] for r, n in enumerate(order)])
    write_json(os.path.join(a.out_dir, "selection.json"), dict(spec, K=K, N=N, fingerprint=fp, outputs=outputs_sha(a.out_dir, a.cmd)))
    print(f"[Done] motive.select {a.cmd}: K {K}/{N} → {a.out_dir}")
    return 0


def run_voe(a):
    from scipy import stats
    from utils_local.physical_aware.vjepa_proxy.extract import file_sha, raw_ok, raw_path
    from utils_local.physical_aware.vjepa_proxy.voe_bon import CFGS, max_surprise
    with open(a.pool_list, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = read_ids(a.pool_list)
    vid = {r["id"]: r["video"] for r in rows}
    cond = os.path.join(a.raw, "condition.json")
    if not os.path.exists(cond):
        raise SystemExit(f"[motive.select] {cond} 없음 (vjepa_proxy.extract --raw_ver v2 를 먼저)")
    c = json.load(open(cond, encoding="utf-8"))
    if _WINDOW is not None:
        check_ft_raw(cond, c)
    elif c.get("raw_ver") != "v2" or "pool_root" not in c or c.get("perts") or c.get("center_sec") != 4.0:
        raise SystemExit(f"[motive.select] {cond}: v2 pool 모드·가운데 4 초·섭동 없음 원자료가 아님 "
                         f"(raw_ver {c.get('raw_ver')}, center_sec {c.get('center_sec')}, perts={c.get('perts')!r})")
    check_min_seconds(a.pool_list, c.get("center_sec"))
    S = {k: [] for k in CFGS}; miss = []; shas = []
    for i in ids:
        src = os.path.join(a.video_root, vid[i]); p = raw_path(a.raw, vid[i])
        sh = file_sha(src) if os.path.exists(src) else None
        if sh is None or not raw_ok(p, sh, "v2"):
            miss.append(i); continue
        shas.append([i, sh])
        with np.load(p, allow_pickle=False) as z:
            for k in CFGS:
                S[k].append(max_surprise(z, k))
    if miss:
        raise SystemExit(f"[motive.select] VoE 원자료가 없거나 영상이 바뀐 clip {len(miss)} 개 (예 {miss[:3]}) → extract 를 같은 명령으로 이어서")
    spec = {"rule": "voe", "name": a.name or "voe_surprise", "frac": a.frac, "cfgs": list(CFGS),
            "inputs": {"pool_list": sha_file(a.pool_list), "condition": sha_file(cond),
                       "clips": hashlib.sha256(json.dumps(shas).encode()).hexdigest(),
                       "surprise": hashlib.sha256(json.dumps([[k, [repr(x) for x in S[k]]] for k in CFGS]).encode()).hexdigest()}}
    fp = fingerprint(spec)
    if check_done(a.out_dir, fp, "voe"):
        return 0
    N = len(ids)
    voe = np.mean([stats.rankdata(-np.array(S[k])) / N for k in CFGS], 0)
    K = n_select(a.frac, N)
    order = sorted(range(N), key=lambda n: (-voe[n], ids[n]))
    rank = {n: r + 1 for r, n in enumerate(order)}
    os.makedirs(a.out_dir, exist_ok=True)
    row = lambda n: [ids[n], rank[n], f"{voe[n]:.9g}"] + [repr(S[k][n]) for k in CFGS]
    write_csv(os.path.join(a.out_dir, "voe_scores.csv"), ["id", "rank", "voe", "s4", "s8", "s12", "selected"], [row(n) + [int(rank[n] <= K)] for n in range(N)])
    write_csv(os.path.join(a.out_dir, "selected.csv"), ["id", "rank", "voe", "s4", "s8", "s12"], [row(n) for n in order[:K]])
    write_json(os.path.join(a.out_dir, "selection.json"), dict(spec, K=K, N=N, tie_break="voe desc, id asc",
                                                                 K_rule="max(1, floor(frac*N+0.5))", fingerprint=fp,
                                                                 outputs=outputs_sha(a.out_dir, "voe")))
    print(f"[Done] motive.select voe: K {K}/{N} (VoE 큰 순 = surprise 낮은 순) → {a.out_dir}")
    return 0


def run_wmreward(a):
    """wmreward arm: utils_local.motive.wmreward_pool 의 scores.csv (id, surprise) → surprise 가 가장 낮은 K (동점 id 순)."""
    ids = read_ids(a.pool_list)
    with open(a.pool_list, newline="", encoding="utf-8") as f:
        vid = {r["id"]: r["video"] for r in csv.DictReader(f)}
    with open(a.scores, newline="", encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    if not srows or "video_sha" not in srows[0]:
        raise SystemExit(f"[motive.select] {a.scores}: video_sha 열이 없음 (옛 wmreward_pool 출력) → wmreward_pool 을 다시")
    sc = {r["id"]: r["surprise"] for r in srows}
    ssha = {r["id"]: r["video_sha"] for r in srows}
    cp = os.path.join(os.path.dirname(os.path.abspath(a.scores)), "condition.json")
    if not os.path.isfile(cp):
        raise SystemExit(f"[motive.select] {cp} 없음 → 조건을 모르는 점수는 쓰지 않음")
    check_min_seconds(a.pool_list, json.load(open(cp, encoding="utf-8")).get("center_sec"))
    from utils_local.motive.common import content_sha
    changed = [i for i in ids if i in ssha and (not os.path.isfile(os.path.join(a.video_root, vid[i]))
                                               or content_sha(os.path.join(a.video_root, vid[i])) != ssha[i])]
    if changed:                                               # 점수를 잰 영상과 지금 pool 영상이 다름 (Codex r1)
        raise SystemExit(f"[motive.select] 지금 pool 영상의 sha256 이 점수를 잰 영상과 다름 {len(changed)} 개 (예 {changed[:3]}) → wmreward_pool 을 다시")
    miss = [i for i in ids if i not in sc]
    if miss:
        raise SystemExit(f"[motive.select] {a.scores}: 점수가 없는 pool clip {len(miss)} 개 (예 {miss[:3]}) → wmreward_pool 을 같은 명령으로 이어서")
    val = {}
    for i in ids:
        try:
            v = float(sc[i])
        except ValueError:
            v = float("nan")
        if not math.isfinite(v):
            raise SystemExit(f"[motive.select] {a.scores}: {i} 의 surprise 가 유한하지 않음 ({sc[i]!r})")
        val[i] = v
    spec = {"rule": "wmreward", "name": a.name or "wmreward", "frac": a.frac, "order": "surprise asc (official BoN argmin), id asc",
            "code": rule_code_sha(run_wmreward, check_min_seconds, n_select),
            "inputs": {"pool_list": sha_file(a.pool_list), "scores": hashlib.sha256(json.dumps([[i, repr(val[i]), ssha[i]] for i in ids]).encode()).hexdigest()}}
    sp = os.path.join(os.path.dirname(os.path.abspath(a.scores)), "condition.json")
    spec["inputs"]["condition"] = sha_file(sp)
    fp = fingerprint(spec)
    if check_done(a.out_dir, fp, "wmreward"):
        return 0
    N = len(ids); K = n_select(a.frac, N)
    order = sorted(range(N), key=lambda n: (val[ids[n]], ids[n]))
    rank = {n: r + 1 for r, n in enumerate(order)}
    os.makedirs(a.out_dir, exist_ok=True)
    write_csv(os.path.join(a.out_dir, "scores_all.csv"), ["id", "rank", "surprise", "selected"], [[ids[n], rank[n], repr(val[ids[n]]), int(rank[n] <= K)] for n in range(N)])
    write_csv(os.path.join(a.out_dir, "selected.csv"), ["id", "rank", "surprise"], [[ids[n], r + 1, repr(val[ids[n]])] for r, n in enumerate(order[:K])])
    write_json(os.path.join(a.out_dir, "selection.json"), dict(spec, K=K, N=N, K_rule="max(1, floor(frac*N+0.5))", fingerprint=fp,
                                                                 outputs=outputs_sha(a.out_dir, "wmreward")))
    print(f"[Done] motive.select wmreward: K {K}/{N} (surprise 낮은 순) → {a.out_dir}")
    return 0


def check_min_seconds(pool_list, center_sec):
    """pool 옆 lists.json 의 args.min_seconds ≥ center_sec 여야 함 (가운데 center_sec 초를 자를 수 없는 짧은 clip 이 없게; Codex r1)."""
    lj = os.path.join(os.path.dirname(os.path.abspath(pool_list)), "lists.json")
    if os.path.isfile(lj):
        ms = (json.load(open(lj, encoding="utf-8")).get("args") or {}).get("min_seconds")
        if ms is not None and center_sec is not None and float(ms) < float(center_sec):
            raise SystemExit(f"[motive.select] pool 의 min_seconds {ms} < center_sec {center_sec} → 다른 pool 을 쓰거나 원자료 구간을 줄임")


def raw_cond(raw):
    """원자료 폴더의 condition.json (없으면 멈춤 — 조건을 모르는 npz 를 쓰지 않음). condition.json 이 npz 보다 늦게 생겼으면 경고
    (옛 npz 위에 조건만 새로 쓰였을 수 있음; 공용 extract 는 다른 thread 소유라 여기서 막음, Codex r1)."""
    cp = os.path.join(raw, "condition.json")
    if not os.path.exists(cp):
        raise SystemExit(f"[motive.select] {cp} 없음 (vjepa_proxy.extract --raw_ver v2 --data_root … --center_sec 4.0 을 먼저)")
    npz = [os.path.join(raw, f) for f in os.listdir(raw) if f.endswith(".npz")]
    if npz and os.path.getmtime(cp) > min(os.path.getmtime(q) for q in npz) + 1:
        print(f"[motive.select] 경고: {cp} 가 가장 오래된 npz 보다 늦게 쓰임 → 옛 원자료와 조건이 맞는지 확인", file=sys.stderr, flush=True)
    c = json.load(open(cp, encoding="utf-8"))
    if c.get("raw_ver") != "v2" or "pool_root" not in c or c.get("perts") or c.get("center_sec") != 4.0:
        raise SystemExit(f"[motive.select] {cp}: v2 pool 모드·가운데 4 초·섭동 없음 원자료가 아님 "
                         f"(raw_ver {c.get('raw_ver')}, center_sec {c.get('center_sec')}, perts={c.get('perts')!r})")
    return c


def check_ft_raw(cp, c):
    """--window ft: extract 원자료가 ftwin_clips (= --video_root) 전체 (center_sec 0)·v2·섭동 없음인지."""
    from utils_local.physical_aware.vjepa_proxy.extract import ROOT
    want = {"raw_ver": "v2", "center_sec": 0.0, "perts": "", "pool_root": os.path.relpath(os.path.realpath(_FT_ROOT), ROOT)}
    bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
    if bad:
        raise SystemExit(f"[motive.select] {cp}: --window ft 의 원자료 조건이 아님 (지금, 기대) {bad} → extract --data_root <ftwin_clips> --center_sec 0")


def raw_cond_ft(raw):
    """--window ft 에서 raw_cond 자리에 쓰는 것 (main 이 바꿔 끼움; raw_cond 의 source 는 기존 vjepa_feat arm 의 지문에 들어 있어 고치지 않음)."""
    cp = os.path.join(raw, "condition.json")
    if not os.path.exists(cp):
        raise SystemExit(f"[motive.select] {cp} 없음 (vjepa_proxy.extract --raw_ver v2 --data_root <ftwin_clips> --center_sec 0 을 먼저)")
    npz = [os.path.join(raw, f) for f in os.listdir(raw) if f.endswith(".npz")]
    if npz and os.path.getmtime(cp) > min(os.path.getmtime(q) for q in npz) + 1:
        print(f"[motive.select] 경고: {cp} 가 가장 오래된 npz 보다 늦게 쓰임 → 옛 원자료와 조건이 맞는지 확인", file=sys.stderr, flush=True)
    c = json.load(open(cp, encoding="utf-8"))
    check_ft_raw(cp, c)
    return c


def run_ft(a, run):
    """--window ft (2026-12-02; voe_ftwin·wmreward_ftwin·vjepa_feat_ftwin): 점수 구간 = FT 구간. ftwin_clips 의 지문을 확인해 fingerprint·
    selection.json 의 "window" 에 넣고 rule 은 그대로 부름. 전역을 바꿔 끼우고 끝나면 되돌림 (기본 동작·옛 지문은 그대로)."""
    global _WINDOW, _FT_ROOT, raw_cond
    from utils_local.motive import ft_window as FW
    if not a.src_root:
        raise SystemExit("[motive.select] --window ft 는 --src_root (OpenVid 원본 폴더) 가 필요")
    check_min_seconds(a.pool_list, FT_SEC)
    with open(a.pool_list, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if getattr(a, "query_list", ""):
        with open(a.query_list, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    win = {"name": "ft", "sec": FT_SEC, "ftwin_fp": FW.verify(a.video_root, rows, a.src_root)}
    if a.cmd == "wmreward":
        cp = os.path.join(os.path.dirname(os.path.abspath(a.scores)), "condition.json")
        c = json.load(open(cp, encoding="utf-8")) if os.path.isfile(cp) else {}
        if c.get("window") != "ft" or c.get("ftwin_fp") != win["ftwin_fp"]:
            raise SystemExit(f"[motive.select] {cp}: 이 ftwin_clips 의 wmreward_ftwin 점수가 아님 (window {c.get('window')!r}, ftwin_fp {c.get('ftwin_fp')})")
    keep = raw_cond
    try:
        _WINDOW, _FT_ROOT, raw_cond = win, a.video_root, raw_cond_ft
        return run(a)
    finally:
        _WINDOW, _FT_ROOT, raw_cond = None, None, keep


def check_default_window(a):
    """--window center (기본) 에 ftwin 입력이 섞이지 않게."""
    ft = os.path.basename(os.path.realpath(a.video_root)) == "ftwin_clips"
    if a.cmd == "wmreward":
        cp = os.path.join(os.path.dirname(os.path.abspath(a.scores)), "condition.json")
        ft = ft or (os.path.isfile(cp) and json.load(open(cp, encoding="utf-8")).get("window") == "ft")
    if ft:
        raise SystemExit("[motive.select] ftwin_clips 로 잰 입력은 --window ft 로만 (기본 = 가운데 4 초)")


def clip_embed(raw, rows, video_root, feat_key):
    """원자료 npz 의 feat_key [W, 8, 1024] (window·tubelet 별 layer_norm(target) token 평균) → window·tubelet 평균 → L2 정규화. → (E [N, D], 지문)."""
    from utils_local.motive.common import content_sha
    from utils_local.physical_aware.vjepa_proxy.extract import raw_ok, raw_path
    E, miss, fps = [], [], []
    for r in rows:
        src = os.path.join(video_root, r["video"]); p = raw_path(raw, r["video"])
        sh = content_sha(src) if os.path.exists(src) else None
        if sh is None or not raw_ok(p, sh, "v2"):
            miss.append(r["id"]); continue
        with np.load(p, allow_pickle=False) as z:
            if feat_key not in z.files:
                raise SystemExit(f"[motive.select] {p}: {feat_key} 가 없음 ({[k for k in z.files if k.startswith('feat_')]})")
            f = np.asarray(z[feat_key], np.float64)
        if f.ndim != 3 or not f.shape[0] or not np.isfinite(f).all():
            raise SystemExit(f"[motive.select] {p}: {feat_key} 꼴·값이 이상함 {f.shape}")
        e = f.mean(axis=(0, 1)); n = np.linalg.norm(e)
        if not n > ZERO_NORM:
            raise SystemExit(f"[motive.select] {p}: embedding norm 0")
        E.append(e / n); fps.append([r["id"], sh])
    if miss:
        raise SystemExit(f"[motive.select] V-JEPA 원자료가 없거나 영상이 바뀐 clip {len(miss)} 개 (예 {miss[:3]}) in {raw} → extract 를 같은 명령으로 이어서")
    E = np.stack(E)
    return E, hashlib.sha256(json.dumps(fps).encode() + E.astype(np.float32).tobytes()).hexdigest()


def run_vjepa_feat(a):
    """vjepa_feat arm (MOTIVE Table 1 "V-JEPA embeddings" baseline; 내 해석은 docstring)."""
    with open(a.pool_list, newline="", encoding="utf-8") as f:
        prow = list(csv.DictReader(f))
    ids = read_ids(a.pool_list)
    pc = raw_cond(a.pool_raw)
    check_min_seconds(a.pool_list, pc.get("center_sec"))
    spec = {"rule": "vjepa_feat", "name": a.name or "vjepa_feat", "mode": a.mode, "feat_key": a.feat_key, "frac": a.frac,
            "code": rule_code_sha(run_vjepa_feat, clip_embed, raw_cond, motive_rank, read_queries, query_loss, n_select),
            "embed": "mean over windows,tubelets of layer_norm(target) token-mean, L2-normalised", "inputs": {"pool_list": sha_file(a.pool_list),
            "pool_cond": sha_file(os.path.join(a.pool_raw, "condition.json"))}}
    Ep, ep_fp = clip_embed(a.pool_raw, prow, a.video_root, a.feat_key)
    spec["inputs"]["pool_embed"] = ep_fp
    if a.mode == "query":
        if not a.query_list or not a.query_raw:
            raise SystemExit("[motive.select] vjepa_feat --mode query 는 --query_list·--query_raw 가 필요")
        qc = raw_cond(a.query_raw)
        diff = {k: (pc.get(k), qc.get(k)) for k in set(pc) | set(qc) if pc.get(k) != qc.get(k)}
        if diff:                                              # ckpt·ckpt_fp·configs·code_ver·base_fps·win·wstride·commit … 전부 같아야 같은 특징 공간
            raise SystemExit(f"[motive.select] pool·query 원자료 condition.json 이 다름 {sorted(diff)}: {a.pool_raw} vs {a.query_raw}")
        want_q, qtypes, qcnt = read_queries(a.query_list)
        qloss = query_loss(a.query_list, qcnt, a.allow_query_loss, qtypes)
        with open(a.query_list, newline="", encoding="utf-8") as f:
            qrow = list(csv.DictReader(f))
        if set(want_q) & set(ids):
            raise SystemExit("[motive.select] query 가 pool 안에 있음")
        Eq, eq_fp = clip_embed(a.query_raw, qrow, a.video_root, a.feat_key)
        spec.update(tau_pct=a.tau_pct, allow_query_loss=a.allow_query_loss)
        spec["inputs"].update(query_list=sha_file(a.query_list), queries_src=_src_sha(a.query_list), query_embed=eq_fp,
                              query_cond=sha_file(os.path.join(a.query_raw, "condition.json")))
    fp = fingerprint(spec)
    if check_done(a.out_dir, fp, "vjepa_feat"):
        return 0
    N = len(ids); K = n_select(a.frac, N)
    os.makedirs(a.out_dir, exist_ok=True)
    if a.mode == "query":
        C = Ep @ Eq.T
        order, votes, mean_cos, tau = motive_rank(ids, C, a.tau_pct)
        qids = [r["id"] for r in qrow]
        extra = dict(Q=len(qids), tau=[float(x) for x in tau], query_types=qcnt, query_loss=qloss, tie_break="votes desc, mean_cos desc, id asc")
        cols = ["id", "rank", "votes", "mean_cos"]
        row = lambda n: [ids[n], rank[n], int(votes[n]), f"{mean_cos[n]:.9g}"]
    else:
        c = Ep.mean(0); cn = np.linalg.norm(c)
        if not (np.isfinite(cn) and cn > ZERO_NORM):
            raise SystemExit(f"[motive.select] pool 평균 embedding norm {cn} → centroid 가 정의되지 않음")
        c = c / cn
        C = (Ep @ c)[:, None]; qids = ["centroid"]
        order = sorted(range(N), key=lambda n: (-float(C[n, 0]), ids[n]))
        extra = dict(tie_break="cos to pool centroid desc, id asc")
        cols = ["id", "rank", "cos_centroid"]
        row = lambda n: [ids[n], rank[n], f"{C[n, 0]:.9g}"]
    rank = {n: r + 1 for r, n in enumerate(order)}
    t = _tmp(os.path.join(a.out_dir, "cos.npy"))
    with open(t, "wb") as f:
        np.save(f, C.astype(np.float32))
    os.replace(t, os.path.join(a.out_dir, "cos.npy"))
    write_json(os.path.join(a.out_dir, "cos_ids.json"), {"pool": ids, "query": qids})
    write_csv(os.path.join(a.out_dir, "scores.csv"), cols + ["selected"], [row(n) + [int(rank[n] <= K)] for n in range(N)])
    write_csv(os.path.join(a.out_dir, "selected.csv"), cols, [row(n) for n in order[:K]])
    write_json(os.path.join(a.out_dir, "selection.json"), dict(spec, K=K, N=N, K_rule="max(1, floor(frac*N+0.5))", **extra, fingerprint=fp,
                                                                 outputs=outputs_sha(a.out_dir, "vjepa_feat")))
    print(f"[Done] motive.select vjepa_feat ({a.mode}, {a.feat_key}): K {K}/{N} → {a.out_dir}")
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("motive")
    m.add_argument("--pool_grads", required=True); m.add_argument("--query_grads", required=True)
    m.add_argument("--query_list", required=True, help="lists.py 의 queries.csv (id, motion_type): query npz 의 id·유형별 수를 확인")
    m.add_argument("--allow_query_loss", type=int, default=0, help="1 = valid 단계에서 빠진 query 가 있어도 경고만 (selection.json 에 기록)")
    m.add_argument("--tau_pct", type=float, default=90.0); m.add_argument("--frac", type=float, default=0.1)
    m.add_argument("--name", default="motive", help="arm 이름 (motive | motive_wo_motion_mask; selection.json 에 기록)")
    r = sub.add_parser("random"); r.add_argument("--frac", type=float, default=0.1); r.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("motion_mag"); g.add_argument("--flow_dir", required=True); g.add_argument("--frac", type=float, default=0.1)
    f = sub.add_parser("full")
    v = sub.add_parser("voe"); v.add_argument("--raw", required=True, help="vjepa_proxy.extract --raw_ver v2 pool 모드 출력 (…/vjepa_raw_v2)")
    v.add_argument("--video_root", required=True); v.add_argument("--frac", type=float, default=0.1)
    w = sub.add_parser("wmreward"); w.add_argument("--scores", required=True, help="wmreward_pool 의 scores.csv (id, surprise, video_sha)")
    w.add_argument("--video_root", required=True, help="pool 영상 폴더 (지금 영상 sha256 을 점수의 video_sha 와 대조)")
    w.add_argument("--frac", type=float, default=0.1)
    j = sub.add_parser("vjepa_feat")
    j.add_argument("--pool_raw", required=True, help="pool 의 vjepa_proxy.extract v2 원자료 (…/voe/vjepa_raw_v2)")
    j.add_argument("--query_raw", default="", help="query 의 원자료 (…/voe_query/vjepa_raw_v2; --mode query 에 필요)")
    j.add_argument("--query_list", default="", help="queries_valid.csv (--mode query)"); j.add_argument("--video_root", required=True)
    j.add_argument("--feat_key", default=FEAT_KEY); j.add_argument("--tau_pct", type=float, default=90.0); j.add_argument("--frac", type=float, default=0.1)
    j.add_argument("--mode", default="query", choices=["query", "centroid"]); j.add_argument("--allow_query_loss", type=int, default=0)
    for p in (v, w, j):
        p.add_argument("--window", default="center", choices=["center", "ft"], help="center = 가운데 4 초 (기본, 옛 arm 그대로), ft = FT 구간 (ft_window 의 ftwin_clips)")
        p.add_argument("--src_root", default="", help="--window ft: OpenVid 원본 폴더 (--video_root 는 ftwin_clips)")
    for p in (r, g, f, v, w, j):
        p.add_argument("--name", default="")
    for p in (m, r, g, f, v, w, j):
        p.add_argument("--pool_list", required=True); p.add_argument("--out_dir", required=True)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    from utils_local.motive.outpath import check_out
    check_out(a.out_dir, "motive.select")
    scored = {"voe": run_voe, "wmreward": run_wmreward, "vjepa_feat": run_vjepa_feat}
    if a.cmd in scored:
        if a.window == "ft":
            return run_ft(a, scored[a.cmd])
        check_default_window(a)
        return scored[a.cmd](a)
    return run_motive(a) if a.cmd == "motive" else run_simple(a)


if __name__ == "__main__":
    sys.exit(main())
