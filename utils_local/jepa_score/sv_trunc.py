"""VJS 를 저장한 singular value 로 다시 계산하는 공유 함수 (2026-11-25; truncated VJS · leading sgv 실험이 같이 씀).

  VJS (full)       = Σ_i log max(σ_i, EPS)          (jepa_score.measure 의 score 와 같은 정의, 모든 singular value)
  truncated VJS_k  = Σ_{i≤k} log max(σ_(i), EPS)    (σ 를 내림차순으로 놓고 앞 k 개 = leading singular value 만)
  top-k energy_k   = Σ_{i≤k} σ_(i)² / Σ_i σ_i²      (앞 k 개가 차지하는 에너지 비율; why 분석)
  sv 파일 자리     = <measure out>/sv/<영상 id 의 '/' (와 os.sep) 를 '__' 로>.npy (measure --save_sv 1 의 이름 규칙 그대로; 이미 저장된 파일·이어 하기 호환)
                     이 이름은 서로 다른 id 가 겹칠 수 있음 (예 'a/b.mp4' 와 'a__b.mp4') → 쓰는 쪽은 check_sv_names(ids) 로 겹침을 먼저 거부.

방향: 기존 규칙 그대로 VJS 는 클수록 타당 (b21_corr.DEFINITION, sgv_order 표). 부호를 여기서 바꾸지 않음.
쓰는 곳: utils_local/physical_aware/sgv_order.py (approx = truncated_vjs), utils_local/physical_aware/truncated_vjs.py.
"""
import os

import numpy as np

EPS = 1e-6


def sorted_sv(sv):
    """1 차원 float64, 내림차순. 1 차원이 아니거나 비었거나 유한하지 않거나 음수가 있으면 ValueError (조용히 섞지 않음; Codex r1)."""
    s = np.asarray(sv, dtype=np.float64)
    if s.ndim != 1 or s.size == 0 or not np.all(np.isfinite(s)) or np.any(s < 0):
        raise ValueError(f"singular value 는 1 차원·유한·0 이상이어야 함 (shape={s.shape})")
    return np.sort(s)[::-1]


def _k(k, n):
    """k 는 1..n 의 정수 (bool·소수는 거부; Codex db100 r3)."""
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 1 <= int(k) <= n:
        raise ValueError(f"k={k!r} 는 1..{n} 의 정수")
    return int(k)


def _eps(eps):
    if not (isinstance(eps, (int, float, np.floating)) and not isinstance(eps, bool) and np.isfinite(eps) and eps > 0):
        raise ValueError(f"eps={eps!r} 는 유한한 양수")   # Codex sv r2
    return float(eps)


def truncated_vjs(sv, k, eps=EPS):
    """앞 k 개 (내림차순) singular value 의 Σ log max(σ, eps). k 가 정수가 아니거나 개수보다 크면, eps 가 유한한 양수가 아니면 ValueError."""
    eps = _eps(eps)
    s = sorted_sv(sv)
    return float(np.log(np.clip(s[: _k(k, s.size)], eps, None)).sum())


def full_vjs(sv, eps=EPS):
    eps = _eps(eps)
    s = sorted_sv(sv)
    return float(np.log(np.clip(s, eps, None)).sum())


def topk_energy(sv, k):
    """Σ_{i≤k} σ² / Σ σ². 최댓값으로 나눈 뒤 제곱 (큰 σ 의 overflow 방지; Codex db100 r3). σ 가 모두 0 이면 None."""
    s = sorted_sv(sv)
    k = _k(k, s.size)
    if s[0] <= 0:
        return None
    u = s / s[0]
    return float((u[:k] ** 2).sum() / (u ** 2).sum())


def sv_name(vid):
    """measure.py 의 sv 파일 이름 규칙과 같음 (os.sep·'/' → '__')."""
    return vid.replace(os.sep, "__").replace("/", "__") + ".npy"


def sv_file(scores_dir, vid):
    return os.path.join(scores_dir, "sv", sv_name(vid))


def check_sv_names(ids):
    """서로 다른 id 가 같은 sv 파일 이름이 되면 ValueError (조용히 남의 sv 를 읽지 않게; Codex db100 r3). 겹침이 없으면 None."""
    seen = {}
    for v in ids:
        o = seen.setdefault(sv_name(v), v)
        if o != v:
            raise ValueError(f"sv 파일 이름이 겹침: {o!r} 와 {v!r} → {sv_name(v)}")


def load_sv(scores_dir, vid):
    return np.load(sv_file(scores_dir, vid))


def measure_last_rows(scores_dir):
    """jepa_score.measure 의 이어 하기와 같은 규칙 (measure.last_lines): scores*.jsonl 을 수정 시각 순으로 읽어 id 마다 마지막 줄 (다시 잰 줄이 나중).
    → {id: 줄}. 그 줄의 score 가 유한해야 '잰 것' (쓰는 쪽이 검사). 끊긴 줄 (해독·JSON 오류) 은 버림 (Codex batch r18)."""
    import glob
    import json
    last, seen = {}, {}
    for p in sorted(glob.glob(os.path.join(scores_dir, "scores*.jsonl")), key=os.path.getmtime):
        with open(p, "rb") as f:
            for raw in f:
                try:
                    r = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if isinstance(r, dict) and r.get("id") is not None:
                    last[r["id"]] = r
                    # 파일 안에서는 줄 순서가 측정 순서지만, 파일 사이의 선후는 파일 시각만으로 알 수 없음 (Codex batch r19·r20).
                    # → 같은 영상의 '각 파일 마지막 줄' 이 파일마다 다르면 (성공·실패 또는 값·구간이 다름) 어느 것이 최신인지 몰라 멈춤.
                    key = (finite_score(r), round(float(r["score"]), 9) if finite_score(r) else None, tuple(r.get("frames") or ()), r.get("transform"),
                           r.get("native_fps"), r.get("short"), r.get("eof_filled"), r.get("sv_max"), r.get("sv_min"))   # 쓰는 칸 모두 (Codex batch r21)
                    seen.setdefault(r["id"], {})[p] = key
    amb = sorted(k for k, by in seen.items() if len(set(by.values())) > 1)
    if amb:
        raise SystemExit(f"[sv_trunc] 같은 영상의 측정이 scores 파일마다 다름 {len(amb)} 개 (예 {amb[0]}: {sorted(os.path.basename(x) for x in seen[amb[0]])}) "
                         "→ 어느 줄이 최신인지 몰라 멈춤 (measure 를 같은 명령 (N = 1) 으로 다시 돌려 shard 를 합치거나 옛 파일을 옮긴 뒤)")
    return last


def sv_matches_row(sv, r, rtol=1e-5):
    """저장한 sv 배열이 그 측정 줄의 것인지: 줄의 sv_max·sv_min (measure 가 적음) 과 배열의 최대·최소가 같아야 (full 합만으로는 [4,1]·[2,2] 를 못 가름; Codex batch r21).
    줄에 sv_max·sv_min 이 없으면 (옛 판) True."""
    s = np.asarray(sv, dtype=np.float64)
    if r.get("sv_max") is None or r.get("sv_min") is None:
        return True
    return bool(np.isclose(s.max(), float(r["sv_max"]), rtol=rtol, atol=1e-12) and np.isclose(s.min(), float(r["sv_min"]), rtol=rtol, atol=1e-12))


def finite_score(r):
    v = r.get("score")
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))
