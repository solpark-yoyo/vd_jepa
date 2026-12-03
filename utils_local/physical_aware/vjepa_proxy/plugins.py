"""V-JEPA proxy plugin — 영상별 점수 (클수록 물리적으로 타당하다고 보는 쪽). 새 proxy = 아래에 @proxy 함수 하나 더하기.

규칙: PC 는 읽지 않는다 (ctx 에 PC 가 없음). 입력은 extract 의 원자료 (ctx.raw(i)), db100 의 Full VJS·frame_diff·png_bpp·mean emb, OpenVid emb (참조 분포).
함수는 길이 n (ctx.videos 순서) 의 유한한 float 배열을 돌려준다. round = 처음 표에 들어간 차례 (표의 '판' 열; 몇 개를 시도했는지 남김).
"""
import math

import numpy as np
from scipy import stats

REGISTRY = {}   # key → dict(label, fn, round, note)


def proxy(key, label, rnd, note="", en=None, external=False):
    """en = grid 영상 왼쪽 띠에 쓸 짧은 영어 이름 (cv2 글꼴은 ASCII 만; 없으면 key). external = V-JEPA proxy 가 아닌 비교용 외부 evaluator (WMReward 초과 후보 판정에서 뺌)."""
    def deco(fn):
        if key in REGISTRY:
            raise ValueError(f"proxy key 중복: {key}")
        REGISTRY[key] = {"label": label, "fn": fn, "round": rnd, "note": note, "en": en or key, "external": external}
        return fn
    return deco


def _rank(x):
    return stats.rankdata(x) / len(x)


def _ver(cfg):
    """설정 이름 → 원자료 판 (extract.RAW_SETS)."""
    from utils_local.physical_aware.vjepa_proxy.extract import RAW_SETS
    vs = [v for v, cs in RAW_SETS.items() if cfg in [c[0] for c in cs]]
    if len(vs) != 1:
        raise ValueError(f"설정 {cfg} 의 원자료 판을 못 정함 ({vs})")
    return vs[0]


def _win(ctx, cfg, agg="max"):
    """설정 cfg 의 window 평균 오차 (mean_<cfg>) 를 영상마다 agg 로 묶음."""
    f = {"max": np.max, "mean": np.mean}[agg]
    ver = _ver(cfg); out = []
    for i in range(ctx.n):
        m = ctx.raw(i, ver)[f"mean_{cfg}"]
        if m.size == 0:
            raise ValueError(f"{ctx.videos[i]} {cfg}: window 없음 (clip 이 짧음)")
        out.append(float(f(m)))
    return np.array(out)


# ---------------------------------------------------------------- 1 판: 첫 판 (emb·VJS 만; 2026-11-29 상관 thread 에서 옮김, IntPhys 2 probe 는 뺌)
@proxy("vjs_motion", "VJS | 움직임 통제", 1, "rank(VJS) 를 rank(frame_diff) 에 회귀한 잔차", en="VJS|motion")
def vjs_motion(ctx):
    return _resid(ctx.col("full_vjs"), [ctx.col("frame_diff")])


@proxy("vjs_mot_tex", "VJS | 움직임·질감 통제", 1, "rank(VJS) 를 rank(frame_diff)·rank(png_bpp) 에 회귀한 잔차", en="VJS|mot+tex")
def vjs_mot_tex(ctx):
    return _resid(ctx.col("full_vjs"), [ctx.col("frame_diff"), ctx.col("png_bpp")])


@proxy("real_dist", "실영상 특징 분포 거리 (JEDi 식)", 1, "OpenVid mean emb 분포 (Ledoit–Wolf) 까지 Mahalanobis 거리의 음수, OpenVid 자신은 leave-one-out", en="Real-dist")
def real_dist(ctx):
    E, R = ctx.emb(), ctx.ref_emb()
    loo = ctx.db == "openvid"
    if loo and not np.array_equal(E, R):
        raise ValueError("openvid 의 참조 분포가 자기 emb 와 순서가 다름")
    out = []
    for i, e in enumerate(E):
        Ri = np.delete(R, i, axis=0) if loo else R
        C = ledoit_wolf(Ri); d = e - Ri.mean(0)
        out.append(-math.sqrt(max(float(d @ np.linalg.solve(C, d)), 0.0)))
    return np.array(out)


def _resid(y, xs):
    Y = stats.rankdata(y)
    X = np.column_stack([np.ones(len(Y))] + [stats.rankdata(x) for x in xs])
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return Y - X @ beta


def ledoit_wolf(X):
    """Ledoit–Wolf (2004) 축소 공분산 (sklearn.covariance.ledoit_wolf 와 같은 식)."""
    n, d = X.shape; Xc = X - X.mean(0); S = Xc.T @ Xc / n; mu = np.trace(S) / d
    d2 = np.sum((S - mu * np.eye(d)) ** 2)
    b2 = min(d2, (np.sum(np.sum(Xc ** 2, 1) ** 2) - n * np.sum(S ** 2)) / n ** 2)
    delta = b2 / d2 if d2 > 0 else 1.0
    return (1 - delta) * S + delta * mu * np.eye(d)


# ---------------------------------------------------------------- 2 판: predictor 원자료 (extract v1)
@proxy("surp_s2", "예측 surprise (frame 간격 2)", 2, "−max_w surprise, 16 frame 을 2 frame 간격으로 (≈ 0.33 → 1.3 초 앞 예측)", en="Surprise s2")
def surp_s2(ctx):
    return -_win(ctx, "s2f_c8")


@proxy("surp_s4", "예측 surprise (frame 간격 4)", 2, "−max_w surprise, 4 frame 간격 (≈ 6 fps, V-JEPA 2 사전학습 시간 척도에 가까움)", en="Surprise s4")
def surp_s4(ctx):
    return -_win(ctx, "s4f_c8")


@proxy("surp_ms", "다중 시간척도 surprise", 2, "−평균_s∈{1,2,4} max_w surprise (각 척도 rank 평균)", en="Surprise MS")
def surp_ms(ctx):
    return np.mean([_rank(-_win(ctx, c)) for c in ("s1f_c8", "s2f_c8", "s4f_c8")], 0)


@proxy("surp_tail", "token 꼬리 surprise", 2, "−max_w (token 오차 95 분위), s1 c8 — 국소 위반", en="Surprise tail")
def surp_tail(ctx):
    return -np.array([float(np.max(np.quantile(ctx.raw(i)["err_s1f_c8"].astype(np.float32).reshape(len(ctx.raw(i)["err_s1f_c8"]), -1), 0.95, axis=1)))
                      for i in range(ctx.n)])


def _gain(ctx, cfg):
    """predictor 가 정지 가정 (마지막 context tubelet 복사) 보다 얼마나 잘 맞히나: 1 − Σerr/Σpers (window 평균)."""
    out = []
    for i in range(ctx.n):
        r = ctx.raw(i); e = r[f"err_{cfg}"].astype(np.float64); p = r[f"pers_{cfg}"].astype(np.float64)
        g = 1 - e.reshape(len(e), -1).mean(1) / np.maximum(p.reshape(len(p), -1).mean(1), 1e-6)
        out.append(float(g.mean()))
    return np.array(out)


@proxy("pred_gain_s1", "정지 기준 대비 예측 이득 (간격 1)", 2, "1 − surprise/정지 가정 오차, window 평균 — 움직임 양을 나눠 줌", en="Pred gain s1")
def pred_gain_s1(ctx):
    return _gain(ctx, "s1f_c8")


@proxy("pred_gain_s2", "정지 기준 대비 예측 이득 (간격 2)", 2, "pred_gain 을 간격 2 에서", en="Pred gain s2")
def pred_gain_s2(ctx):
    return _gain(ctx, "s2f_c8")


@proxy("aot_s2", "시간 화살 (거꾸로 − 바로 surprise)", 2, "평균_w surprise(거꾸로) − 평균_w surprise(바로), 간격 2 — 실제 물리는 바로 방향이 더 잘 맞을 것", en="Arrow s2")
def aot_s2(ctx):
    return _win(ctx, "s2r_c8", "mean") - _win(ctx, "s2f_c8", "mean")


@proxy("aot_s1", "시간 화살 (간격 1)", 2, "aot 를 간격 1 에서", en="Arrow s1")
def aot_s1(ctx):
    return _win(ctx, "s1r_c8", "mean") - _win(ctx, "s1f_c8", "mean")


@proxy("ctx_gain_s2", "context 이득 (4 → 12 frame)", 2, "같은 마지막 4 frame (tubelet 2 개) 의 token 오차: (err(c4) − err(c12)) / err(c4), window 평균, 간격 2 — 긴 과거가 예측을 돕는 정도", en="Ctx gain s2")
def ctx_gain_s2(ctx):
    out = []
    for i in range(ctx.n):
        r = ctx.raw(i)
        a = r["err_s2f_c4"][:, -2:].astype(np.float64); b = r["err_s2f_c12"][:, -2:].astype(np.float64)   # 둘 다 window 의 마지막 2 tubelet
        a = a.reshape(len(a), -1).mean(1); b = b.reshape(len(b), -1).mean(1)
        out.append(float(np.mean((a - b) / np.maximum(a, 1e-6))))
    return np.array(out)


@proxy("straight_s1", "특징 궤적 곧음", 2, "−평균 곡률 (window 안 tubelet 평균 특징의 연속 차이 벡터 사이 각), 간격 1 — perceptual straightening", en="Straightness")
def straight_s1(ctx):
    out = []
    for i in range(ctx.n):
        F = ctx.raw(i)["feat_s1f"].astype(np.float64)            # [W, 8, D]
        d = np.diff(F, axis=1)
        n = np.linalg.norm(d, axis=-1, keepdims=True); ok = (n[:, 1:, 0] > 1e-6) & (n[:, :-1, 0] > 1e-6)   # 영벡터 쌍은 각도가 없음 → 뺌
        d = d / np.maximum(n, 1e-8)
        cos = np.clip((d[:, 1:] * d[:, :-1]).sum(-1), -1, 1)
        out.append(-float(np.mean(np.arccos(cos)[ok])) if ok.any() else 0.0)
    return np.array(out)


@proxy("inpaint", "무작위 가림 복원 오차", 2, "−평균_w (token 75 % 무작위 가림 예측 오차), 간격 1 — 시공간 일관성", en="Inpaint")
def inpaint(ctx):
    return -_win(ctx, "s1f_rand", "mean")


@proxy("ens_vjs_surp", "ours + 다중 척도 surprise (rank 평균)", 2, "rank(Full VJS) 와 surp_ms 의 rank 평균", en="VJS+Surp")
def ens_vjs_surp(ctx):
    return (_rank(ctx.col("full_vjs")) + _rank(surp_ms(ctx))) / 2


# ---------------------------------------------------------------- 3 판: 더 긴 시간 척도 (extract v2; round 2 에서 간격 4 가 가장 좋아서)
@proxy("surp_s3", "예측 surprise (frame 간격 3)", 3, "−max_w surprise, 간격 3", en="Surprise s3")
def surp_s3(ctx):
    return -_win(ctx, "s3f_c8")


@proxy("surp_s5", "예측 surprise (frame 간격 5 ≈ 4.8 fps)", 3, "−max_w surprise, 24 fps 열의 간격 5 (V-JEPA 2 사전학습 4 fps 에 가까움; 16 frame = 3.3 초)", en="Surprise s5")
def surp_s5(ctx):
    return -_win(ctx, "s5f_c8")


@proxy("surp_s4_mean", "예측 surprise (간격 4, window 평균)", 3, "−mean_w surprise, 24 fps 열의 간격 4", en="Surprise s4 mean")
def surp_s4_mean(ctx):
    return -_win(ctx, "s4f_c8_24", "mean")


@proxy("surp_s4_d1", "예측 surprise (간격 4, window 촘촘히)", 3, "−max_w surprise, 24 fps 열의 간격 4, window 를 그 열의 1 칸 (원본 4 frame) 씩 밂", en="Surprise s4 dense")
def surp_s4_d1(ctx):
    return -_win(ctx, "s4f_c8_d1")


@proxy("surp_s4_d1_mean", "예측 surprise (간격 4, window 촘촘히, 평균)", 3, "−mean_w surprise, 24 fps 열의 간격 4, window 1 칸 씩", en="Surprise s4 dense mean")
def surp_s4_d1_mean(ctx):
    return -_win(ctx, "s4f_c8_d1", "mean")


@proxy("surp_long", "긴 척도 surprise (간격 4·5 rank 평균)", 3, "rank(−max surprise s4, 24 fps) 와 rank(−max surprise s5) 의 평균", en="Surprise long")
def surp_long(ctx):
    return (_rank(-_win(ctx, "s4f_c8_24")) + _rank(-_win(ctx, "s5f_c8"))) / 2


@proxy("surp_s4_24", "예측 surprise (간격 4, 24 fps 재표본화)", 3, "−max_w surprise, 24 fps 로 다시 고른 열의 간격 4 (= 6 fps; OpenVid 의 fps 차이를 없앤 surp_s4)", en="Surprise s4 @24fps")
def surp_s4_24(ctx):
    return -_win(ctx, "s4f_c8_24")


@proxy("surp_s4_ctx", "간격 4 surprise, context 4·8·12 평균", 3, "rank(−max surprise) 를 context 4·8·12 frame 에서 평균 (모두 24 fps 재표본화 열; mask 선택에 덜 민감)", en="Surprise s4 ctx-avg")
def surp_s4_ctx(ctx):
    return np.mean([_rank(-_win(ctx, c)) for c in ("s4f_c4", "s4f_c8_24", "s4f_c12")], 0)


@proxy("aot_s4", "시간 화살 (간격 4)", 3, "평균_w surprise(거꾸로) − 평균_w surprise(바로), 24 fps 열의 간격 4, window 1 칸 씩", en="Arrow s4")
def aot_s4(ctx):
    return _win(ctx, "s4r_c8_d1", "mean") - _win(ctx, "s4f_c8_d1", "mean")


@proxy("ens_vjs_s4", "ours + surprise 간격 4 (rank 평균)", 3, "rank(Full VJS) 와 rank(−max surprise s4) 의 평균", en="VJS+Surp s4")
def ens_vjs_s4(ctx):
    return (_rank(ctx.col("full_vjs")) + _rank(-_win(ctx, "s4f_c8"))) / 2


@proxy("ens_s4_aot", "surprise 간격 4 + 시간 화살 (rank 평균)", 3, "rank(−max surprise s4) 와 rank(aot_s1) 의 평균", en="Surp s4+Arrow")
def ens_s4_aot(ctx):
    return (_rank(-_win(ctx, "s4f_c8")) + _rank(aot_s1(ctx))) / 2


# ---------------------------------------------------------------- 4 판: V-JEPA 를 쓴 논문의 아이디어 (2026-11-29 사용자 지시; extract v3 + OpenVid pool)
# 논문: V-JEPA 2 (Assran et al. 2025, V-JEPA 2-AC 계획 energy), Intuitive physics emerges (Garrido et al. 2025, VoE surprise),
#       JEDi (Luo et al., ICLR 2025, V-JEPA 특징 MMD), VideoREPA (Zhang et al., NeurIPS 2025, token 관계 증류), PhyProbe (NeurIPS 2026, frozen V-JEPA 2 + ranking head),
#       VL-JEPA (ICLR 2026, frozen V-JEPA 2 → text embedding 예측). pool = dev·보류와 겹치지 않는 OpenVid (PC 를 쓰지 않음).
_POOL = {}


def _v3(ctx, i):
    return ctx.raw(i, "v3")


def _tok_all(r):
    """v3 token 특징 [W, 8, 4, 4, D] → [W·8·16, D] float32."""
    t = r["tok_s4f_c8_v3"].astype(np.float32)
    return t.reshape(-1, t.shape[-1])


def _phi(r):
    """영상 하나의 V-JEPA 요약 특징 (PhyProbe·VL-JEPA 식 head 입력): [tubelet 평균 특징의 시간 평균, 이웃 tubelet 차의 절댓값 평균, 시간 표준편차] (3·D)."""
    t = r["tok_s4f_c8_v3"].astype(np.float64).mean((2, 3))          # [W, 8, D] tubelet 평균
    return np.concatenate([t.mean((0, 1)), np.abs(np.diff(t, axis=1)).mean((0, 1)), t.std(1).mean(0)])


@proxy("vjepa2_l1_energy", "V-JEPA 2-AC 계획 energy (L1)", 4, "V-JEPA 2 (2025) 의 action-conditioned 계획은 예측 표현과 목표 표현의 L1 거리를 energy 로 씀 → 예측 (context 8 frame) 과 실제 target 의 L1, 24 fps 열 간격 4, window 최대의 음수", en="V-JEPA2 L1 energy")
def vjepa2_l1_energy(ctx):
    return -np.array([float(np.max(_v3(ctx, i)["l1_s4f_c8_v3"].mean(1))) for i in range(ctx.n)])


@proxy("voe_surprise", "VoE surprise (Garrido 2025)", 4, "Intuitive physics emerges (Garrido et al. 2025): 예측 tubelet 마다 surprise, 시간 최대, context 길이 4·8·12 의 rank 평균 (24 fps 간격 4)", en="VoE surprise")
def voe_surprise(ctx):
    out = []
    for c in ("s4f_c4", "s4f_c8_24", "s4f_c12"):
        v = []
        for i in range(ctx.n):
            e = ctx.raw(i, "v2")[f"err_{c}"].astype(np.float64)        # [W, P, 16, 16]
            v.append(-float(e.mean((2, 3)).max()))
        out.append(_rank(np.array(v)))
    return np.mean(out, 0)


@proxy("videorepa_relation", "token 관계 안정성 (VideoREPA)", 4, "VideoREPA (NeurIPS 2025) 의 token relation: tubelet 마다 token cos 관계 행렬, 이웃 tubelet 사이 변화량 평균의 음수 (물체 관계가 갑자기 바뀌지 않음)", en="Relation stability")
def videorepa_relation(ctx):
    return -np.array([float(_v3(ctx, i)["rel_s4f_c8_v3"].mean()) for i in range(ctx.n)])


def _poly_k(X, Y):
    """JEDi 의 polynomial kernel k(x, y) = (xᵀy / d + 1)³."""
    return (X @ Y.T / X.shape[1] + 1.0) ** 3


def _pool_ref(ctx, n_tok=4096):
    items = ctx.pool_items()   # 평가 DB 마다 pool 과 겹치는지 늘 확인 (캐시를 써도; Codex pp r1)
    if "ref" not in _POOL:
        rng = np.random.default_rng(0)
        T = np.concatenate([_tok_all(ctx.pool_raw(v)) for v, _ in items])
        _POOL["ref"] = T[np.sort(rng.choice(len(T), min(n_tok, len(T)), replace=False))]
        R = _POOL["ref"]; _POOL["kRR"] = float(_poly_k(R, R).mean())
    return _POOL["ref"], _POOL["kRR"]


@proxy("jedi_mmd", "실영상 특징 MMD (JEDi)", 4, "JEDi (ICLR 2025): V-JEPA 특징의 polynomial-kernel MMD. 영상 하나의 token 특징 (4×4 칸, 모든 window) 대 OpenVid pool token 의 MMD² 의 음수", en="JEDi MMD")
def jedi_mmd(ctx):
    R, kRR = _pool_ref(ctx); out = []
    for i in range(ctx.n):
        X = _tok_all(_v3(ctx, i))
        X = X[np.linspace(0, len(X) - 1, min(512, len(X))).astype(int)]
        out.append(-(float(_poly_k(X, X).mean()) + kRR - 2 * float(_poly_k(X, R).mean())))
    return np.array(out)


def _pair_logistic(D, l2=1.0, iters=100):
    """짝 차이 D (원본 − 섭동) 로 절편 없는 L2 logistic (부호 대칭: D 는 1, −D 는 0)."""
    X = np.vstack([D, -D]); y = np.r_[np.ones(len(D)), np.zeros(len(D))]; w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) + l2 * w
        Hm = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(X.shape[1]); st = np.linalg.solve(Hm, g); w -= st
        if np.max(np.abs(st)) < 1e-8:
            break
    return w


def _probe(ctx, perts=("rev", "shuffle", "freeze", "jump"), l2=10.0, k=5):
    """PhyProbe 식 head: pool 영상의 원본 > 섭동 짝으로 선형 ranking head 학습 (특징 표준화도 pool 원본으로). 영상 단위 k-fold 짝 정답률을 META 에."""
    items = [v for v, _ in ctx.pool_items()]   # 겹침 확인은 늘 (Codex pp r1)
    if "probe" in _POOL:
        return _POOL["probe"]
    P0 = np.array([_phi(ctx.pool_raw(v)) for v in items]); mu, sd = P0.mean(0), P0.std(0) + 1e-6
    Ps = {p: np.array([_phi(ctx.pool_raw(v, p)) for v in items]) for p in perts}
    def fit(idx):
        mu_, sd_ = P0[idx].mean(0), P0[idx].std(0) + 1e-6
        D = np.vstack([(P0[idx] - Ps[p][idx]) / sd_ for p in perts])
        return _pair_logistic(D, l2), mu_, sd_
    folds = np.arange(len(items)) % k; acc = {p: 0 for p in perts}
    for f in range(k):
        w, m_, s_ = fit(np.where(folds != f)[0]); te = np.where(folds == f)[0]
        for p in perts:
            acc[p] += int(np.sum(((P0[te] - Ps[p][te]) / s_) @ w > 0))
    w, mu, sd = fit(np.arange(len(items)))
    ctx.meta["phyprobe"] = {"n_pool": len(items), "perts": list(perts), "l2": l2, "cv_pair_acc": {p: acc[p] / len(items) for p in perts}}
    _POOL["probe"] = (w, mu, sd)
    return _POOL["probe"]


@proxy("phyprobe_head", "V-JEPA ranking head (PhyProbe 식)", 4, "PhyProbe (NeurIPS 2026): frozen V-JEPA 2 + 작은 head 를 짝 ranking 으로 학습. 라벨 = OpenVid pool 원본 > 섭동 (거꾸로·토막 섞기·멈춤·점프; PC·IntPhys 안 씀), 선형 head", en="PhyProbe head")
def phyprobe_head(ctx):
    w, mu, sd = _probe(ctx)
    return np.array([float(((_phi(_v3(ctx, i)) - mu) / sd) @ w) for i in range(ctx.n)])


def _clip_text(texts):
    """CLIP ViT-L/14 text embedding (ckpt/original_ckpt/clip-vit-large-patch14, offline), 정규화."""
    import os as _os
    import torch
    _os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    if "clip" not in _POOL:   # ckpt 폴더의 CLIP ViT-L/14 (HF openai/clip-vit-large-patch14 사본; HF cache 위치에 기대지 않음)
        d = _os.path.realpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", "ckpt", "original_ckpt", "clip-vit-large-patch14"))
        _POOL["clip"] = (CLIPTokenizer.from_pretrained(d, local_files_only=True),
                         CLIPTextModelWithProjection.from_pretrained(d, local_files_only=True).eval())
    tk, m = _POOL["clip"]; out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            x = tk(list(texts[i:i + 32]), padding=True, truncation=True, max_length=77, return_tensors="pt")
            e = m(**x).text_embeds.double().numpy(); out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.concatenate(out)


@proxy("vljepa_text", "V-JEPA → text 대응 (VL-JEPA 식)", 4, "VL-JEPA (ICLR 2026): frozen V-JEPA 2 특징에서 text embedding 을 예측. pool 의 (V-JEPA 특징, CLIP text emb of caption) 로 ridge 회귀를 배우고, 영상 특징으로 예측한 text emb 와 그 영상 prompt·caption 의 cos", en="VL-JEPA text")
def vljepa_text(ctx, lam=100.0):
    items = ctx.pool_items()   # 겹침 확인은 늘 (Codex pp r1)
    if "vl" not in _POOL:
        X = np.array([_phi(ctx.pool_raw(v))[:1024] for v, _ in items]); mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = (X - mu) / sd
        Y = _clip_text([c for _, c in items])
        W = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ Y)
        _POOL["vl"] = (W, mu, sd)
    W, mu, sd = _POOL["vl"]
    T = _clip_text(ctx.captions); out = []
    for i in range(ctx.n):
        y = ((_phi(_v3(ctx, i))[:1024] - mu) / sd) @ W
        out.append(float(y @ T[i] / (np.linalg.norm(y) + 1e-12)))
    return np.array(out)


@proxy("phyprobe_official", "PhyProbe 원본 evaluator (PE-Core-G14)", 4, "PhyProbe (NeurIPS 2026) 공개 package (pecore_paper) 의 위반 점수 raw logit 의 음수, 같은 4 초 clip. V-JEPA 가 아닌 PE-Core backbone 이고 학습에 VideoPhy2 가 들어 있음 (비교용 외부 evaluator)", en="PhyProbe (official)", external=True)
def phyprobe_official(ctx):
    import json as _json
    import os as _os
    p = _os.path.join(ctx._rawroot, "phyprobe", "scores.jsonl")
    if not _os.path.exists(p):
        raise FileNotFoundError(f"PhyProbe 점수 없음: {p} (phyprobe_score 를 먼저)")
    rec = {}
    for line in open(p, encoding="utf-8"):
        r = _json.loads(line); rec[r["video"]] = r
    sha = [ctx._sha.get(i) for i in range(ctx.n)]
    miss = [v for v in ctx.videos if v not in rec]
    if miss:
        raise FileNotFoundError(f"PhyProbe 점수가 빠진 영상 {len(miss)} 개")
    from utils_local.physical_aware.vjepa_proxy.extract import file_sha
    for i, v in enumerate(ctx.videos):   # 지금 clip 과 같은 내용에서 잰 점수인지
        s = sha[i] or file_sha(_os.path.join(ctx._clipdir, _os.path.basename(v)))
        if rec[v].get("clip_sha") != s:
            raise FileNotFoundError(f"PhyProbe 점수의 clip 이 지금과 다름: {v}")
    return -np.array([float(rec[v]["raw"]) for v in ctx.videos])
