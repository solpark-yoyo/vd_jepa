"""V-JEPA 2 원자료 추출 (GPU) — proxy plugin 이 CPU 로 읽을 영상별 npz.

모델: WMReward 공식 code 의 ViT-L encoder·predictor (wmreward_bon.build_models 그대로; target_encoder = encoder 복사, 공식과 같음).
전처리: 공식 compute_vjepa_loss_sliding_window 그대로 (decord 전 frame → [-1,1] → (x+1)·127.5 → Resize 256×256 bilinear → ClipToTensor → Normalize).
영상: db100 의 4 초 clip (record/<db>/clips/<이름>, WMReward·VideoPhy 가 잰 구간과 같음).

설정 (CONFIGS, 이름 = s<frame 간격><방향>_<mask>):
  frame 간격 s ∈ {1,2,4} 로 고른 frame 열에서 16 frame window 를 4 frame 간격으로 밂 (공식 stride 4). 방향 f = 시간 순, r = 같은 window 를 거꾸로.
  mask c<k> = 앞 k frame (k/2 tubelet) 이 context, 나머지를 predictor 로 예측 (공식 causal). rand = token 75 % 무작위 가림 (seed = 영상 이름·window).
  s1f_c8 = WMReward 공식 설정과 같음 (window 마다 1 − cos 평균, 영상 = window 최대) → 시험에서 기록된 WMReward 와 맞춰 봄.
판 (--raw_ver): v1 = CONFIGS_V1 (round 2), v2 = CONFIGS_V2 (round 3; 더 긴 시간 척도, 24 fps 로 다시 고른 열) — 판마다 폴더 record/<db>/vjepa_raw_<판>/ 따로.
npz 내용 (설정 cfg 마다):
  err_<cfg>     [W, P, 16, 16] float16  token 별 1 − cos(predictor 출력, layer_norm(target)) (P = 예측 tubelet 수)
  mean_<cfg>    [W] float64            window 별 위 값의 평균 (fp32 계산 → 공식 loss 와 같은 값)
  pers_<cfg>    [W, P, 16, 16] float16  causal 만: 같은 token 자리의 마지막 context tubelet target 으로 예측했을 때 1 − cos (정지 가정 기준선)
  feat_s<s><d>[_w<간격>]  [W, 8, 1024] float16    window 마다 layer_norm(target) 의 tubelet 별 token 평균 (궤적 곡률 등)
  n_frames, cfg_names (문자열), raw_ver
batch: --batch_size = 한 영상 안 같은 (간격, 방향) window 를 한 번에 encoder·predictor 에 넣는 수. window 마다 계산은 독립 (mask 도 window 마다).
이어 하기: 영상마다 npz (tmp → rename) 가 있고 raw_ver·cfg·clip sha256 이 같으면 건너뜀. condition.json (가중치 지문·설정) 이 다르면 멈춤.
여러 GPU: --num_gpus N → 영상 k 를 GPU k % N 이 맡음 (common/multi_gpu). 영상마다 파일 하나라 merge 없음 (부모가 다 있는지만 확인).

  python -m utils_local.physical_aware.vjepa_proxy.extract --list <db100>/record/<db>/list.csv --clips <db100>/record/<db>/clips \
         --out <exp>/record/<db>/vjepa_raw_v1 [--batch_size 8] [--num_gpus 2] [--limit 0]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

from utils_local.common import multi_gpu as MG
from utils_local.common.shard import add_shard_args, check_shard, shard_items
from utils_local.jepa_score.sv_trunc import sv_name

WIN, WSTRIDE, TUB, GRID = 16, 4, 2, 16
# (이름, frame 간격, 거꾸로, mask[, window 간격 (기본 WSTRIDE)]) — mask: ("causal", context frame 수) 또는 ("rand", 가리는 비율)
CONFIGS_V1 = [("s1f_c8", 1, False, ("causal", 8)), ("s1r_c8", 1, True, ("causal", 8)),
           ("s2f_c8", 2, False, ("causal", 8)), ("s2r_c8", 2, True, ("causal", 8)),
           ("s4f_c8", 4, False, ("causal", 8)), ("s4r_c8", 4, True, ("causal", 8)),
           ("s1f_c4", 1, False, ("causal", 4)), ("s1f_c12", 1, False, ("causal", 12)),
           ("s2f_c4", 2, False, ("causal", 4)), ("s2f_c12", 2, False, ("causal", 12)),
           ("s1f_rand", 1, False, ("rand", 0.75))]
# v2 (round 3, 2026-11-29): round 2 에서 긴 시간 척도 (간격 4) 가 가장 PC 와 맞아 척도를 더 넓힘. 간격 5 = 24 fps 의 4.8 fps (V-JEPA 2 사전학습 4 fps 에 가까운
#   가장 긴 간격: 간격 6 은 OpenVid 3.7 초 clip (24 fps 로 90 frame) 에서 16 frame 이 안 됨),
#   d1 = window 를 1 frame 씩 밂 (같은 척도에서 window 를 많이 봄).
CONFIGS_V2 = [("s3f_c8", 3, False, ("causal", 8)), ("s3r_c8", 3, True, ("causal", 8)),
              ("s5f_c8", 5, False, ("causal", 8)), ("s5r_c8", 5, True, ("causal", 8)),
              ("s4f_c4", 4, False, ("causal", 4)), ("s4f_c8_24", 4, False, ("causal", 8)), ("s4f_c12", 4, False, ("causal", 12)),
              ("s5f_c4", 5, False, ("causal", 4)), ("s5f_c12", 5, False, ("causal", 12)),
              ("s4f_c8_d1", 4, False, ("causal", 8), 1), ("s4r_c8_d1", 4, True, ("causal", 8), 1)]
#   (d1 = 간격 4 로 고른 열에서 window 를 1 칸 씩 (= 24 fps 열의 4 frame 씩) 밂, 기본은 4 칸 씩; 간격 4 열의 위상 (0 번 frame 부터) 은 하나)
# v3 (round 4, 2026-11-29 사용자: V-JEPA 를 쓴 탑티어 논문의 아이디어로 proxy): 24 fps 열의 간격 4 window (1 칸 씩) 하나에서 논문별 원자료를 더 저장
#   l1_<cfg>  [W, P]          V-JEPA 2-AC 계획 energy 꼴: 예측과 target (layer_norm) 의 L1 거리 (token·차원 평균) — 예측 tubelet 별
#   rel_<cfg> [W, 7]          VideoREPA (NeurIPS 2025) TRD 꼴: tubelet 마다 token 256 개의 cos 관계 행렬 G_t, 이웃 tubelet 사이 mean|G_t − G_{t−1}|
#   tok_<cfg> [W, 8, 4, 4, D] token 특징을 4×4 칸으로 평균 낸 것 (JEDi MMD·PhyProbe head·VL-JEPA 식 text 대응을 CPU 로)
CONFIGS_V3 = [("s4f_c8_v3", 4, False, ("causal", 8), 1)]
RAW_SETS = {"v1": CONFIGS_V1, "v2": CONFIGS_V2, "v3": CONFIGS_V3}
EXTRA = {"v3": ("l1", "rel", "tok")}
# 섭동 (pool 모드, PhyProbe 식 짝 라벨: 원본 > 섭동). 24 fps·4 초 frame 열 (길이 L) 에 적용, seed = 영상 이름.
PERTS = ("none", "rev", "shuffle", "freeze", "jump")
# 판마다 frame 열의 기준 fps: None = clip 의 frame 그대로 (v1; s1f_c8 = 공식 WMReward 재현), 24 = 시각 기준으로 24 fps 로 다시 고름 (v2;
#   OpenVid clip 이 24·25·30 fps 로 섞여 있어 같은 '간격' 이 다른 시간이 되지 않게; Codex v2 r1). 생성형 (24 fps) 은 그대로.
BASE_FPS = {"v1": None, "v2": 24.0, "v3": 24.0}
REQ = ("raw_ver", "cfg_names", "n_frames", "clip_sha")
# v2 부터 condition 에 계산 code 판을 적음 (계산을 바꾸면 이 값을 올림 → 옛 npz 를 섞지 않음). v1 은 이미 뽑은 원자료의 condition 꼴을 그대로 둠.
CODE_VER = "2026-11-29a"
ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RAW_VER, CONFIGS = "v1", CONFIGS_V1
CFG_NAMES = [c[0] for c in CONFIGS]


def use(ver):
    """원자료 판 고르기 (모듈 전역 RAW_VER·CONFIGS·CFG_NAMES)."""
    global RAW_VER, CONFIGS, CFG_NAMES
    if ver not in RAW_SETS:
        raise SystemExit(f"[vjepa_extract] --raw_ver 는 {list(RAW_SETS)}: {ver}")
    RAW_VER, CONFIGS = ver, RAW_SETS[ver]; CFG_NAMES = [c[0] for c in CONFIGS]


def wstride(c):
    return c[4] if len(c) > 4 else WSTRIDE


def feat_key(s, rev, ws):
    return f"feat_s{s}{'r' if rev else 'f'}" + (f"_w{ws}" if ws != WSTRIDE else "")


def raw_path(out, vid):
    n = sv_name(vid)
    return os.path.join(out, (n[:-4] if n.endswith(".npy") else n) + ".npz")   # 끝의 .npy 만 바꿈 (Codex v2 r1)


def raw_ok(path, clip_sha=None, ver=None):
    """npz 가 그 판 (ver, 기본 = 지금 판) 의 설정으로 끝까지 쓰였고 (clip_sha 를 주면) 같은 clip 내용에서 나왔는지."""
    ver = ver or RAW_VER
    try:
        with np.load(path, allow_pickle=False) as z:
            cfgs = RAW_SETS[ver]
            need = set(REQ) | {f"mean_{c[0]}" for c in cfgs} | {f"err_{c[0]}" for c in cfgs} \
                | {f"pers_{c[0]}" for c in cfgs if c[3][0] == "causal"} | {feat_key(c[1], c[2], wstride(c)) for c in cfgs}
            need |= {f"{k}_{c[0]}" for c in cfgs for k in EXTRA.get(ver, ())}
            if not need <= set(z.files):   # 배열이 빠진 npz 는 끝나지 않은 것으로 봄 (Codex v2 r1)
                return False
            ok = (str(z["raw_ver"]) == ver and list(map(str, z["cfg_names"])) == [c[0] for c in cfgs]
                  and (clip_sha is None or str(z["clip_sha"]) == clip_sha))
            if not ok or not all(np.all(np.isfinite(z[f"mean_{c[0]}"])) for c in cfgs):
                return False
            W = {c[0]: len(z[f"mean_{c[0]}"]) for c in cfgs}
            for c in cfgs:   # shape·유한성 (rand 의 NaN 은 가리지 않은 자리만이라 save_job 이 이미 확인; 여기서는 inf 만) (Codex v2s5)
                e = z[f"err_{c[0]}"]
                if W[c[0]] and (e.shape[0] != W[c[0]] or e.shape[-2:] != (GRID, GRID) or np.isinf(e).any()
                                or (c[3][0] == "causal" and (np.isnan(e).any() or not np.all(np.isfinite(z[f"pers_{c[0]}"]))))):
                    return False
            return all(not z[k].size or np.all(np.isfinite(z[k])) for k in z.files if k.startswith(("feat_", "l1_", "rel_", "tok_")))
    except Exception:
        return False


def file_sha(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def ckpt_fp(path, edge=64 << 20):
    """가중치 지문: 크기 + 앞·뒤 64 MB 의 sha256 (5 GB 전체 해시는 느린 /mnt 에서 수 분)."""
    st = os.stat(path); h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(edge)); f.seek(max(0, st.st_size - edge)); h.update(f.read(edge))
    return f"{st.st_size}:{h.hexdigest()}"


def read_list(path):
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        vids = [r["video"] for r in csv.DictReader(f)]
    if len(set(vids)) != len(vids) or len({sv_name(v) for v in vids}) != len(vids) or len({os.path.basename(v) for v in vids}) != len(vids):
        raise SystemExit(f"[vjepa_extract] {path}: 영상 이름 (또는 clip 파일 이름) 중복")
    return vids


def windows(n, step, ws=WSTRIDE):
    """frame 간격 step 으로 고른 열 (길이 L = ceil(n/step)) 위 16 frame window 의 시작 자리 (그 열 기준, ws 간격)."""
    L = len(range(0, n, step))
    return list(range(0, L - WIN + 1, ws)) if L >= WIN else []


def rand_mask(vid, cfg, w, n_tok, ratio):
    """window 마다 seed 고정 무작위 mask (영상 이름·설정·window 로만 정해짐 → batch·GPU 수와 무관)."""
    import torch
    seed = int(hashlib.sha256(f"{vid}|{cfg}|{w}".encode()).hexdigest()[:8], 16)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_tok, generator=g)
    n_mask = int(n_tok * ratio)
    return perm[:n_tok - n_mask].sort()[0], perm[n_tok - n_mask:].sort()[0]


def resample_idx(n, fps, base):
    """n frame (fps) 을 base fps 시각으로 다시 고른 index: k 번째 = round(k · fps / base), n 안에서."""
    out, k = [], 0
    while True:
        i = int(round(k * fps / base))
        if i >= n:
            return out
        out.append(i); k += 1


def perturb(fr, pert, name):
    """frame 목록에 섭동 (PhyProbe 식 '물리 위반' 대조; 길이는 그대로). seed = 영상 이름 (batch·GPU 수와 무관)."""
    L = len(fr)
    if pert == "none":
        return fr
    if pert == "rev":                                         # 시간 거꾸로 (중력·인과 방향 위반)
        return fr[::-1]
    if pert == "shuffle":                                     # 8 토막을 seed 무작위 순서로 (불연속)
        rng = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
        cuts = np.linspace(0, L, 9).astype(int); order = rng.permutation(8)
        if (order == np.arange(8)).all():
            order = order[::-1]
        return [f for k in order for f in fr[cuts[k]:cuts[k + 1]]]
    if pert == "freeze":                                      # 가운데 1/3 을 멈췄다가 원래 시각으로 점프
        a, b = L // 3, 2 * L // 3
        return fr[:a] + [fr[a]] * (b - a) + fr[b:]
    if pert == "jump":                                        # 절반부터 L/4 앞으로 순간 이동, 끝은 마지막 frame 유지
        h, d = L // 2, L // 4
        return fr[:h] + [fr[min(L - 1, t + d)] for t in range(h, L)]
    raise ValueError(f"모르는 섭동 {pert}")


def load_clip(wm, path, device, base_fps=None, center_sec=0.0, pert="none", name=""):
    """공식 전처리 → [C, T, 256, 256] (model dtype fp32). base_fps 를 주면 시각 기준으로 그 fps 로 frame 을 다시 고름.
    center_sec > 0 (pool 모드): 원본 영상 가운데 center_sec 초만 자른 뒤 다시 고름. pert: 섭동 (pool 모드)."""
    import torch
    from decord import VideoReader
    from utils_local.physical_aware.wmreward_bon import frames_to_tensor, load_frames
    fr = load_frames(path)
    if base_fps or center_sec:
        fps = VideoReader(str(path)).get_avg_fps()
        if not fps or fps <= 0:
            raise RuntimeError(f"{path}: fps 를 못 읽음")
    if center_sec:
        need = int(round(center_sec * fps))
        if len(fr) < need:
            raise RuntimeError(f"{path}: {len(fr)} frame < {center_sec} 초")
        st = (len(fr) - need) // 2; fr = fr[st:st + need]
    if base_fps:
        fr = [fr[i] for i in resample_idx(len(fr), fps, base_fps)]
    fr = perturb(fr, pert, name)
    v = frames_to_tensor(fr).to(device)                          # [1, C, T, H, W] in [-1, 1]
    tf = wm.build_pt_video_transform(256)
    x = tf(((v + 1.0) * 127.5)[0].permute(1, 0, 2, 3))           # 공식: video_255[b].permute(1,0,2,3) → transform
    return x.to(torch.float32)


class Job:
    """한 영상의 window 들 (설정마다 결과를 out 에 모음)."""
    def __init__(self, vid, x, clip_sha):
        self.vid, self.x, self.n, self.clip_sha = vid, x, x.shape[1], clip_sha
        self.out = {}


def win_clip(x, step, rev, w0):
    """frame 간격 step 열의 window [w0, w0+16). rev = 같은 window 를 시간 거꾸로 (바로·거꾸로 가 같은 frame 을 봄; Codex r2)."""
    c = x[:, ::step][:, w0:w0 + WIN]
    return c.flip(1) if rev else c


def run_batch(models, items, device, gws=WSTRIDE):
    """items: [(job, step, rev, w0)] 같은 (step, rev, window 간격 gws) 를 모은 window 묶음 → 각 설정의 err·mean·pers, feat 를 job.out 에 넣음."""
    import torch
    import torch.nn.functional as F
    enc, tgt, pred = models
    clips = torch.stack([win_clip(j.x, s, r, w0) for j, s, r, w0 in items]).to(device)   # [B, C, 16, H, W]
    B = clips.shape[0]
    with torch.no_grad():
        h = tgt(clips)
        h = torch.stack([F.layer_norm(hi, (hi.size(-1),)) for hi in h])                          # [B, N, D] 공식 forward_target
        D = h.shape[-1]; T = WIN // TUB
        hv = h.view(B, T, GRID * GRID, D)
        feat = hv.mean(2)                                                                       # [B, 8, D]
        step, rev = items[0][1], items[0][2]
        for c in CONFIGS:
            name, s, r, (mode, arg) = c[:4]
            if s != step or r != rev or wstride(c) != gws:
                continue
            if mode == "causal":
                ctx = arg // TUB; n_ctx = ctx * GRID * GRID
                m_enc = torch.arange(n_ctx, device=device).unsqueeze(0).repeat(B, 1)
                m_pred = torch.arange(n_ctx, T * GRID * GRID, device=device).unsqueeze(0).repeat(B, 1)
            else:
                ms = [rand_mask(j.vid, name, w0, T * GRID * GRID, arg) for j, _, _, w0 in items]
                m_enc = torch.stack([a for a, _ in ms]).to(device); m_pred = torch.stack([b for _, b in ms]).to(device)
            z = pred(enc(clips, m_enc), m_enc, m_pred)
            z = F.layer_norm(z, (z.size(-1),))
            ht = torch.gather(h, 1, m_pred.unsqueeze(-1).expand(-1, -1, D))
            err = 1 - F.cosine_similarity(z, ht, dim=-1)                                        # [B, K]
            mean = err.mean(1)
            if EXTRA.get(RAW_VER) and mode == "causal":
                P3 = T - ctx
                l1 = (z - ht).abs().mean(-1).view(B, P3, GRID * GRID).mean(-1)                      # [B, P] V-JEPA 2-AC energy 꼴
                hn = F.normalize(hv, dim=-1); G = hn @ hn.transpose(-1, -2)                       # [B, 8, 256, 256] token 관계
                rel = (G[:, 1:] - G[:, :-1]).abs().mean((-1, -2))                                 # [B, 7]
                tok = F.avg_pool2d(hv.view(B * T, GRID, GRID, D).permute(0, 3, 1, 2), 4).permute(0, 2, 3, 1).reshape(B, T, 4, 4, D)
                for b, (j, _, _, w0) in enumerate(items):
                    x3 = j.out.setdefault(name + "#x", {"l1": {}, "rel": {}, "tok": {}})
                    x3["l1"][w0] = l1[b].double().cpu().numpy(); x3["rel"][w0] = rel[b].double().cpu().numpy()
                    x3["tok"][w0] = tok[b].half().cpu().numpy()
            if mode == "causal":
                last = hv[:, ctx - 1]                                                             # [B, 256, D]
                P = T - ctx
                pers = 1 - F.cosine_similarity(last.unsqueeze(1).expand(-1, P, -1, -1), hv[:, ctx:], dim=-1)   # [B, P, 256]
            for b, (j, _, _, w0) in enumerate(items):
                o = j.out.setdefault(name, {"err": {}, "mean": {}, "pers": {}})
                if mode == "causal":
                    o["err"][w0] = err[b].view(T - ctx, GRID, GRID).half().cpu().numpy()
                    o["pers"][w0] = pers[b].view(T - ctx, GRID, GRID).half().cpu().numpy()
                else:
                    full = torch.full((T * GRID * GRID,), float("nan"), device=device)
                    full[m_pred[b]] = err[b]
                    o["err"][w0] = full.view(T, GRID, GRID).half().cpu().numpy()
                o["mean"][w0] = float(mean[b].double().cpu())
        for b, (j, s, r, w0) in enumerate(items):
            j.out.setdefault(feat_key(s, r, gws), {})[w0] = feat[b].half().cpu().numpy()


def save_job(out_dir, j):
    arrs = {"raw_ver": np.array(RAW_VER), "cfg_names": np.array(CFG_NAMES), "n_frames": np.array(j.n), "clip_sha": np.array(j.clip_sha)}
    for c in CONFIGS:
        name, s, r, (mode, _) = c[:4]
        ws = windows(j.n, s, wstride(c)); o = j.out.get(name, {"err": {}, "mean": {}, "pers": {}})
        if not ws:   # window 가 없으면 그 설정의 proxy 를 못 냄 → 끝난 것으로 남기지 않음 (Codex v3 r1·r2)
            raise RuntimeError(f"{j.vid} {name}: frame {j.n} 개로 16 frame window 를 못 만듦 (clip 이 짧음)")
        if sorted(o["mean"]) != ws:
            raise RuntimeError(f"{j.vid} {name}: window 가 빠짐 ({sorted(o['mean'])} != {ws})")
        arrs[f"mean_{name}"] = np.array([o["mean"][w] for w in ws], np.float64)
        arrs[f"err_{name}"] = np.stack([o["err"][w] for w in ws]) if ws else np.zeros((0,), np.float16)
        if mode == "causal":
            arrs[f"pers_{name}"] = np.stack([o["pers"][w] for w in ws]) if ws else np.zeros((0,), np.float16)
        for k in EXTRA.get(RAW_VER, ()):
            x3 = j.out.get(name + "#x", {}).get(k, {})
            if sorted(x3) != ws:
                raise RuntimeError(f"{j.vid} {name} {k}: window 가 빠짐")
            arrs[f"{k}_{name}"] = np.stack([x3[w] for w in ws]) if ws else np.zeros((0,), np.float32)
    for s, r, g in sorted({(c[1], c[2], wstride(c)) for c in CONFIGS}):
        k = feat_key(s, r, g); f = j.out.get(k, {}); ws = windows(j.n, s, g)
        arrs[k] = np.stack([f[w] for w in ws]) if ws else np.zeros((0,), np.float16)
    for k, v in arrs.items():   # NaN 은 rand 설정의 가리지 않은 (예측 안 한) token 자리에만 허용
        if v.dtype.kind != "f" or not v.size:
            continue
        rand = k.startswith("err_") and dict((c[0], c[3][0]) for c in CONFIGS)[k[4:]] == "rand"   # noqa: E501
        bad = ~np.isfinite(v) & ~np.isnan(v) if rand else ~np.isfinite(v)
        if rand and v.ndim == 4:   # window 마다 NaN 수 = 가리지 않은 token 수 여야 함
            n_keep = v.shape[1] * v.shape[2] * v.shape[3] - int(v.shape[1] * v.shape[2] * v.shape[3] * dict((c[0], c[3][1]) for c in CONFIGS)[k[4:]])
            if any(int(np.isnan(w).sum()) != n_keep for w in v):
                raise RuntimeError(f"{j.vid} {k}: 예측 token 에 NaN")
        if bad.any():
            raise RuntimeError(f"{j.vid} {k}: 유한하지 않은 값")
    p = raw_path(out_dir, j.vid); tmp = p + f".tmp.{os.getpid()}.npz"
    np.savez(tmp, **arrs); os.replace(tmp, p)


def condition(a):
    from utils_local.physical_aware.wmreward_bon import VITL_LOCAL, WM_ROOT, git_head
    st = os.stat(VITL_LOCAL)
    pool = {"pool_root": os.path.relpath(os.path.realpath(a.data_root), ROOT), "center_sec": a.center_sec, "perts": a.perts} if getattr(a, "data_root", "") else {}
    v3 = {"vjepa2_commit": git_head(os.path.join(WM_ROOT, "vjepa2")), "extract_sha": file_sha(os.path.abspath(__file__))} if RAW_VER == "v3" else {}   # Codex v3 r1
    return {"raw_ver": RAW_VER, **pool, **v3, **({"base_fps": BASE_FPS[RAW_VER], "code_ver": CODE_VER} if RAW_VER != "v1" else {}), "configs": [[c[0], c[1], c[2], list(c[3])] + list(c[4:]) for c in CONFIGS], "win": WIN, "wstride": WSTRIDE,
            "ckpt": os.path.relpath(VITL_LOCAL, ROOT), "ckpt_fp": ckpt_fp(VITL_LOCAL), "ckpt_size": st.st_size, "wmreward_commit": git_head(WM_ROOT)}


def check_condition(a):
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "condition.json"); c = condition(a)
    if os.path.exists(p):
        old = json.load(open(p, encoding="utf-8"))
        if old != c:
            raise SystemExit(f"[vjepa_extract] {p} 와 지금 설정이 다름 → 다른 --out 을 쓰거나 지우고 다시 ({old} != {c})")
    else:
        tmp = p + f".tmp.{os.getpid()}"
        json.dump(c, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, p)


_SHA = {}


def clip_of(a, v):
    """db 모드: <clips>/<파일 이름> (db100 의 4 초 clip). pool 모드 (--data_root): <data_root>/<목록 경로> (원본 영상, 가운데 4 초를 자름)."""
    return os.path.join(a.data_root, v) if a.data_root else os.path.join(a.clips, os.path.basename(v))


def clip_sha(a, v):
    p = clip_of(a, v)
    if p not in _SHA:
        _SHA[p] = file_sha(p)
    return _SHA[p]


def item_id(v, pert):
    return v if pert == "none" else f"{v}#p={pert}"


def items_of(a, vids):
    """(영상, 섭동) 항목. pool 모드 (--perts) 가 아니면 섭동 none 하나."""
    perts = [p for p in a.perts.split(",") if p] if a.perts else ["none"]
    return [(v, p) for v in vids for p in perts]


def todo(a, items):
    """npz 가 없거나, 옛 판이거나, clip 내용 (sha256) 이 바뀐 항목."""
    return [(v, p) for v, p in items if not raw_ok(raw_path(a.out, item_id(v, p)), clip_sha(a, v))]


def run(a):
    import torch
    from utils_local.physical_aware.wmreward_bon import build_models, load_official
    from utils_local.common.progress import pbar
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    vids = read_list(a.list)[: a.limit or None]
    mine = shard_items(items_of(a, vids), a.shard_id, a.num_shards)
    left = todo(a, mine)
    print(f"[vjepa_extract] shard {a.shard_id}/{a.num_shards}: {len(mine)} 항목, 남은 {len(left)}", flush=True)
    if not left:
        return 0
    wm, backbones, _ = load_official()
    models = build_models(backbones, device=a.device)
    groups = sorted({(c[1], c[2], wstride(c)) for c in CONFIGS})
    bar = pbar(total=len(mine), desc=f"vjepa_raw s{a.shard_id}", unit="video"); bar.update(len(mine) - len(left))
    for vid, pert in left:
        t0 = time.time(); iid = item_id(vid, pert)
        j = Job(iid, load_clip(wm, clip_of(a, vid), a.device, BASE_FPS[RAW_VER], a.center_sec if a.data_root else 0.0, pert, vid), clip_sha(a, vid))
        for s, r, g in groups:
            ws = windows(j.n, s, g)
            for i in range(0, len(ws), a.batch_size):
                run_batch(models, [(j, s, r, w0) for w0 in ws[i:i + a.batch_size]], a.device, g)
        save_job(a.out, j)
        bar.update(1); bar.set_postfix_str(f"{time.time() - t0:.1f}s")
    bar.close()
    return 0


def check_in_workdir(path):
    """결과는 ROOT/workdir/ 안에만 (Codex v2 r1)."""
    if not os.path.realpath(path).startswith(os.path.join(ROOT, "workdir") + os.sep):
        raise SystemExit(f"[vjepa_proxy] 결과 경로는 {ROOT}/workdir/ 안이어야 함: {path}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True); ap.add_argument("--clips", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=8, help="한 번에 넣는 window 수 (GPU 당)")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--raw_ver", default="v1", help=f"원자료 판 (설정 묶음): {list(RAW_SETS)}")
    ap.add_argument("--data_root", default="", help="pool 모드: 목록의 video 를 이 폴더의 원본에서 읽고 가운데 --center_sec 초를 자름 (--clips 대신)")
    ap.add_argument("--center_sec", type=float, default=4.0)
    ap.add_argument("--perts", default="", help=f"pool 모드 섭동 목록 (쉼표; {','.join(PERTS)}). 비우면 none 하나")
    MG.add_args(ap); add_shard_args(ap)
    a = ap.parse_args(argv)
    use(a.raw_ver)
    if os.path.basename(os.path.normpath(a.out)) != f"vjepa_raw_{a.raw_ver}":
        raise SystemExit(f"[vjepa_extract] --out 의 마지막 폴더는 vjepa_raw_{a.raw_ver} 여야 함: {a.out}")
    check_in_workdir(a.out)
    if a.batch_size < 1:
        raise SystemExit("[vjepa_extract] --batch_size ≥ 1")
    check_shard(a.shard_id, a.num_shards)
    if bool(a.clips) == bool(a.data_root):
        raise SystemExit("[vjepa_extract] --clips (db 모드) 와 --data_root (pool 모드) 중 하나만")
    bad = [p for p in a.perts.split(",") if p and p not in PERTS]
    if bad or (a.perts and not a.data_root):
        raise SystemExit(f"[vjepa_extract] --perts 는 pool 모드 (--data_root) 에서만, {PERTS} 중: {bad}")
    check_condition(a)
    vids = read_list(a.list)[: a.limit or None]
    its = items_of(a, vids)
    if a.num_gpus > 1:
        rc = MG.run_on_gpus("utils_local.physical_aware.vjepa_proxy.extract", argv, a.num_gpus, os.path.join(a.out, "log"),
                            done_fn=lambda: len(its) - len(todo(a, its)), total=len(its), desc=f"vjepa_raw ×{a.num_gpus}gpu")
        if rc:
            return rc
        miss = todo(a, its)
        if miss:
            print(f"[vjepa_extract] 빠진 영상 {len(miss)} 개 {miss[:3]}", flush=True); return 3
        return 0
    if not MG.device_ok(a.device) and a.num_shards > 1:
        raise SystemExit(f"[vjepa_extract] worker device 는 cuda: {a.device}")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
