"""`vjs_infonce` (B18, owner 2026-11-18 최종 식): 학습 DB 의 Full VJS 로 나눈 positive (위 90 %) · negative (아래 10 %) clean feature 로
batch 안 multi-positive InfoNCE 항을 L_FM 에 더함. 표시 이름 "ours (vjs_infonce)".

  f(·)  = V-JEPA 2 encoder token 평균 (jepa_grad.embed) 을 L2 정규화; 입력 = Wan VAE decode → clamp((·+1)/2, 0, 1) → frame_index (가운데 창,
          jepa_T 8 · stride 2) → jepa_grad.preprocess_diff (aprx_vjs_loss 와 같은 경로·같은 V-JEPA 2 ckpt).
  z̄_c = f(Dec(x0_c)) 학습 DB 20 clip 모두 — 학습 전에 한 번 (no_grad, 고정).
  step (b18_train): batch B clip = negative n_neg 개 + positive B − n_neg 개 (비복원, negative 가 모자라면 전부). positive anchor i 마다
    x_t = (1−σ_i)x0_i + σ_i ε_i, x̂0_i = x_t − σ_i·v_θ (backbone.WanBackend.x0hat = Wan flow 규약), z_i = f(Dec(x̂0_i)) (grad).
    Pos_i (K = n_pos 개) = [z̄_i (자기 clean)] + batch 의 다른 positive 의 z̄ (batch 순서) 에서 K−1 개, 모자라면 전역 positive bank (step 마다 고정 순서) 에서
    채움 (bank 에서 온 수를 기록). Neg_B = batch negative 의 z̄.
    L_con^(i) = −(1/K) Σ_{j∈Pos_i} log[ exp(cos(z_i,z̄_j)/τ) / ( Σ_{j'∈Pos_i} exp(cos(z_i,z̄_j')/τ) + Σ_{n∈Neg_B} exp(cos(z_i,z̄_n)/τ) ) ]
    (K = 1 = 보통 InfoNCE), L = (1/|P_B|) Σ_{i∈P_B} [ L_FM^(i) + λ·L_con^(i) ], λ = gradnorm λ0·‖g_FM‖/‖g_con‖ (λ0 0.1, aprx_vjs_loss 와 같음) 또는 fixed.
    negative 는 FM 대상이 아님.
gradient (aprx_vjs_loss 와 같은 envelope): ① no_grad v (batch) → x̂0 ② transformer 를 CPU 로 (offload_transformer) → anchor 마다 decode → frame grad →
  ∂L_con^(i)/∂frame (V-JEPA 1 차 미분) × clamp 마스크 → 반복 frame 합 (merge_repeated) → jepa_grad.wan_decode_vjp (clamp_grad=True, frame_repeat "sum")
  = g_i = ∂L_con^(i)/∂x̂0_i  ③ transformer 를 GPU 로 → anchor 마다 grad forward v_i, L_FM^(i), surrogate_i = Σ v_i·(−σ_i g_i) (∂x̂0/∂v = −σ) →
  g_FM += ∇L_FM^(i)/|P_B|, g_con += ∇surrogate_i/|P_B| (anchor 마다 backward 해 더함 → VRAM ≈ anchor 하나 분량). partner 는 고정 feature (no grad).
  grad forward 의 v 는 같은 입력의 다시 계산 (dropout 없음) → ① 의 v 와 같음.
  근사 (aprx_vjs_loss 와 같은 것, 의도): wan_decode_vjp 는 latent frame 마다 앞 frame 의 causal cache 를 no_grad 로 채워 cache 를 통한 gradient 를 버림
  (메모리판). 그 밖의 경로는 정확 (test_b18: decode 를 cache 없는 가짜로 바꾸면 anchor 별 누적 gradient = 전체 autograd).
InfoNCE 출처: van den Oord et al. 2018 (CPC); multi-positive 꼴 = Khosla et al. NeurIPS 2020 SupCon L^sup_out (positive 평균을 log 밖에서).
--lazy_data 1 (b18_train): 시작할 때 모든 clip 의 z̄ 를 계산하지 않고, 쓰는 순간 CleanFeats 가 계산해 <out>/clean_feats/<stem>.pt 에 저장·재사용 (값은 같은 식)."""
import math
import os

import torch
import torch.nn.functional as F

from utils_local.jepa_reward import jepa_grad as JG
from utils_local.jepa_reward.aux import frame_index
from utils_local.lora_train.losses.aprx_vjs import clamp_frames, merge_repeated
from utils_local.lora_train.losses.base import Loss

TAU_DEFAULT = 0.1


def infonce(z, zpos, zneg, tau):
    """z [D] (정규화), zpos [K, D] (첫 줄 = 자기 clean), zneg [N, D] (N ≥ 0) → (L_con 스칼라, 통계).
    L = −(1/K) Σ_j log softmax([z·zpos; z·zneg]/τ)_j  (j = positive)."""
    sp = zpos @ z / tau
    sn = zneg @ z / tau
    den = torch.logsumexp(torch.cat([sp, sn]), dim=0)
    loss = -(sp - den).mean()
    st = {"cos_self": float(sp[0].detach() * tau), "cos_pos": float((sp * tau).detach().mean()),
          "cos_neg": float((sn * tau).detach().mean()) if len(sn) else float("nan")}
    return loss, st


def pick_partners(i, batch_pos, bank_order, K):
    """anchor = batch_pos[i] (전역 positive 번호). → (Pos 번호 목록 K 개: 자기 먼저, batch 의 다른 positive (batch 순서), 모자라면 bank_order 순서;
    bank 에서 온 수). 같은 clip 은 두 번 쓰지 않음; 전역 positive 가 K 보다 적으면 있는 만큼."""
    own = batch_pos[i]
    out = [own] + [p for j, p in enumerate(batch_pos) if j != i][:K - 1]
    nb = 0
    for p in bank_order:
        if len(out) >= K:
            break
        if p not in out:
            out.append(p); nb += 1
    return out, nb


class CleanFeats:
    """번호 → clean feature z̄ (self.zpos·zneg 자리에 tensor 대신 들어감). <folder>/<stem>.pt = {"z": [D] (CPU), "fp": 입력 지문} (tmp → rename);
    지문이 다르면 (다른 latent·VAE·V-JEPA·창) 다시 계산. RAM 에는 최근 cap 개만."""

    def __init__(self, loss, lat, stems, folder, fp, dev, cap=4096):
        from utils_local.lora_train.lazy_data import LRU
        self.loss, self.lat, self.stems, self.folder, self.fp, self.dev = loss, lat, stems, folder, fp, dev
        self.lru = LRU(cap, self._load)
        self.n_computed = 0
        os.makedirs(folder, exist_ok=True)

    def __len__(self):
        return len(self.stems)

    def _load(self, i):
        p = os.path.join(self.folder, self.stems[i] + ".pt")
        if os.path.exists(p):
            d = torch.load(p, map_location="cpu", weights_only=True)
            if d.get("fp") == self.fp:
                return d["z"]
        z = self.loss.clean_feats(self.lat[i][None], self.dev)[0].cpu()
        self.n_computed += 1
        tmp = f"{p}.tmp.{os.getpid()}"
        torch.save({"z": z, "fp": self.fp}, tmp)
        os.replace(tmp, p)
        return z

    def __getitem__(self, ids):
        ids = list(range(len(self.stems))[ids]) if isinstance(ids, slice) else list(ids)
        if not ids:
            return self.lru.get(0)[None][:0].to(self.dev)
        return torch.stack([self.lru.get(int(i)) for i in ids]).to(self.dev)


class VjsInfoNCELoss(Loss):
    """b18_train 이 setup → step 을 부름 (train.py 의 hook 이 아님: batch 가 positive·negative 로 나뉨)."""
    name = "vjs_infonce"
    aux_name = "con"

    def __init__(self, a):
        super().__init__(a)
        t = getattr(a, "tau", None)
        self.tau = float(TAU_DEFAULT if t is None else t)
        if not (math.isfinite(self.tau) and self.tau > 0):
            raise SystemExit(f"[vjs_infonce] τ 는 양수: {self.tau}")
        self.lambda_mode = getattr(a, "lambda_mode", None) or "gradnorm"
        if self.lambda_mode not in ("fixed", "gradnorm"):
            raise SystemExit(f"[vjs_infonce] --lambda_mode 는 fixed|gradnorm: {self.lambda_mode}")
        l0 = getattr(a, "lambda0", None)
        self.lambda0 = float(0.1 if l0 is None else l0)
        if not (math.isfinite(self.lambda0) and self.lambda0 >= 0):
            raise SystemExit(f"[vjs_infonce] λ0 는 0 이상: {self.lambda0}")
        k = getattr(a, "n_pos", None)
        self.K = int(1 if k is None else k)
        if self.K < 1:
            raise SystemExit(f"[vjs_infonce] --n_pos ≥ 1: {self.K}")

    def conf(self):
        a = self.a
        return {"tau": self.tau, "lambda_mode": self.lambda_mode, "lambda0": self.lambda0, "n_pos": self.K,
                "batch_clips": a.batch_clips, "n_neg_batch": a.n_neg_batch, "jepa_T": a.jepa_T, "jepa_stride": a.jepa_stride,
                "window": "center (aux.frame_index)", "feature": "mean tokens, L2", "form": "infonce_multipos(self first, batch pos, bank fill; batch neg)",
                "clamp_grad": "decoder", "frame_repeat": "sum", "fm": "batch positives only", "grad": "per-anchor accumulate"}

    # ---- 무거운 부분 (시험에서 바꿔 끼움)
    def load(self, dev):
        import diffusers
        from utils_local.lora_train.losses.aprx_vjs import _set_sdp, _sdp_flags
        if self.bk is not None and self.bk.name == "cogvideox":     # CogVideoX VAE: backend 의 decode·VJP (aprx_vjs 와 같은 경로)
            self.vae = self.bk.load_vae(self.a.ckpt, dev)
            sdp = _sdp_flags(); self.vj = JG.load_vjepa2(self.a.vjepa, dev); _set_sdp(sdp)
            return
        vae = diffusers.AutoencoderKLWan.from_pretrained(self.a.ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(dev)
        for p in vae.parameters():
            p.requires_grad_(False)
        self.vae = vae
        sdp = _sdp_flags(); self.vj = JG.load_vjepa2(self.a.vjepa, dev); _set_sdp(sdp)     # Wan attention 도 flash SDPA 그대로
        self.mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)

    bk = None
    _parked = False                                            # True = VAE·V-JEPA 가 CPU 에 있음 (offload 1 에서 transformer forward 동안)

    def _models_to(self, dev, parked):
        self.vae.to(dev); self.vj.to(dev); self._parked = parked

    def decode(self, z):
        if self.bk is not None and self.bk.name == "cogvideox":
            return self.bk.decode(self.vae, z)
        return self.vae.decode(z * self.std + self.mean).sample

    def decode_vjp(self, z, gu, iu):
        if self.bk is not None and self.bk.name == "cogvideox":
            return self.bk.decode_vjp(self.vae, z, gu, iu)
        return JG.wan_decode_vjp(self.vae, z, gu, self.mean, self.std, iu, clamp_grad=True, frame_repeat="sum")

    def features(self, fr01):
        with JG.math_sdpa():
            return F.normalize(JG.embed(self.vj, JG.preprocess_diff(fr01)), dim=-1)

    # ----
    def clean_feats(self, lat, dev):
        """lat: [K, C, F, h, w] (CPU) → [K, D] (no_grad, device), clip 하나씩."""
        out = []
        parked = self._parked
        if parked:
            self._models_to(dev, False)
        try:
            with torch.no_grad():
                for i in range(len(lat)):
                    z = lat[i:i + 1].to(dev).float()
                    if self.bk is not None and self.bk.name == "cogvideox":     # 저장 latent [C, F, h, w] → backend 의 [F, C, h, w]
                        z = z.permute(0, 2, 1, 3, 4)
                    fr, _ = clamp_frames(self.decode(z), self.idx)
                    out.append(self.features(fr))
        finally:
            if parked:
                self._models_to("cpu", True)
        return torch.cat(out)

    def setup(self, ctx):
        """ctx: dev, pos_lat [P,…], neg_lat [N,…] (CPU) → self.zpos [P, D], self.zneg [N, D]."""
        if len(ctx["pos_lat"]) == 0 or len(ctx["neg_lat"]) == 0:
            raise SystemExit(f"[vjs_infonce] positive {len(ctx['pos_lat'])} · negative {len(ctx['neg_lat'])} — 둘 다 1 개 이상")
        dev = ctx["dev"]
        self.bk = ctx.get("bk")
        if getattr(self, "vae", None) is None:
            self.load(dev)
        n_fr = (ctx["pos_lat"][0].shape[1] - 1) * 4 + 1
        self.idx = frame_index(n_fr, self.a.jepa_T, self.a.jepa_stride)
        if ctx.get("clean_dir"):                                   # --lazy_data 1: 쓰는 순간 계산·디스크 저장
            self.zpos = CleanFeats(self, ctx["pos_lat"], ctx["pos_stems"], ctx["clean_dir"], ctx["clean_fp"], dev)
            self.zneg = CleanFeats(self, ctx["neg_lat"], ctx["neg_stems"], ctx["clean_dir"], ctx["clean_fp"], dev)
        else:
            self.zpos = self.clean_feats(torch.stack(list(ctx["pos_lat"])), dev)
            self.zneg = self.clean_feats(torch.stack(list(ctx["neg_lat"])), dev)
        if bool(getattr(self.a, "offload_transformer", 0)) and dev.type == "cuda":
            self._models_to("cpu", True)

    def step(self, ctx, b, c, params):
        """b = WanBackend.prepare 를 거친 positive anchor batch [n_p] + "pos_ids" (전역 positive 번호), "neg_ids" (전역 negative 번호), "bank" (bank 순서).
        → (g_FM list, g_con list (각 = anchor 평균의 θ gradient), L_FM 평균 float, L_con 평균 float, 통계)."""
        bk, tr, dev = ctx["bk"], ctx["tr"], ctx["dev"]
        n = b["xt"].shape[0]
        off = bool(getattr(self.a, "offload_transformer", 0)) and dev.type == "cuda"
        tr.eval()
        with torch.no_grad():
            x0hat = bk.x0hat(b, bk.forward(tr, b, c, False, dev))
        if off:
            tr.to("cpu"); torch.cuda.empty_cache(); self._models_to(dev, False)
        g = torch.zeros_like(x0hat)
        lcs, sts, nbank = [], [], 0
        try:
            zn = self.zneg[list(b["neg_ids"])] if len(b["neg_ids"]) else self.zneg[:0]     # lazy 면 VAE decode 가 있어 transformer 를 내린 뒤
            for i in range(n):                                     # anchor 마다 decode·V-JEPA·VJP (VRAM = anchor 하나 분량)
                pids, nb = pick_partners(i, list(b["pos_ids"]), list(b["bank"]), self.K)
                nbank += nb
                with torch.no_grad():
                    vid = self.decode(x0hat[i:i + 1])
                fr, cmask = clamp_frames(vid, self.idx)
                del vid
                fr.requires_grad_(True)
                with torch.enable_grad():
                    z = self.features(fr)[0]
                    li, st = infonce(z, self.zpos[pids], zn, self.tau)
                    gfr = torch.autograd.grad(li, fr)[0] * cmask
                gu, iu = merge_repeated(gfr, self.idx)
                g[i:i + 1] = self.decode_vjp(x0hat[i:i + 1], gu, iu)
                lcs.append(float(li)); sts.append(st)
                del fr, gfr, gu, z
        finally:
            if off:
                self._models_to("cpu", True); torch.cuda.empty_cache(); tr.to(dev)
        tr.train()
        coef = (bk.dx0_dv(b) * g).detach()                         # ∂L_con/∂v = (∂x̂0/∂v)·g = −σ·g
        g_fm = [torch.zeros_like(p) for p in params]; g_con = [torch.zeros_like(p) for p in params]
        fms = []
        for i in range(n):                                         # anchor 마다 grad forward·backward 를 더함
            bi = {k: (v[i:i + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n else v) for k, v in b.items()}
            v = bk.forward(tr, bi, c[i:i + 1], True, dev)
            fm = bk.per_sample(v, bi).mean() / n
            sur = (v * coef[i:i + 1]).sum() / n
            gf = torch.autograd.grad(fm, params, retain_graph=True, allow_unused=True)
            gc = torch.autograd.grad(sur, params, allow_unused=True)
            for k in range(len(params)):
                if gf[k] is not None:
                    g_fm[k] += gf[k]
                if gc[k] is not None:
                    g_con[k] += gc[k]
            fms.append(float(fm) * n)
            del v, fm, sur, gf, gc
        st = {k: sum(x[k] for x in sts) / n for k in sts[0]}
        st["n_from_bank"] = nbank
        st["n_anchor"] = n
        st["n_neg"] = len(b["neg_ids"])
        return g_fm, g_con, sum(fms) / n, sum(lcs) / n, st
