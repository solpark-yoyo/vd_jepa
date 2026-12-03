"""full VJS 의 입력 gradient 를 근사하는 방법 비교 (정확 gradient 대비 방향·크기·VRAM·시간). 2026-11-24 사용자 지시.

  python -m utils_local.physical_aware.vjs_grad_bench run --data_root <dir> --list <list.csv> --model_key <vjepa2 dir>
      --T 8 --stride 6 --methods exact,rsvd_k8,fwd_n16,hcg_m4 --record_dir <record> [--jac_chunk 8] [--ref_chunk 1]
  python -m utils_local.physical_aware.vjs_grad_bench table --rows <record>/rows.jsonl --out_dir <eval>

정의 (jepa_score/vjepa2_score.py 의 VJS 와 같음):
  f(x) = V-JEPA 2 encoder token 평균 [K = 1024], x = 정규화 입력 [1, T, 3, 256, 256], J = ∂f/∂x [K, N], A = J Jᵀ [K, K].
  VJS(x) = Σ_i log max(σ_i(J), eps), eps = 1e-6.
방법 (--methods, 쉼표; exact 가 기준이라 먼저 돈다):
  exact      정확 gradient (envelope): G = ∂VJS/∂J = P A⁺ J (P = σ > eps 방향, float64 eigh), ∂VJS/∂x = ∂/∂x Σ_k <∇_x f_k(x), G_k> (G 고정),
             k 를 ref_chunk 개씩 2 차 미분하고 바로 버림. record/ref_grad/<id 해시>.pt 에 둠.
  rsvd_k<k>  jepa_reward.jepa_grad.rsvd_topk_grad: rSVD top-k 부분합 S_k = Σ_{i≤k} log σ_i 의 gradient (p·q·eps_fd·seed 인자; aprx_vjs_loss 의 근사).
             목적이 full VJS 의 앞 k 항이라 꼬리 (1024−k) 를 버림. 기존 code 그대로 잰다: power iteration 의 Jv 는 고정 eps_fd 의 float32 차분이라
             정규화 안 된 Jᵀy 방향에서 섭동이 반올림으로 사라질 수 있음 (Codex r2 지적; 이 벤치의 cos 가 그 영향까지 포함).
  fwd_n<n>   forward gradient (Baydin et al. 2022): ĝ = (1/n) Σ_j (∇VJS·v_j) v_j, v_j ~ N(0, I). 방향 미분 ∇VJS·v_j 는 정확 gradient 로 계산한
             "oracle" 값 (실제 JVP 1 번과 같은 기댓값·분산) → VRAM·시간은 재지 않음 (표에 비움), cos 만 의미 있음.
  mfree      정확 gradient, J 를 GPU 에 두지 않음 (방법 1): J 를 CPU 에 쌓아 A 만 GPU 로 (열 묶음 누적) → A = U Λ Uᵀ →
             ∂VJS/∂x = ½ Σ_{σ_i > eps} (1/λ_i) ∂/∂x ‖Jᵀ(x) u_i‖² 를 ref_chunk 개씩 2 차 미분. exact 와 같은 값 (cos 1) 이어야 함, GPU 에 [K, N] 없음.
  eig_n<n>   위 합에서 항 n 개를 고르게 무작위로 (seed) 골라 K'/n 배 (비편향 표본; 방법 2). 시간 ∝ n.
  hcg_m<m>   Hutchinson + CG (Rectangular Flows 식): ½ logdet(A + λI) 의 gradient = E_u ∂/∂x ½ <Jᵀ(x) sg(w), Jᵀ(x) u>, w = (A + λI)⁻¹ u (CG, no_grad,
             A v = J (Jᵀ v): VJP 뒤 JVP (2 차 미분으로 정확한 JVP)), u = Rademacher [K], probe m 개. λ = --hcg_damp, CG 반복 --hcg_iters.
             λ 가 eps² 보다 크면 작은 σ 의 log 를 눌러 VJS 와 다른 목적 (편향) — 표에 cg 잔차·λ 를 함께 적음.
표 (방법마다, exact 와 같은 영상만): cos(g, g_exact) 평균·최소, ‖g‖/‖g_exact‖, 시간, peak VRAM (torch.cuda.max_memory_allocated, 방법 시작 때 reset)
  과 같은 영상의 exact 대비 VRAM·시간 비율 평균.
이어 하기: rows.jsonl 의 (id, method) 중 ok 인 것은 건너뜀. 설정·영상 내용·가중치 지문 (record/condition.json) 이 다르면 멈춤 (exit 2).
  끊긴 마지막 줄은 다음 실행 시작 때 잘라냄. batch = 영상 하나씩 (정확 gradient 가 영상마다 J [K, N] 를 들고 있음; T 8 에서 6 GiB).
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

TQ = dict(mininterval=float(os.environ.get("TQDM_MININTERVAL", "30")), disable=os.environ.get("TQDM_DISABLE", "0") == "1",
          file=sys.stderr, dynamic_ncols=True)   # 로그 (nohup) 에서도 보이게 disable=False 기본, 30 초마다 (사용자 규칙 11-27: tqdm 모니터링)

EPS = 1e-6


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def file_sha(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def id_key(name):
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:20]


def read_rows(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # 끊긴 줄 (repair_tail 가 다음 실행에서 잘라냄)
                continue
    return out


def repair_tail(path):
    """끊긴 마지막 줄 (개행 없음) 을 잘라냄: 그 뒤에 append 한 줄이 붙어 망가지지 않게 (Codex r1)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    with open(path, "rb") as f:
        data = f.read()
    if data.endswith(b"\n"):
        return 0
    cut = data.rfind(b"\n") + 1
    with open(path, "r+b") as f:
        f.truncate(cut)
    return len(data) - cut


def all_rows(rows_path):
    """rows.jsonl + 지금 있는 모든 N 의 shard 조각 (다른 --num_gpus 로 이어 할 때도 끝난 것을 셈)."""
    from utils_local.common import shard as SH
    out = read_rows(rows_path)
    for q in SH.part_paths(rows_path):
        out += read_rows(q)
    return out


def merge_parts(rows_path):
    """shard 조각을 rows.jsonl 에 붙이고 지움 (끊긴 마지막 줄은 잘라냄). 살아 있는 worker 가 없을 때만 (부모·N=1 이 .lock 을 잡은 뒤) 부름."""
    from utils_local.common import shard as SH
    n = 0
    parts = SH.part_paths(rows_path)
    for q in parts + [rows_path]:                                             # 자르기·붙이기 전에 symlink 거부 (Codex 11-27 r4)
        if os.path.islink(q):
            raise SystemExit(f"[grad_bench] {q} 가 symlink → 합치지 않고 멈춤")
    for q in parts:
        repair_tail(q)
        data = open(q, "rb").read()
        if data:
            repair_tail(rows_path)
            with open(rows_path, "ab") as f:
                f.write(data); f.flush(); os.fsync(f.fileno())
        os.remove(q); n += 1
    return n


def check_shard_paths(rows_path, log_dir, tag):
    """shard 조각·worker log 가 symlink 이거나 workdir 밖이면 멈춤 (Codex 11-27 r3)."""
    from utils_local.common import shard as SH
    import glob
    for q in SH.part_paths(rows_path) + [log_dir] + glob.glob(os.path.join(log_dir, "shard_*.log")):
        if os.path.islink(q):
            raise SystemExit(f"[{tag}] {q} 가 symlink → 멈춤")
    check_inside_workdir(log_dir)


def gpu_locks(lock_dir, devs, tag):
    """쓸 GPU 마다 공용 lock 을 번호 순으로 잡음 (기다림). 이름 = <lock_dir>/a6000_gpu<번호>.lock = shell GPU_LOCK 과 같은 이름이라
    다른 실험의 stage flock 과 서로 막음 (Codex 11-27 r3: GPU=2 와 GPU=2,3 이 같은 GPU 에서 겹치지 않게). lock_dir 가 비면 잡지 않음."""
    import fcntl
    if not lock_dir:
        return []
    check_inside_workdir(lock_dir)
    os.makedirs(lock_dir, exist_ok=True)
    held = []
    for d in sorted(devs, key=lambda v: int(v) if v.isdigit() else v):
        path = os.path.join(lock_dir, f"a6000_gpu{d}.lock")
        if os.path.islink(path):
            raise SystemExit(f"[{tag}] {path} 가 symlink → 멈춤")
        f = open(path, "a")
        print(f"[{tag}] GPU {d} lock 기다림 ({path})", flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
        held.append(f)
    return held


def take_lock(record_dir, shard_id, num_shards, tag):
    """N=1·부모 = .lock, worker = .lock.s<i>of<n> (부모가 .lock 을 쥐고 있으므로 N=1 실행과 섞이지 않음)."""
    import fcntl
    name = ".lock" if num_shards == 1 else f".lock.s{shard_id}of{num_shards}"
    path = os.path.join(record_dir, name)
    if os.path.islink(path):
        raise SystemExit(f"[{tag}] {name} 가 symlink → 멈춤")
    f = open(path, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"[{tag}] {record_dir} 를 다른 실행이 쓰는 중 ({name}) → 멈춤", file=sys.stderr)
        return None
    return f


def parse_methods(s):
    ms = [m.strip() for m in s.split(",") if m.strip()]
    pref = {"rsvd_k": "rsvd_k", "fwd_n": "fwd_n", "hcg_m": "hcg_m", "eig_n": "eig_n"}
    for m in ms:
        if m in ("exact", "mfree"):
            continue
        p = next((p for p in pref if m.startswith(p)), None)
        if p is None or not m[len(p):].isdigit() or int(m[len(p):]) <= 0:
            raise SystemExit(f"[grad_bench] 모르는 방법 {m!r} (exact, mfree, rsvd_k<k>, fwd_n<n>, hcg_m<m>, eig_n<n>)")
    if len(set(ms)) != len(ms):
        raise SystemExit("[grad_bench] 같은 방법이 두 번")
    return ms


def null_vec(model):
    """V-JEPA 2 의 마지막 LayerNorm (γ) 때문에 token 출력은 Σ_i (y_i − β_i)/γ_i = 0 → 평균 f 도 같은 식을 늘 만족 → J 의 왼쪽 영벡터 n ∝ 1/γ
    (σ 하나가 수학적으로 0; float32 오차로 1e-5 쯤이 나와 eps 를 넘으면 1/σ² 가중으로 gradient 를 덮음 — Codex r4 CRITICAL). → n [K] float64 (단위)."""
    g = model.encoder.layernorm.weight.detach().double()
    if not bool((g.abs() > 0).all()):
        raise SystemExit("[grad_bench] LayerNorm γ 에 0 이 있음 (영벡터 식이 다름)")
    n = 1.0 / g
    return n / n.norm()


def eig_without_null(A, n):
    """A 의 고유분해를 n 의 직교 여공간에서만 (영방향을 명시적으로 뺌; Codex r5 CRITICAL: P A P 의 영 고유값도 반올림으로 eps 를 넘을 수 있음).
    → (λ [K−1] 오름차순, U [K, K−1]) — n 이 None 이면 eigh(A) 그대로 (K 개)."""
    if n is None:
        return torch.linalg.eigh(A)
    K = A.shape[0]
    n = n.to(A)
    M = torch.cat([n[:, None], torch.eye(K, dtype=A.dtype, device=A.device)], dim=1)
    Q = torch.linalg.qr(M, mode="reduced")[0]                                   # 첫 열 = ±n
    Q = Q[:, 1:K]                                                                # n⊥ 의 정규직교 기저 [K, K−1]
    lam, Ub = torch.linalg.eigh(Q.T @ A @ Q)
    return lam, Q @ Ub


def project_A(A, n):
    """P A P, P = I − n nᵀ: 영방향의 수치 잡음을 지움 (그 고유값은 0 → eps 아래라 빠짐)."""
    if n is None:
        return A
    P = torch.eye(A.shape[0], dtype=A.dtype, device=A.device) - torch.outer(n, n).to(A)
    return P @ A @ P


def exact_grad_from_J(model, embed, x, J, ref_chunk=1, eps=EPS, n=None, info=None):
    """J [K, N] (x 하나) → (VJS, ∂VJS/∂x [x 와 같은 꼴], σ [K] 내림차순). n = 지울 영방향 (null_vec; None 이면 그대로).
    info: 지우기 전 가장 작은 σ (raw_sig_min) 와 그 방향·n 의 정렬 |u_min·n| (null_align) 을 받음."""
    Jd = J.double()
    A = Jd @ Jd.T
    if info is not None:
        l0, U0 = torch.linalg.eigh(A)
        info["raw_sig_min"] = float(l0[0].clamp_min(0).sqrt())
        info["null_align"] = float((U0[:, 0] @ n.to(U0)).abs()) if n is not None else None
        del l0, U0
    lam, U = eig_without_null(A, n)                                           # ascending (n 이 있으면 K−1 개)
    lam = lam.clamp_min(0.0)
    sig = lam.sqrt()
    keep = sig > eps
    score = float(torch.log(sig.clamp(min=eps)).sum()) + (float(np.log(eps)) if n is not None else 0.0)   # 영방향 = log eps (clamp 와 같음)
    inv = torch.where(keep, 1.0 / lam.clamp_min(1e-300), torch.zeros_like(lam))
    G = ((U * inv) @ U.T @ Jd).to(x.dtype)                                    # [K, N] = P A⁺ J
    del Jd, U
    K = G.shape[0]
    grad = torch.zeros_like(x)
    eye = torch.eye(K, device=x.device, dtype=x.dtype)
    for s in tqdm(range(0, K, ref_chunk), desc="exact 2차미분", unit="chunk", leave=False, **TQ):
        e = min(s + ref_chunk, K)
        xx = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            y = embed(model, xx).sum(0)                                          # [K]
            if e - s == 1:
                g = torch.autograd.grad(y, xx, grad_outputs=eye[s], create_graph=True)[0].reshape(1, -1)
            else:
                g = torch.autograd.grad(y, xx, grad_outputs=eye[s:e], create_graph=True,
                                        is_grads_batched=True)[0].reshape(e - s, -1)
            h = (g * G[s:e]).sum()
            grad += torch.autograd.grad(h, xx)[0]
        del xx, y, g, h
    return score, grad, sig.float().flip(0)


def gram_cpu_J(model, x, jac_chunk, dev, block_cols=1 << 18):
    """J 를 CPU 에 두고 (GPU 에는 chunk 의 backward graph 만) A = J Jᵀ [K, K] float64 를 GPU 에서 열 묶음으로 누적. → (A, None)."""
    from utils_local.jepa_score import vjepa2_score as V
    J = V.batched_jacobian(model, x, chunk=jac_chunk, store="cpu")[0]           # [K, N] on CPU
    K, N = J.shape
    A = torch.zeros(K, K, dtype=torch.float64, device=dev)
    for s in range(0, N, block_cols):
        blk = J[:, s:s + block_cols].to(dev).double()
        A += blk @ blk.T
        del blk
    del J
    return A


def eig_terms_grad(model, embed, x, A, idx, scale, ref_chunk=1, eps=EPS, n=None):
    """VJS = ½ logdet A (σ > eps 방향) 의 gradient = ½ Σ_i (1/λ_i) ∂/∂x ‖Jᵀ(x) u_i‖² (u_i·λ_i = A 의 고유쌍, sg).
    idx = 쓸 항 (고유값 오름차순 번호), scale = 그 항들에 곱할 값 (전부면 1, 무작위 n 개면 K'/n: 비편향). → (VJS, grad, 쓴 항 수)."""
    lam, U = eig_without_null(A, n)
    lam = lam.clamp_min(0.0)
    sig = lam.sqrt()
    keep = (sig > eps).nonzero().flatten()
    score = float(torch.log(sig.clamp(min=eps)).sum()) + (float(np.log(eps)) if n is not None else 0.0)
    idx = keep if idx is None else keep[idx]
    w = (scale / lam[idx]).to(x.dtype)                                        # [m]
    Us = U[:, idx].T.contiguous().to(x.dtype)                                 # [m, K]
    grad = torch.zeros_like(x)
    for s in tqdm(range(0, len(idx), ref_chunk), desc="고유항 2차미분", unit="chunk", leave=False, **TQ):
        e = min(s + ref_chunk, len(idx))
        xx = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            f = embed(model, xx)[0]                                               # [K]
            if e - s == 1:
                v = torch.autograd.grad(f, xx, grad_outputs=Us[s], create_graph=True)[0].reshape(1, -1)
            else:
                v = torch.autograd.grad(f, xx, grad_outputs=Us[s:e], create_graph=True, is_grads_batched=True)[0].reshape(e - s, -1)
            h = 0.5 * (w[s:e] * (v * v).sum(1)).sum()
            grad += torch.autograd.grad(h, xx)[0]
        del xx, f, v, h
    return score, grad, int(len(idx))


def fwd_grad_oracle(g_ref, n, gen):
    """forward gradient (1/n) Σ (g·v) v, v ~ N(0, I); g·v 는 정확 gradient 로 (oracle)."""
    g = g_ref.flatten().double()
    out = torch.zeros_like(g)
    for _ in range(n):
        v = torch.randn(g.shape, generator=gen, device=g.device, dtype=g.dtype)
        out += (g @ v) * v
    return (out / n).reshape(g_ref.shape)


def hutch_cg_grad(model, embed, x, m, iters, damp, gen, tol=1e-6):
    """Hutchinson + CG 의 ½ logdet(J Jᵀ + λI) gradient. → (grad, info {cg_rel_res_max, logdet 추정 없음})."""
    def Av(v):                                                                  # J Jᵀ v: VJP 뒤 JVP (double-backward 꼴의 정확한 JVP)
        with torch.enable_grad():
            xx = x.detach().clone().requires_grad_(True)
            f = embed(model, xx)[0]
            jtv = torch.autograd.grad(f, xx, grad_outputs=v, retain_graph=True)[0].detach()   # Jᵀ v
            u = torch.zeros_like(f, requires_grad=True)
            jtu = torch.autograd.grad(f, xx, grad_outputs=u, create_graph=True)[0]           # Jᵀ u (u 에 선형)
            out = torch.autograd.grad(jtu, u, grad_outputs=jtv)[0]                           # J (Jᵀ v)
        return out.detach() + damp * v

    K = embed(model, x.detach()).shape[1]
    grad = torch.zeros_like(x)
    res_max = 0.0
    for _ in range(m):
        u = (torch.randint(0, 2, (K,), generator=gen, device=x.device) * 2 - 1).to(x.dtype)
        with torch.no_grad():                                                   # CG: (A + λI) w = u
            w = torch.zeros_like(u); r = u.clone(); p = r.clone(); rr = r @ r
            for _ in range(iters):
                Ap = Av(p)
                a = rr / (p @ Ap)
                w = w + a * p; r = r - a * Ap
                rr_new = r @ r
                if rr_new.sqrt() <= tol * u.norm():
                    break
                p = r + (rr_new / rr) * p; rr = rr_new
            res = float((u - Av(w)).norm() / u.norm())
            res_max = max(res_max, res)
        xx = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            f = embed(model, xx)[0]
            a1 = torch.autograd.grad(f, xx, grad_outputs=u, create_graph=True)[0]
            a2 = torch.autograd.grad(f, xx, grad_outputs=w.detach(), create_graph=True)[0]
            s = 0.5 * (a1 * a2).sum()
            grad += torch.autograd.grad(s, xx)[0]
        del xx, f, a1, a2, s
    return grad / m, {"cg_rel_res_max": res_max}


def run_method(m, a, model, embed, x, ref, gen, dev, nv, JG):
    """근사 방법 하나 → (gradient, 행 정보)."""
    if m.startswith("rsvd_k"):
        S, g, _ = JG.rsvd_topk_grad(model, x, k=int(m[6:]), p=a.p, q=a.q, gen=gen, eps_fd=a.eps_fd)
        row = {"score": float(S[0])}
    elif m == "mfree" or m.startswith("eig_n"):                       # J 를 GPU 에 두지 않는 정확·표본 판 (2026-11-24 방법 1·2)
        with JG.math_sdpa():
            A = gram_cpu_J(model, x, a.jac_chunk, dev)
            if m == "mfree":
                S, g, used = eig_terms_grad(model, embed, x, A, None, 1.0, ref_chunk=a.ref_chunk, n=nv)
            else:
                lam = eig_without_null(A, nv)[0].clamp_min(0.0)
                kk = int((lam.sqrt() > EPS).sum()); n = min(int(m[5:]), kk)
                pick = torch.randperm(kk, generator=torch.Generator().manual_seed(a.seed))[:n].to(dev)
                S, g, used = eig_terms_grad(model, embed, x, A, pick, kk / n, ref_chunk=a.ref_chunk, n=nv)
            del A
        row = {"score": S, "terms": used, "score_diff_vs_exact": abs(S - ref["score"])}
    elif m.startswith("fwd_n"):
        g = fwd_grad_oracle(ref["grad"], int(m[5:]), gen)
        row = {"oracle": True}
    else:
        with JG.math_sdpa():
            g, info = hutch_cg_grad(model, embed, x, int(m[5:]), a.hcg_iters, a.hcg_damp, gen, tol=a.hcg_tol)
        row = dict(info)
    return g, row


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_inside_workdir(path):
    """결과는 ROOT/workdir 안에만 (Codex 11-27 r1)."""
    wd = os.path.realpath(os.path.join(ROOT, "workdir"))
    rp = os.path.realpath(path)
    if not (rp == wd or rp.startswith(wd + os.sep)):
        raise SystemExit(f"[grad_bench] {path} 가 workdir 밖 ({rp})")


def check_args(a):
    if a.ref_chunk < 1 or a.jac_chunk < 1:
        raise SystemExit("[grad_bench] chunk ≥ 1")
    if a.p < 0 or a.q < 0 or not a.eps_fd > 0:
        raise SystemExit("[grad_bench] p ≥ 0, q ≥ 0, eps_fd > 0 (Codex r1)")
    if a.hcg_iters < 1 or not a.hcg_damp >= 0:
        raise SystemExit("[grad_bench] hcg_iters ≥ 1, hcg_damp ≥ 0")
    for m in parse_methods(a.methods):
        if m.startswith("rsvd_k") and int(m[6:]) + a.p > 1024:
            raise SystemExit(f"[grad_bench] {m}: k + p > K (1024)")


def cmd_run(a):
    from utils_local.jepa_score import videos, vjepa2_score as V
    from utils_local.jepa_score.measure import model_fingerprint
    from utils_local.jepa_reward import jepa_grad as JG

    check_args(a)
    check_inside_workdir(a.record_dir)
    methods = parse_methods(a.methods)
    if not torch.cuda.is_available():
        raise SystemExit("[grad_bench] GPU 가 없음 (VRAM 비교가 목적)")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False   # 점수 계산과 같은 정밀도 (Codex r3)
    os.makedirs(a.record_dir, exist_ok=True)
    from utils_local.common import multi_gpu as MG, shard as SH
    for q in ("rows.jsonl", "condition.json", "ref_grad"):                      # symlink 로 workdir 밖에 쓰지 않게 (Codex 11-27 r2)
        if os.path.islink(os.path.join(a.record_dir, q)):
            raise SystemExit(f"[grad_bench] {q} 가 symlink → 멈춤")
    parent = a.num_gpus > 1
    if parent:
        MG.check_num_gpus(a.num_gpus)
        sid, ns = 0, 1
    else:
        sid, ns = a.shard_id, a.num_shards
        SH.check_shard(sid, ns)
    lockf = take_lock(a.record_dir, sid, ns, "grad_bench")                   # record 하나에 실행 하나 (Codex r4; worker 는 shard lock)
    if lockf is None:
        return 2
    held = gpu_locks(a.gpu_lock_dir, MG.check_num_gpus(a.num_gpus), "grad_bench") if ns == 1 else []   # worker 는 부모가 잡음
    ref_dir = os.path.join(a.record_dir, "ref_grad")
    os.makedirs(ref_dir, exist_ok=True)
    with open(a.list, newline="", encoding="utf-8") as f:
        names = [r["video"] for r in csv.DictReader(f)]
    names = names[: a.n] if a.n > 0 else names
    if len(set(names)) != len(names):
        raise SystemExit("[grad_bench] 목록에 같은 영상이 두 번")
    cond = {"model_key": os.path.basename(os.path.normpath(a.model_key)), "model_fingerprint": model_fingerprint(a.model_key),
            "T": a.T, "fps": a.fps, "stride": a.stride, "window": "center", "eps": EPS,
            "rsvd": {"p": a.p, "q": a.q, "seed": a.seed, "eps_fd": a.eps_fd}, "hcg": {"iters": a.hcg_iters, "damp": a.hcg_damp},
            "jac_chunk": a.jac_chunk, "ref_chunk": a.ref_chunk, "gpu": torch.cuda.get_device_name(dev),
            "torch": torch.__version__, "dtype": "float32", "sdpa": "math",
            "preprocess": f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}",
            "videos": {n: file_sha(os.path.join(a.data_root, n)) for n in names},
            "code": {os.path.basename(m.__file__): file_sha(m.__file__)[:16]                    # 구현이 바뀌면 섞지 않음 (Codex r2)
                     for m in (sys.modules[__name__], JG, V, V.vjepa2_torch, videos)},       # + encoder·전처리 (Codex r3)
            "tf32": False, "null_proj": bool(a.null_proj), "hcg_tol": a.hcg_tol}
    cpath = os.path.join(a.record_dir, "condition.json")
    if os.path.exists(cpath):
        old = json.load(open(cpath))
        if old != cond:
            diff = sorted(k for k in set(old) | set(cond) if old.get(k) != cond.get(k))
            print(f"[grad_bench] {cpath} 의 설정이 지금과 다름 ({diff}) → 섞지 않고 멈춤 (다른 이름으로 옮기고 같은 명령)", file=sys.stderr)
            return 2
    elif ns > 1:
        print(f"[grad_bench] worker 인데 {cpath} 가 없음 (부모가 먼저 씀) → 멈춤", file=sys.stderr); return 2
    else:
        write_json(cpath, cond)
    rows_path = os.path.join(a.record_dir, "rows.jsonl")
    if ns == 1:                                                                # N=1·부모: 남은 shard 조각을 먼저 합침 (다른 N 으로 이어 하기)
        k = merge_parts(rows_path)
        if k:
            print(f"[grad_bench] 남은 shard 조각 {k} 개를 rows.jsonl 에 합침", flush=True)
    out_rows = SH.part_path(rows_path, sid, ns)                               # worker = 자기 조각, N=1 = rows.jsonl
    if os.path.islink(out_rows):
        raise SystemExit(f"[grad_bench] {out_rows} 가 symlink → 멈춤")
    cut = repair_tail(out_rows)
    if cut:
        print(f"[grad_bench] {out_rows}: 끊긴 마지막 줄 {cut} byte 를 잘라냄", flush=True)

    def done_set():
        d = {(r["id"], r["method"]) for r in all_rows(rows_path) if r.get("ok")}
        return {(i, m) for i, m in d if m != "exact" or os.path.exists(os.path.join(ref_dir, f"{id_key(i)}.pt"))}   # 기준 파일이 없으면 exact 다시 (Codex r4)
    done = done_set()
    all_names = names
    names = SH.shard_items(names, sid, ns)                                    # 영상 k → GPU k % N (seed 는 영상·방법에만 달림)
    todo = [(n, m) for n in names for m in methods if (n, m) not in done]
    print(f"[grad_bench] 영상 {len(names)}{f' (shard {sid}/{ns})' if ns > 1 else ''} × 방법 {len(methods)} → {len(todo)} 남음", flush=True)
    if not todo:
        return 0
    if parent:                                                                # GPU N 장: worker 를 띄우고 끝나면 조각을 합침
        check_shard_paths(rows_path, os.path.join(a.record_dir, "log"), "grad_bench")
        tot = len(all_names) * len(methods)
        rc = MG.run_on_gpus("utils_local.physical_aware.vjs_grad_bench", a.argv, a.num_gpus, os.path.join(a.record_dir, "log"),
                            done_fn=lambda: len({x for x in done_set() if x[0] in set(all_names) and x[1] in set(methods)}), total=tot,
                            desc=f"grad_bench ×{a.num_gpus}gpu")
        k = merge_parts(rows_path)
        print(f"[grad_bench] worker rc {rc}, 조각 {k} 개 합침", flush=True)
        return rc
    model = JG.load_vjepa2(a.model_key, dev)
    nv = null_vec(model).to(dev) if a.null_proj else None
    processor = V.load_processor(a.model_key)
    embed = JG.embed
    n_fail = 0
    pbar = tqdm(total=len(todo), desc="grad_bench (영상, 방법)", unit="item", **TQ)
    with open(out_rows, "a") as fr:
        def put(row):
            fr.write(json.dumps(row) + "\n"); fr.flush(); os.fsync(fr.fileno()); pbar.update(1)

        for name in names:
            mine = [m for m in methods if (name, m) not in done]
            if not mine:
                continue
            frames, meta = videos.read_clip(os.path.join(a.data_root, name), a.T, a.fps, a.stride, "center")
            x = V.preprocess(processor, frames)
            x = (x.unsqueeze(0) if x.dim() == 4 else x).to(dev, torch.float32)        # [1, T, 3, H, W] (Codex r1 CRITICAL)
            rpath = os.path.join(ref_dir, f"{id_key(name)}.pt")
            ref = None
            if os.path.exists(rpath):
                ref = torch.load(rpath, map_location="cpu")
                if ref.get("id") != name or ref.get("frames") != meta["frames"] or ref.get("shape") != list(x.shape):
                    print(f"[grad_bench] {rpath} 이 지금 입력과 다름 (id·frame·shape) → 멈춤", file=sys.stderr)
                    return 2
                ref["grad"] = ref["grad"].to(dev)
            order = (["exact"] if "exact" in mine else []) + [m for m in mine if m != "exact"]
            for m in order:
                torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                row, g = {}, None
                if m == "exact":
                    with JG.math_sdpa():
                        J = V.batched_jacobian(model, x, chunk=a.jac_chunk)[0]       # [K, N] on GPU
                        info = {}
                        score, g, sig = exact_grad_from_J(model, embed, x, J, ref_chunk=a.ref_chunk, n=nv, info=info)
                    del J
                    torch.cuda.synchronize()
                    row = {"score": score, "sig_max": float(sig[0]), "sig_min_kept": float(sig[sig > EPS][-1]),
                           **info}
                else:
                    if ref is None:
                        print(f"[grad_bench] {name}: 정확 gradient 가 없음 (--methods 에 exact 를 넣을 것)", file=sys.stderr)
                        return 3
                    gen = torch.Generator(device=dev).manual_seed(a.seed)
                    try:
                        g, row = run_method(m, a, model, embed, x, ref, gen, dev, nv, JG)
                    except torch.cuda.OutOfMemoryError as e:                            # OOM = 실패 행, 다음 방법으로 (Codex r6)
                        peak = torch.cuda.max_memory_allocated() / 2**20
                        torch.cuda.empty_cache()
                        put({"id": name, "method": m, "ok": False, "error": f"OOM: {str(e)[:120]}", "peak_vram_mib": round(peak, 1), "utc": utc()})
                        print(f"[grad_bench] {name} {m}: OOM (peak {peak:.0f} MiB) → 실패 행", flush=True); n_fail += 1
                        continue
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                peak = torch.cuda.max_memory_allocated() / 2**20
                if m == "exact" and torch.isfinite(g).all() and np.isfinite(row["score"]):   # 저장은 측정 구간 밖 (Codex r3)
                    ref = {"id": name, "grad": g.detach(), "score": row["score"], "frames": meta["frames"], "shape": list(x.shape)}
                    tmp = f"{rpath}.tmp.{os.getpid()}"
                    torch.save({**ref, "grad": g.detach().cpu()}, tmp); os.replace(tmp, rpath)
                gg = g.flatten().double()
                gr = (g if m == "exact" else ref["grad"]).flatten().double()
                gg_n, gr_n = float(gg.norm()), float(gr.norm())
                cos = float((gg @ gr) / (gg_n * gr_n + 1e-300))
                ratio = float(gg_n / (gr_n + 1e-300))
                del gg, gr                                                              # 다음 방법의 peak 에 남지 않게 (Codex r6)
                ok = bool(torch.isfinite(g).all()) and np.isfinite(cos) and np.isfinite(ratio) \
                    and all(np.isfinite(v) for v in row.values() if isinstance(v, float)) \
                    and gr_n > 1e-30 and gg_n > 1e-30                                           # norm 0 이면 cos 정의 안 됨 (Codex r2)
                if ok and row.get("cg_rel_res_max", 0.0) > a.hcg_tol:                       # CG 가 수렴하지 않은 결과는 실패 (Codex r6)
                    ok = False
                row.update({"id": name, "method": m, "ok": ok, "cos": cos, "norm_ratio": ratio, "time_s": round(dt, 3),
                            "peak_vram_mib": round(peak, 1), "T": a.T, "utc": utc()})
                if m.startswith("fwd_n"):
                    row.update({"time_s": None, "peak_vram_mib": None})          # oracle: 비용은 재지 않음
                if not ok:
                    row["error"] = "CG 미수렴" if row.get("cg_rel_res_max", 0.0) > a.hcg_tol else "non-finite or zero-norm"; n_fail += 1
                    if m == "exact":
                        ref = None
                put(row)
                print(f"[grad_bench] {name} {m}: ok {ok} cos {cos:.4f} ‖g‖/‖g*‖ {ratio:.3g} {dt:.1f} s peak {peak:.0f} MiB", flush=True)
                del g
                if m == "exact" and ref is None:
                    break                                                         # 기준이 없으면 이 영상의 나머지 방법은 다음 실행에
            del x
    pbar.close()
    return 3 if n_fail else 0


def cmd_table(a):
    check_inside_workdir(a.out_dir)
    rows = [r for r in read_rows(a.rows) if r.get("ok")]
    with open(a.list, newline="", encoding="utf-8") as f:
        want_ids = [r["video"] for r in csv.DictReader(f)]
    want_ids = want_ids[: a.n] if a.n > 0 else want_ids
    want_m = parse_methods(a.methods)
    rows = [r for r in rows if r["id"] in set(want_ids) and r["method"] in set(want_m)]      # 요청한 영상·방법만 (Codex r3)
    have = {(r["id"], r["method"]) for r in rows}
    missing = [f"{i}:{m}" for i in want_ids for m in parse_methods(a.methods) if (i, m) not in have]
    ex = {r["id"]: r for r in rows if r["method"] == "exact"}
    if not ex:
        print("[grad_bench] exact 줄 없음", file=sys.stderr)
        return 3
    by = {}
    for r in rows:
        if r["id"] in ex:
            by.setdefault(r["method"], {})[r["id"]] = r                            # (id, method) 마지막 ok 줄
    out = []
    for m, d in by.items():
        rs = list(d.values()); ids = list(d)
        cost = [r for r in rs if r.get("peak_vram_mib") is not None]
        rec = {"method": m, "n": len(rs), "cos_mean": float(np.mean([r["cos"] for r in rs])), "cos_min": float(min(r["cos"] for r in rs)),
               "norm_ratio_mean": float(np.mean([r["norm_ratio"] for r in rs]))}
        if cost:
            rec.update({"time_s_mean": float(np.mean([r["time_s"] for r in cost])),
                        "peak_vram_mib_max": float(max(r["peak_vram_mib"] for r in cost)),
                        "exact_peak_vram_mib_max_same_ids": float(max(ex[r["id"]]["peak_vram_mib"] for r in cost)),
                        "vram_ratio_mean": float(np.mean([r["peak_vram_mib"] / ex[r["id"]]["peak_vram_mib"] for r in cost])),
                        "vram_ratio_max": float(max(r["peak_vram_mib"] / ex[r["id"]]["peak_vram_mib"] for r in cost)),
                        "time_ratio_mean": float(np.mean([r["time_s"] / ex[r["id"]]["time_s"] for r in cost]))})
        if any("cg_rel_res_max" in r for r in rs):
            rec["cg_rel_res_max"] = float(max(r.get("cg_rel_res_max", 0.0) for r in rs))
        rec["ids"] = " ".join(sorted(ids))
        out.append(rec)
    out.sort(key=lambda r: (r["method"] != "exact", r["method"]))
    cols = ["method", "n", "cos_mean", "cos_min", "norm_ratio_mean", "time_s_mean", "peak_vram_mib_max",
            "exact_peak_vram_mib_max_same_ids", "vram_ratio_max", "vram_ratio_mean", "time_ratio_mean", "cg_rel_res_max", "ids"]
    os.makedirs(a.out_dir, exist_ok=True)
    tmp = os.path.join(a.out_dir, f"grad_bench.csv.tmp.{os.getpid()}")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
    os.replace(tmp, os.path.join(a.out_dir, "grad_bench.csv"))
    write_json(os.path.join(a.out_dir, "grad_bench.json"),
               {"rows": out, "complete": not missing, "missing": missing,
                "note": "cos·norm·비율 = 같은 영상의 exact 대비. vram_ratio_max = 영상별 peak 비율의 최댓값 (판정용), _mean = 평균. fwd_n* 는 oracle (비용 없음)."})
    if missing:
        print(f"[grad_bench] 빠진 (영상, 방법) {len(missing)} 개: {missing[:5]} … → 미완료 (같은 명령으로 이어서)", file=sys.stderr)
    for r in out:
        print(f"[grad_bench] {r['method']}: n {r['n']} cos {r['cos_mean']:.4f} (min {r['cos_min']:.4f}) norm {r['norm_ratio_mean']:.3g}"
              + (f" peak VRAM ×{r['vram_ratio_max']:.2f} (max) time ×{r['time_ratio_mean']:.2f}" if "vram_ratio_max" in r else ""))
    return 4 if missing else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    from utils_local.common import multi_gpu as MG, shard as SH
    MG.add_args(s); SH.add_shard_args(s)                                      # --num_gpus N (사용자 규칙 11-27), worker 용 --shard_id·--num_shards
    s.add_argument("--gpu_lock_dir", default="", help="GPU 마다 공용 lock 을 둘 폴더 (workdir 안; 비면 lock 없음)")
    s.add_argument("--data_root", required=True); s.add_argument("--list", required=True); s.add_argument("--n", type=int, default=0)
    s.add_argument("--model_key", required=True); s.add_argument("--T", type=int, default=8); s.add_argument("--fps", type=float, default=4.0)
    s.add_argument("--stride", type=int, default=0); s.add_argument("--methods", required=True)
    s.add_argument("--record_dir", required=True); s.add_argument("--jac_chunk", type=int, default=8); s.add_argument("--ref_chunk", type=int, default=1)
    s.add_argument("--p", type=int, default=2); s.add_argument("--q", type=int, default=1); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--eps_fd", type=float, default=1e-3)
    s.add_argument("--null_proj", type=int, default=1, choices=[0, 1], help="1 = LayerNorm 영방향을 지운 VJS (기준)")
    s.add_argument("--hcg_tol", type=float, default=1e-3, help="CG 상대 잔차가 이보다 크면 그 행은 실패")
    s.add_argument("--hcg_iters", type=int, default=50); s.add_argument("--hcg_damp", type=float, default=EPS ** 2)
    s = sub.add_parser("table"); s.add_argument("--rows", required=True); s.add_argument("--out_dir", required=True)
    s.add_argument("--list", required=True); s.add_argument("--n", type=int, default=0); s.add_argument("--methods", required=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    a.argv = argv
    return cmd_run(a) if a.cmd == "run" else cmd_table(a)


if __name__ == "__main__":
    sys.exit(main())
