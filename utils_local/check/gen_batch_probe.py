"""gen (Wan2.2 WanPipeline) 의 batch 1 대 batch 2 차이가 어디서 나는지 (점검 전용, 2026-11-27; GPU 하나).

  python -m utils_local.check.gen_batch_probe --ckpt <Wan2.2-TI2V-5B-Diffusers> --prompts <txt> --out <ROOT/workdir/... 폴더> [--sdpa auto|math]

  R. 대조군: batch 1 [P0 s0] 을 두 번 → 같은 batch 모양의 run 끼리 차이 (0 이어야 결정적; 아니면 아래 차이도 run 잡음)
  A. 같은 prompt·seed 를 batch 2 의 두 칸에: 두 칸끼리 (다르면 batch 경로 안의 버그: noise·generator·scheduler), 첫 칸 대 batch 1
  B. 한 step, 같은 입력 (같은 noise latent·같은 cond/uncond embedding 을 복제): transformer cond·uncond 출력과 CFG 결합을 batch 1 대 batch 2 첫 칸
     → 이것이 0 이 아니면 batch 모양에 따른 kernel 수치 차이 (같은 입력에서; transformer 출력 기준이라 C 의 latent 기준 값과 척도가 다름)
  E. text encoder: batch [P0, P1] 의 P0 embedding 대 batch [P0] (cond·uncond)
  C. batch 1 [P0 s0] 대 batch 2 [P0 s0, P1 s1]: step 마다 P0 latent 의 rel L2 (분모 = batch 1 쪽). 첫 step 이 B 수준으로 작고 점점 커지면 수치 차이의 증폭,
     첫 step 부터 크면 batch 경로 버그.
  판정 (기록만, 사람이 확인): R=0, A 두 칸 같음, B cond·uncond·CFG 각각 ≤ 1e-2, C 첫 step ≤ 1e-2 이고 뒤로 커짐 → "수치 차이의 증폭 쪽"
출력: <out>/probe_<sdpa>.json (유한한 값만, tmp → rename). 영상·latent 파일은 쓰지 않음.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rel(ref, x):
    """(rel L2 = |x - ref| / |ref|, cosine). 분모는 언제나 ref (batch 1 쪽)."""
    ref, x = ref.float(), x.float()
    if not (torch.isfinite(ref).all() and torch.isfinite(x).all()):
        raise SystemExit("[gen_batch_probe] 유한하지 않은 tensor")
    return [float((x - ref).norm() / ref.norm().clamp_min(1e-12)), float(torch.nn.functional.cosine_similarity(ref.flatten(), x.flatten(), dim=0))]


def run(pipe, prompts, seeds, a, record=False):
    from utils_local.jepa_reward import wan
    traj = []

    def keep(p, i, t, kw):
        if record:
            traj.append(kw["latents"].detach().float().cpu().clone())
        return kw
    out = pipe(prompt=prompts, negative_prompt=[wan.NEG] * len(prompts), height=a.H, width=a.W, num_frames=a.T, num_inference_steps=a.nfe,
               guidance_scale=a.guidance, max_sequence_length=512, output_type="latent",
               generator=[torch.Generator("cpu").manual_seed(s) for s in seeds], callback_on_step_end=keep, callback_on_step_end_tensor_inputs=["latents"])
    return out.frames.float().cpu(), traj


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--H", type=int, default=256); ap.add_argument("--W", type=int, default=448); ap.add_argument("--T", type=int, default=17)
    ap.add_argument("--nfe", type=int, default=20); ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--sdpa", default="auto", choices=["auto", "math"], help="math = SDPA 를 math backend 로만 (torch.nn.attention.sdpa_kernel)")
    a = ap.parse_args(argv)
    if a.guidance <= 1:
        raise SystemExit("[gen_batch_probe] --guidance > 1 (WanPipeline 은 1 이하에서 CFG 를 끔 → B 와 계산이 달라짐)")
    out_dir = os.path.realpath(a.out)
    if not out_dir.startswith(os.path.join(os.path.realpath(ROOT), "workdir") + os.sep):
        raise SystemExit(f"[gen_batch_probe] --out 은 ROOT/workdir 아래: {out_dir}")
    import diffusers
    from utils_local.jepa_reward import gen as G, wan
    ps = [p for _, p in G.read_prompts(a.prompts)][:2]
    if len(ps) < 2:
        raise SystemExit("[gen_batch_probe] prompt 가 2 개 이상 필요")
    if a.sdpa == "math":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        ctx = sdpa_kernel([SDPBackend.MATH])
    else:
        ctx = contextlib.nullcontext()
    pipe = wan.load_pipeline(a.ckpt, None, 16, cpu_offload=False)
    res = {"sdpa": a.sdpa, "H": a.H, "W": a.W, "T": a.T, "nfe": a.nfe, "guidance": a.guidance, "torch": torch.__version__, "diffusers": diffusers.__version__,
           "ckpt": os.path.realpath(a.ckpt), "ckpt_fp": wan.ckpt_fp(a.ckpt, ["transformer", "vae", "text_encoder", "tokenizer", "scheduler"]),
           "prompts_sha": [hashlib.sha256(p.encode()).hexdigest()[:16] for p in ps], "gpu": torch.cuda.get_device_name(0)}
    with torch.no_grad(), ctx:
        z1, tr1 = run(pipe, [ps[0]], [0], a, record=True)
        z1b, _ = run(pipe, [ps[0]], [0], a)
        res["R_batch1_twice"] = rel(z1[0], z1b[0])
        z2, _ = run(pipe, [ps[0], ps[0]], [0, 0], a)
        res["A_slot1_vs_slot0"] = rel(z2[0], z2[1]); res["A_slot0_vs_batch1"] = rel(z1[0], z2[0])
        z3, tr3 = run(pipe, [ps[0], ps[1]], [0, 1], a, record=True)
        res["C_final_P0_vs_batch1"] = rel(z1[0], z3[0])
        res["C_per_step_relL2"] = [rel(x[0], y[0])[0] for x, y in zip(tr1, tr3)]
        dev = pipe._execution_device
        emb, neg = pipe.encode_prompt(ps[0], negative_prompt=wan.NEG, do_classifier_free_guidance=True, max_sequence_length=512, device=dev)
        x = torch.randn((1,) + tuple(z1.shape[1:]), generator=torch.Generator("cpu").manual_seed(0)).to(dev, torch.bfloat16)
        pipe.scheduler.set_timesteps(a.nfe, device=dev); t = pipe.scheduler.timesteps[0]
        seq = x.shape[2] * (x.shape[3] // 2) * (x.shape[4] // 2)
        ts = lambda b: (torch.ones(b, seq, device=dev) * t) if pipe.config.expand_timesteps else t.expand(b)
        f = lambda xx, ee, b: pipe.transformer(hidden_states=xx, timestep=ts(b), encoder_hidden_states=ee, return_dict=False)[0]
        c1, u1 = f(x, emb, 1), f(x, neg, 1)
        c2, u2 = f(x.repeat(2, 1, 1, 1, 1), emb.repeat(2, 1, 1), 2), f(x.repeat(2, 1, 1, 1, 1), neg.repeat(2, 1, 1), 2)
        g1, g2 = u1 + a.guidance * (c1 - u1), u2 + a.guidance * (c2 - u2)
        res["B_cond_b1_vs_b2"] = rel(c1[0], c2[0]); res["B_uncond_b1_vs_b2"] = rel(u1[0], u2[0]); res["B_cfg_b1_vs_b2"] = rel(g1[0], g2[0])
        res["B_b2_slot1_vs_slot0"] = rel(c2[0], c2[1])
        e2, n2 = pipe.encode_prompt([ps[0], ps[1]], negative_prompt=[wan.NEG] * 2, do_classifier_free_guidance=True, max_sequence_length=512, device=dev)
        res["E_text_cond_b1_vs_b2"] = rel(emb[0], e2[0]); res["E_text_uncond_b1_vs_b2"] = rel(neg[0], n2[0])
    c = res["C_per_step_relL2"]
    ok = (res["R_batch1_twice"][0] == 0 and res["A_slot1_vs_slot0"][0] == 0 and all(res[k][0] <= 1e-2 for k in ("B_cond_b1_vs_b2", "B_uncond_b1_vs_b2", "B_cfg_b1_vs_b2"))
          and c and c[0] <= 1e-2 and c[-1] >= c[0])
    res["verdict_hint"] = "수치 차이의 증폭 쪽 (사람이 값 확인)" if ok else "확인 필요 (R·A·B·C·E 값)"
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"probe_{a.sdpa}.json")
    with open(p + ".tmp", "w") as fo:
        json.dump(res, fo, indent=1, allow_nan=False, ensure_ascii=False)
    os.replace(p + ".tmp", p)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
