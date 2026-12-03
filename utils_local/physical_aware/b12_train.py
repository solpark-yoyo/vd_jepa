"""B12 VJS-DPO LoRA 학습기 (Wan2.2-TI2V-5B): b12_pairs cache 의 (winner, loser, prompt_embeds) 짝으로 Flow-DPO (losses/vjs_dpo.py).

  python -m utils_local.physical_aware.b12_train --ckpt <Wan2.2-TI2V-5B-Diffusers> --data record/pairs/cache --out <LoRA 폴더> \
      --steps 40 --batch_size 1 --lr 1e-4 --rank 16 --seed 0 [--dpo_beta 5000] [--stop_after n]
lora_train/train.py 와 같은 틀 (같은 LoRA 주입·초기값 torch.manual_seed(seed)·AdamW wd 0·clip 1.0·timestep 1000σ·flow shift = ckpt scheduler):
  짝 순서 = jepa_reward.train.batch_of_v2(n_pairs, step, bs, seed) (epoch 끝 남는 짝을 버리지 않음; Codex r1), ε·σ = Generator(seed·1000003 + step) 로 randn(winner 꼴) 다음 rand(B)
  → w·l 이 같은 ε·σ. ref = 같은 transformer 에서 LoRA scale 0 (no_grad). L_base 없음 (DPO 항만).
출력 (<out>): train_log.csv (lora_train 과 같은 열; terms "base dpo": base = θ 오차 평균 (w·l; 진단용, 목적함수 아님), aux = total = DPO loss (목적함수 전부),
  lambda 1, gnorm_base 0, gnorm_aux = DPO gradient norm (clip 전; Codex r2), aux_extra = implicit_acc 등),
  resume.pt (step 마다; LoRA·optimizer·step·conf), loss_curve.{png,json}, 끝나면 lora.safetensors (+ .json; gen.py --lora).
이어 하기: 같은 명령 → resume.pt 다음 step (conf 가 다르면 멈춤), lora.safetensors 와 같은 conf 의 .json 이 있으면 아무것도 안 함.
conf ident = Wan ckpt 내용 지문 (wan.ckpt_fp: 파일 앞뒤 1 MiB sha256 + HF etag) + 짝 cache .pt 파일 내용 sha256 → 바뀌면 섞지 않고 멈춤 (Codex r1)."""
import argparse
import csv
import json
import os
import time

import torch

from utils_local.jepa_reward import wan
from utils_local.jepa_reward.train import batch_of_v2
from utils_local.lora_train import losses as L
from utils_local.lora_train.train import LOG_COLS, _h, conf_diff


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True, help="b12_pairs cache 폴더 (manifest.json + <pair_id>.pt)")
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=2); ap.add_argument("--batch_size", type=int, default=1, help="짝 수")
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift", type=float, default=0.0); ap.add_argument("--dpo_beta", type=float, default=None, help="없으면 5000 (Diffusion-DPO)")
    ap.add_argument("--stop_after", type=int, default=0); ap.add_argument("--device", default="cuda")
    return ap


def make_pair_batch(data, step, bs, seed, shift):
    """(seed, step) → idx, xw, xl, ε, σ (CPU). ε·σ 는 짝마다 w·l 공통."""
    idx = batch_of_v2(len(data), step, bs, seed)
    g = torch.Generator().manual_seed(seed * 1000003 + step)
    xw = torch.stack([data[i]["w"] for i in idx]).float(); xl = torch.stack([data[i]["l"] for i in idx]).float()
    eps = torch.randn(xw.shape, generator=g)
    sig = wan.flow_sigma(torch.rand(len(idx), generator=g), shift)
    return {"idx": idx, "xw": xw, "xl": xl, "eps": eps, "sig": sig}


def pair_files_sha(data_dir, pairs):
    """짝 cache 파일 내용 sha256 (작음: latent 둘 + emb)."""
    import hashlib
    return [[p, hashlib.sha256(open(os.path.join(data_dir, p + ".pt"), "rb").read()).hexdigest()[:16]] for p in pairs]


def make_conf(a, loss, man, shift, ckpt_id):
    c = {"loss": loss.name, "steps": a.steps, "batch_size": a.batch_size, "lr": a.lr, "rank": a.rank, "seed": a.seed, "shift": shift,
         "ckpt": os.path.basename(os.path.normpath(a.ckpt)), "pairs": man["pairs"], **loss.conf(),
         "ident": {"ckpt": ckpt_id, "data": {"path": os.path.abspath(a.data), "hash": _h([man["pairs"], pair_files_sha(a.data, man["pairs"])])}}}
    return json.loads(json.dumps(c))


def main(argv=None):
    a = parser().parse_args(argv)
    loss = L.get("vjs_dpo")(a)
    man = json.load(open(os.path.join(a.data, "manifest.json")))
    if not man.get("pairs"):
        raise SystemExit(f"[b12_train] {a.data} 에 짝이 없음")
    os.makedirs(a.out, exist_ok=True)
    shift = a.shift or wan.flow_shift(a.ckpt)
    conf = make_conf(a, loss, man, shift, {"fp": wan.ckpt_fp(a.ckpt, ["transformer", "scheduler"]), "path": os.path.abspath(a.ckpt)})
    lora_path, rpath = os.path.join(a.out, "lora.safetensors"), os.path.join(a.out, "resume.pt")
    if os.path.exists(lora_path + ".json"):
        old = json.load(open(lora_path + ".json")).get("conf") or {}
        if old != conf:
            raise SystemExit(f"[b12_train] {a.out} 에 다른 설정의 LoRA 가 있음: {conf_diff(old, conf)}")
        if os.path.exists(lora_path):
            print(f"[b12_train] 이미 끝남: {lora_path}"); return 0
    data = [torch.load(os.path.join(a.data, p + ".pt"), map_location="cpu", weights_only=False) for p in man["pairs"]]
    dev = torch.device(a.device)
    tr = wan.load_transformer(a.ckpt, dev)
    for prm in tr.parameters():
        prm.requires_grad_(False)
    torch.manual_seed(a.seed)
    names = wan.inject(tr, a.rank)
    tr.enable_gradient_checkpointing()
    loss.setup({"pairs": data, "tr": tr})
    params = [prm for prm in tr.parameters() if prm.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    step0, last_row = 0, None
    if os.path.exists(rpath):
        st = torch.load(rpath, map_location="cpu", weights_only=False)
        if st["conf"] != conf:
            raise SystemExit(f"[b12_train] resume.pt 설정이 다름: {conf_diff(st['conf'], conf)}")
        tr.load_state_dict(st["lora"], strict=False); opt.load_state_dict(st["opt"]); step0 = st["step"]
        last_row = st.get("row")
        print(f"[b12_train] resume.pt 에서 이어감: step {step0} 다음부터", flush=True)
    with open(os.path.join(a.out, "conf.json.tmp"), "w") as f:     # 재개 검사를 통과한 뒤에 (Codex r1)
        json.dump(conf, f, indent=1)
    os.replace(os.path.join(a.out, "conf.json.tmp"), os.path.join(a.out, "conf.json"))
    print(f"[b12_train] vjs_dpo β {loss.beta} | LoRA {len(names)} layer | 짝 {len(data)} steps {a.steps} batch {a.batch_size} seed {a.seed} shift {shift}",
          flush=True)
    log = os.path.join(a.out, "train_log.csv")
    if step0 == 0 and os.path.exists(log):
        os.replace(log, log + ".stale")
    new = not os.path.exists(log)
    if not new:                                   # 끊겨 반쯤 쓴 마지막 줄 (개행으로 안 끝남) 을 잘라 낸 뒤 이어 씀 (Codex r3)
        with open(log, "rb+") as f:
            raw_b = f.read()
            if raw_b and not raw_b.endswith(b"\n"):
                f.truncate(raw_b.rfind(b"\n") + 1)
        new = os.path.getsize(log) == 0
    fl = open(log, "a", newline=""); lw = csv.writer(fl)
    if new:
        lw.writerow(LOG_COLS); fl.flush()
    if last_row is not None:                    # resume.pt 저장 뒤 log 기록 전에 끊겼으면 그 step 행을 resume.pt 에서 되살림 (Codex r2)
        logged = {r.get("step") for r in csv.DictReader(open(log, newline="")) if len(r) == len(LOG_COLS) and None not in r.values()}
        if str(last_row[0]) not in logged:
            lw.writerow(last_row); fl.flush()

    def fwd(xt, s, c, grad):
        ts = wan.expand_timestep((s * 1000).to(dev), xt)
        with torch.set_grad_enabled(grad), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            return tr(hidden_states=xt.to(torch.bfloat16), timestep=ts, encoder_hidden_states=c, return_dict=False)[0].float()

    tr.train()
    for step in range(step0, a.steps):
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        b = make_pair_batch(data, step, a.batch_size, a.seed, shift)
        c = torch.stack([data[i]["prompt_embeds"] for i in b["idx"]]).to(dev, torch.bfloat16)
        lo, raw, st = loss.pair_step(fwd, tr, b["xw"].to(dev), b["xl"].to(dev), b["eps"].to(dev), b["sig"].to(dev), c)
        if not torch.isfinite(lo):
            raise SystemExit(f"[b12_train] step {step + 1}: DPO loss 가 유한하지 않음 ({float(lo)}) → resume.pt 를 건드리지 않고 멈춤")
        opt.zero_grad(set_to_none=True)
        lo.backward()
        try:
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        except RuntimeError as e:
            raise SystemExit(f"[b12_train] step {step + 1}: gradient 가 유한하지 않음 ({e}) → resume.pt 를 건드리지 않고 멈춤")
        opt.step()
        peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0
        lv = float(lo)
        row = [step + 1, " ".join(man["pairs"][i] for i in b["idx"]), " ".join(f"{x:.3f}" for x in b["sig"].tolist()), "base dpo", f"{lv:.6f}",
               f"{raw:.6f}", f"{lv:.6f}", "1", "0", f"{gn:.4g}", ";".join(f"{k}={v:.4g}" for k, v in st.items()),
               f"{time.time() - t0:.1f}", f"{peak:.0f}"]
        torch.save({"conf": conf, "step": step + 1, "lora": wan.lora_state(tr), "opt": opt.state_dict(), "row": row}, rpath + ".tmp")
        os.replace(rpath + ".tmp", rpath)
        lw.writerow(row)
        fl.flush()
        try:
            from utils_local.jepa_reward.plot_loss import plot as _plot_loss
            _plot_loss(log)
        except Exception as _e:
            print(f"[plot_loss] 건너뜀: {_e}", flush=True)
        print(f"[b12_train] step {step + 1}/{a.steps}  dpo {lv:.4f}  acc {st['implicit_acc']:.2f}  θ err {raw:.4f}  ref err {st['ref_err']:.4f}  "
              f"|g| {gn:.3g}  {time.time() - t0:.1f} s  peak {peak:.0f} MiB", flush=True)
        if a.stop_after and step + 1 == a.stop_after and step + 1 < a.steps:
            print(f"[b12_train] --stop_after {a.stop_after}: resume.pt 만 남기고 멈춤", flush=True); return 0
    wan.save_lora(tr, lora_path, conf=conf, layers=len(names), rank=a.rank, method="b12_train:vjs_dpo")
    print(f"[Done] b12_train vjs_dpo -> {lora_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
