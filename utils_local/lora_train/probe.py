"""고정 probe 평가 (2026-11-24): 학습 중 loss 곡선을 "같은 입력" 에서 다시 재서 학습이 실제로 loss 를 줄이는지 본다.

왜: train_log.csv 의 loss 는 step 마다 clip·ε·σ 가 무작위 (flow matching) 라 같은 LoRA 라도 σ 에 따라 0.15–1.1 로 흔들린다.
    motion loss (pgml_loss·pgml_trans_loss·ours_trans_loss) 도 x̂0 = x_t − σ·v 의 σ 에 크게 따름 → step 별 raw 곡선으로는 감소를 판단할 수 없음.
무엇: 학습 data 앞 probe_n 개 clip × σ 격자 (probe_sigmas) 에 고정 ε (Generator(probe_seed·1000003 + clip 번호), σ 끼리 같은 ε) 를 두고,
      probe_every step 마다 (그리고 step 0 = 학습 전) no_grad 로
        base = mean((v − v*)²)  (L_base 와 같은 식)
        aux  = 보조 항 값 (motion loss 면 per_video L_motion(x̂0); 아니면 빈 값)
        obj  = base + λ(σ)·aux  (학습과 같은 λ: sched λ0·(1 − σ), fixed λ0; gradnorm 은 probe 에서 정할 수 없어 빈 값)
      를 재서 (probe 항목 평균, σ 별 평균도) <log_dir>/probe_log.csv 에 한 줄 → probe_curve.{png,json}.
학습에 영향 없음: 자기 generator 만 쓰고 (전역 RNG·clip 순서·σ 안 건드림), LoRA·optimizer 를 바꾸지 않으며 conf 에 안 들어감 (옛 resume 과 호환).
batch: probe 항목을 probe_batch 개씩 묶어 forward. resume: train.py 가 resume step 보다 뒤 줄을 지우고, 이미 있는 step 은 다시 재지 않음.
되는 backbone·loss: wan·wan21, loss 는 base 또는 motion 계열 (다른 loss 는 aux 가 pre·hook 을 요구해 probe 에서 base 만 잼)."""
import csv
import hashlib
import json
import math
import os

import torch

from utils_local.lora_train.losses.motion import MotionLoss

COLS_HEAD = ["step", "n", "base", "aux", "obj"]


def parse_sigmas(s):
    v = [float(x) for x in str(s).split(",") if x.strip()]
    if not v or any(not (0.0 < x < 1.0) for x in v):
        raise SystemExit(f"[probe] --probe_sigmas 는 (0,1) 안의 값 목록: {s}")
    return v


def cols(sigmas):
    return COLS_HEAD + [f"base@{s:g}" for s in sigmas] + [f"aux@{s:g}" for s in sigmas]


class Probe:
    def __init__(self, a, loss, bk, data, stems, log_dir, train_conf=None, step0=0):
        self.on = int(getattr(a, "probe_n", 0) or 0) > 0
        if not self.on:
            return
        if bk.name not in ("wan", "wan21"):
            raise SystemExit(f"[probe] --probe_n 은 wan·wan21 backbone 만 (지금 {bk.name})")
        self.a, self.loss, self.bk, self.data = a, loss, bk, data
        self.sigmas = parse_sigmas(a.probe_sigmas)
        self.every = max(1, int(a.probe_every))
        self.bs = max(1, int(a.probe_batch))
        n = min(int(a.probe_n), len(stems))
        self.items = [(i, s) for i in range(n) for s in self.sigmas]
        self.eps = {}
        for i in range(n):
            g = torch.Generator().manual_seed(int(a.probe_seed) * 1000003 + i)
            self.eps[i] = torch.randn(data[i]["latents"].shape, generator=g)
        self.motion = isinstance(loss, MotionLoss)
        self.path = os.path.join(log_dir, "probe_log.csv")
        self.cols = cols(self.sigmas)
        tc = json.dumps(train_conf or {}, sort_keys=True)                    # 학습 conf (model·data ident·seed·λ …) 도 probe 설정에 넣음 (Codex r1)
        self.conf = {"probe_n": n, "probe_sigmas": self.sigmas, "probe_seed": int(a.probe_seed), "probe_every": self.every,
                     "train_conf_sha": hashlib.sha256(tc.encode()).hexdigest()[:16]}
        meta = os.path.join(log_dir, "probe_conf.json")
        old = json.load(open(meta)) if os.path.exists(meta) else None
        if os.path.exists(self.path) and (step0 == 0 or old != self.conf):
            os.replace(self.path, self.path + ".stale")                       # 새 학습 (resume.pt 없음) 이거나 설정이 바뀜 → 옛 줄과 섞지 않음
        if step0 > 0 and old != self.conf:
            print(f"[probe] 경고: resume step {step0} 에서 probe 를 처음 켬·바꿈 → step 0 기준값이 없어 감소 판정 (rel_change) 을 하지 않음", flush=True)
        with open(meta + ".tmp", "w") as f:
            json.dump(self.conf, f, indent=1)
        os.replace(meta + ".tmp", meta)

    def lam_of(self, s):
        """학습과 같은 λ: sched = λ0·(1 − σ), fixed = λ0. gradnorm 은 step 마다 gradient 비율이라 probe 에서 정할 수 없음 → None (obj 를 비움, Codex r1)."""
        if not self.motion:
            return 0.0 if self.loss.aux_name is None else None          # 지원하지 않는 보조 loss: obj 를 비움 (Codex r2)
        if self.loss.lambda_mode == "sched":
            return self.loss.lambda0 * (1.0 - s)
        if self.loss.lambda_mode == "fixed":
            return float(self.loss.lambda0)
        return None

    def trim(self, step0):
        """resume: step0 보다 뒤 줄을 지우고 남은 줄로 요약·그림을 다시 만듦 (train_log 와 같은 규칙; Codex r2)."""
        if not self.on or not os.path.exists(self.path):
            return
        try:
            self._trim(step0)
        finally:
            if os.path.exists(self.path):
                stats(self.path)
                try:
                    plot(self.path)
                except Exception as e:
                    print(f"[probe] 그림 건너뜀: {e}", flush=True)

    def _trim(self, step0):
        rows = list(csv.reader(open(self.path, newline="")))
        if not rows or rows[0] != self.cols:
            os.replace(self.path, self.path + ".stale")
            return
        keep = [r for r in rows[1:] if r and r[0].isdigit() and int(r[0]) <= step0]
        if len(keep) != len(rows) - 1:
            with open(self.path + ".tmp", "w", newline="") as f:
                csv.writer(f).writerows(rows[:1] + keep)
            os.replace(self.path + ".tmp", self.path)

    def done_steps(self):
        if not os.path.exists(self.path):
            return set()
        return {int(r["step"]) for r in csv.DictReader(open(self.path, newline="")) if r.get("step", "").isdigit()}

    def due(self, step, last):
        return self.on and (step == 0 or step % self.every == 0 or step == last) and step not in self.done_steps()

    @torch.no_grad()
    def run(self, step, tr, dev):
        bk, loss, data = self.bk, self.loss, self.data
        was = tr.training
        tr.eval()
        res = []                                                              # (σ, base, aux|None)
        try:
            for k in range(0, len(self.items), self.bs):
                chunk = self.items[k:k + self.bs]
                b = {"idx": [i for i, _ in chunk], "x0": torch.stack([data[i]["latents"] for i, _ in chunk]).float(),
                     "eps": torch.stack([self.eps[i] for i, _ in chunk]), "sig": torch.tensor([s for _, s in chunk], dtype=torch.float32)}
                bk.prepare(b, dev)
                c = torch.stack([data[i]["prompt_embeds"] for i, _ in chunk]).to(dev, torch.bfloat16)
                v = bk.forward(tr, b, c, False, dev)
                base = bk.per_sample(v, b).float().cpu()
                if self.motion:
                    with torch.autocast(device_type=dev.type, enabled=False):
                        r = type(loss).fn(bk.x0hat(b, v).float(), **loss.kwargs())
                    aux = r["per_video"].float().cpu()
                else:
                    aux = None
                for j, (_, s) in enumerate(chunk):
                    res.append((s, float(base[j]), None if aux is None else float(aux[j])))
        finally:
            tr.train(was)
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        bmean = mean([r[1] for r in res])
        amean = mean([r[2] for r in res]) if self.motion else None
        vals = [r[1] for r in res] + [r[2] for r in res if r[2] is not None]
        if not all(math.isfinite(x) for x in vals):                          # NaN·inf 를 기록하지 않음 (Codex r1)
            raise SystemExit(f"[probe] step {step}: probe loss 가 유한하지 않음 → 멈춤 (probe_log 에 쓰지 않음)")
        lams = [self.lam_of(r[0]) for r in res]
        obj = None if any(l is None for l in lams) else mean([r[1] + l * (r[2] or 0.0) for r, l in zip(res, lams)])
        row = [step, len(res), f"{bmean:.10g}", "" if amean is None else f"{amean:.10g}", "" if obj is None else f"{obj:.10g}"]
        row += [f"{mean([r[1] for r in res if r[0] == s]):.10g}" for s in self.sigmas]
        row += ["" if amean is None else f"{mean([r[2] for r in res if r[0] == s]):.10g}" for s in self.sigmas]
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(self.cols)
            w.writerow(row)
        stats(self.path)                                                      # 수치 요약은 그림과 따로 (그림이 실패해도 json 은 갱신; Codex r1)
        try:
            plot(self.path)
        except Exception as e:                                               # 그림 실패는 학습을 멈추지 않음
            print(f"[probe] 그림 건너뜀: {e}", flush=True)
        print(f"[probe] step {step}: base {bmean:.5f}" + ("" if amean is None else f"  aux {amean:.5f}") + ("" if obj is None else f"  obj {obj:.6f}"), flush=True)


def summarize(rows, key):
    """rel_change 는 첫 줄이 step 0 (학습 전) 일 때만 (없으면 None, has_step0 False). monotone_frac = 엄격한 감소 (q < p) 비율."""
    xs = [(int(r["step"]), float(r[key])) for r in rows if r.get(key) not in (None, "")]
    if len(xs) < 2:
        return None
    v = [x for _, x in xs]
    s0 = xs[0][0] == 0
    drops = sum(1 for p, q in zip(v, v[1:]) if q < p)
    return {"first_step": xs[0][0], "has_step0": s0, "first": v[0], "last": v[-1],
            "rel_change": (v[-1] - v[0]) / abs(v[0]) if (s0 and v[0]) else None, "monotone_frac": drops / (len(v) - 1), "n": len(v)}


def _out(path):
    return os.path.join(os.path.dirname(path), "probe_curve")


def stats(path):
    rows = list(csv.DictReader(open(path, newline="")))
    js = {k: summarize(rows, k) for k in ("obj", "base", "aux")}
    out = _out(path)
    with open(out + ".json.tmp", "w") as f:
        json.dump(js, f, indent=1)
    os.replace(out + ".json.tmp", out + ".json")


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        return
    steps = [int(r["step"]) for r in rows]
    keys = [k for k in ("obj", "base", "aux") if all(r.get(k) not in (None, "") for r in rows)]
    sig = [k for k in rows[0] if k.startswith("aux@") and rows[0][k] != ""]
    fig, ax = plt.subplots(1, len(keys) + (1 if sig else 0), figsize=(4.2 * (len(keys) + (1 if sig else 0)), 3.4))
    ax = list(ax) if hasattr(ax, "__len__") else [ax]
    for a_, k in zip(ax, keys):
        a_.plot(steps, [float(r[k]) for r in rows], "o-", ms=3)
        a_.set_title({"obj": "probe objective (base + λ·aux)", "base": "probe base (flow matching)", "aux": "probe aux (motion loss)"}[k], fontsize=9)
        a_.set_xlabel("step"); a_.grid(alpha=0.3)
    if sig:
        a_ = ax[-1]
        for k in sig:
            y = [float(r[k]) for r in rows]
            if not y[0]:
                continue
            a_.plot(steps, [x / y[0] for x in y], "o-", ms=3, label=k.replace("aux@", "σ="))
        a_.set_title("aux / aux(step 0), per σ", fontsize=9); a_.set_xlabel("step"); a_.legend(fontsize=7); a_.grid(alpha=0.3)
    fig.tight_layout()
    out = _out(path)
    fig.savefig(out + ".png.tmp.png", dpi=110); plt.close(fig)
    os.replace(out + ".png.tmp.png", out + ".png")


def complete(a, log_dir, train_conf, n_stems):
    """끝난 학습에 대해 probe 기록이 지금 설정 (probe 인자 + 학습 conf) 과 같고 마지막 step 까지 있는가."""
    meta, path = os.path.join(log_dir, "probe_conf.json"), os.path.join(log_dir, "probe_log.csv")
    if not (os.path.exists(meta) and os.path.exists(path)):
        return False
    tc = json.dumps(train_conf or {}, sort_keys=True)
    every = max(1, int(a.probe_every))
    want = {"probe_n": min(int(a.probe_n), int(n_stems)), "probe_sigmas": parse_sigmas(a.probe_sigmas), "probe_seed": int(a.probe_seed),
            "probe_every": every, "train_conf_sha": hashlib.sha256(tc.encode()).hexdigest()[:16]}
    if json.load(open(meta)) != want:
        return False
    steps = {int(r["step"]) for r in csv.DictReader(open(path, newline="")) if r.get("step", "").isdigit()}
    need = {0, int(a.steps)} | set(range(every, int(a.steps) + 1, every))
    return need <= steps
