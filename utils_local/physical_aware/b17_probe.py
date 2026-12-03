"""B17 고정 probe: LoRA 학습이 L_FM (와 motion 항) 을 실제로 줄였는가 — 모든 model 에 같은 (clip, σ, ε) 를 주고 before (LoRA 없음) 와 after 를 맞댄다.

학습 log 의 L_FM 은 step 마다 clip·σ·ε 가 달라 (train.py make_batch) 앞·뒤를 비교할 수 없으므로, 여기서는 고정 probe 하나로 잰다.
  probe = 학습 latent 폴더 manifest 의 앞 --n_clips 개 clip (B9·B14 학습 clip 과 같음) × σ grid --n_sigma 개 × noise seed --n_noise 개.
    σ_j = flow_sigma(u_j, shift), u_j = (j + 0.5)/n_sigma (학습의 u ~ U(0,1) → σ 분포의 등간격 분위수; shift = ckpt scheduler flow_shift = 학습과 같음).
    ε_{c,k} = randn(latent shape, Generator().manual_seed(noise_base + 1000003·k + c)) (σ·model 끼리 같은 ε = common random numbers).
  L_FM = train.py 의 Wan 식 그대로 (backbone.WanBackend.prepare·forward·per_sample 를 그대로 부름):
    x_t = (1−σ)x0 + σε (CPU fp32 → device), v* = ε − x0, timestep = 1000σ (expand), forward bf16 autocast, mean((v − v*)²) (표본마다).
  motion 항 (λ 없는 원값) = losses/motion.py 의 MotionLoss.motion(x̂0) 그대로, x̂0 = x_t − σ·v, 표본마다 batch 1 로 (학습도 batch 1).
    세 가지 (pgml_loss · pgml_trans_loss · ours_trans_loss) 를 모든 model 에서 잼 (표에는 motion arm 의 자기 항만).
  before = 같은 transformer 에 LoRA 를 넣고 up = 0 (출력 = 바탕 모델과 같음), after = 그 LoRA 가중치를 불러 넣음 (rank 16, scale 1 = 학습과 같음).

  python -m utils_local.physical_aware.b17_probe discover --lora_root ckpt/lora_ckpt --b14_record <B14/record> --data <latent 폴더> --out <record/models.csv>
  python -m utils_local.physical_aware.b17_probe probe --models <models.csv> --ckpt <Wan> --data <latent 폴더> --rows <record/rows> --batch_size 8
    (--status_only 1: GPU 를 쓰지 않고 설정 확인·남은 unit 만 → exit 0 다 끝남, 10 남음; shell 이 GPU 대기 전에 부름)
  python -m utils_local.physical_aware.b17_probe report --models <models.csv> --rows <record/rows> --out <eval/B17_probe>  (→ .csv .md _table.json _per_sigma.csv)
이어 하기: rows/<key>.jsonl 에 batch 마다 줄을 붙이고 flush·fsync → 같은 명령이면 끝난 unit (clip, noise, σ) 은 건너뜀, 다 끝난 model 은 LoRA 도 안 읽음.
  rows/<key>.conf.json (probe 설정 + LoRA 파일 지문) 이 지금 설정과 다르면 섞지 않고 멈춤. 반쯤 쓴 마지막 줄은 버리고 그 unit 을 다시 함.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import signal
import sys
import time
from types import SimpleNamespace

import torch

MOTIONS = ("pgml_loss", "pgml_trans_loss", "ours_trans_loss")
BASE_MODEL = "Wan2.2-TI2V-5B-Diffusers"
# 표시 이름 (B14 표와 같음): baseline 방법은 그대로, 사용자 제안 loss 는 "ours (…)"
LABELS = {"before": "Wan2.2 (LoRA 없음)", "base": "base", "videorepa": "VideoREPA", "pgml_loss": "PGML", "pgml_trans_loss": "PGML-trans",
          "aprx_vjs_loss": "ours (aprx_vjs)", "vjs_rw": "ours (vjs_rw)", "vjs_rw_contrastive": "ours (vjs_rw_contrastive)",
          "vjs_draft": "ours (vjs_draft)", "ours_trans_loss": "ours (lpmc_trans)"}
ORDER = ["base", "videorepa", "pgml_loss", "pgml_trans_loss", "aprx_vjs_loss", "vjs_rw", "vjs_rw_contrastive", "vjs_draft", "ours_trans_loss"]
MODEL_COLS = ["key", "loss", "label", "setting", "source", "lora", "conf"]


# ------------------------------------------------------------------ 공용
def _wtext(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def _wcsv(path, cols, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def file_sig(p):
    """LoRA 파일 지문: 크기 + 내용 sha256 앞 16 (100 MB 정도라 전부 읽음)."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return {"size": os.path.getsize(p), "sha256": h.hexdigest()[:16]}


def latent_hash(data, stems):
    """probe 에 쓰는 latent·prompt_embeds 파일 내용 hash (같은 이름의 다른 latent 로 이어 하지 않게)."""
    h = hashlib.sha256()
    for s in stems:
        h.update(s.encode())
        with open(os.path.join(data, s + ".pt"), "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()[:16]


def sigma_grid(n, shift):
    from utils_local.jepa_reward import wan
    u = (torch.arange(n, dtype=torch.float32) + 0.5) / n
    return wan.flow_sigma(u, shift)


def noise(shape, base, k, c):
    return torch.randn(shape, generator=torch.Generator().manual_seed(int(base) + 1000003 * int(k) + int(c)))


def units(n_clips, n_noise, n_sigma):
    return [(c, k, j) for c in range(n_clips) for k in range(n_noise) for j in range(n_sigma)]


def finite_row(r):
    """L_FM 과 motion 3 종이 모두 유한한 수인가."""
    vals = [r.get("L_FM")] + [r.get("m_" + n) for n in MOTIONS]
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


def ukey(r):
    return (int(r["ci"]), int(r["ni"]), int(r["si"]))


# ------------------------------------------------------------------ discover
def _hp_tag(hp):
    m = re.search(r"_t([0-9a-f]{8})$", hp)
    return m.group(1) if m else hashlib.sha256(hp.encode()).hexdigest()[:8]


def _lr(x):
    try:
        return f"{float(x):.0e}".replace("e-0", "e-")
    except (TypeError, ValueError):
        return str(x)


def _setting(c):
    lr = _lr(c.get("lr"))
    if c.get("loss") in MOTIONS:
        return f"λ0={c.get('lambda0')} ({c.get('lambda_mode')}), lr={lr}"
    if c.get("loss") == "repa":
        return f"coef={c.get('lambda0', c.get('proj_coeff', ''))}, lr={lr}"
    if c.get("loss") == "aprx_vjs_loss":
        return f"λ0={c.get('lambda0')} ({c.get('lambda_mode')}), lr={lr}"
    return f"lr={lr}"


REQUIRE = ("base", "videorepa", "aprx_vjs_loss", "vjs_rw", "vjs_rw_contrastive", "vjs_draft",
           "pgml_loss:2", "pgml_trans_loss:2", "ours_trans_loss:2")              # "<loss>[:최소 개수]" (B14 motion arm 은 두 설정)
CKPT_SUBS = ["model_index.json", "transformer", "vae", "scheduler"]           # train.py idents 와 같음


def train_data_hash(data):
    """train.py idents() 의 ident.data.hash 를 지금 latent 폴더로 다시 계산 (latent 내용 sha·manifest src·model_id·prep)."""
    from utils_local.lora_train import train as TR
    man = json.load(open(os.path.join(data, "manifest.json")))
    lat = [[s, TR.file_sha(os.path.join(data, s + ".pt"))] for s in man["stems"]]
    for x in lat:
        x[1].pop("path", None)
    return TR._h([lat, (man.get("src") or {}), man.get("model_id"), man.get("prep")])


def ckpt_ident(ckpt):
    from utils_local.lora_train import train as TR
    return json.loads(json.dumps(TR.path_id(ckpt, CKPT_SUBS)))


def discover(lora_root, b14_record, data, n_clips, base_model=BASE_MODEL, b9_glob="*steps40_clips8*", ckpt=None, require=REQUIRE):
    """→ (models, excluded). models[0] = before. B9: ours/<바탕>/*/B9/<b9_glob>/seed=0, baselines/videorepa/<바탕>/B9/<b9_glob>/seed=0.
    B14: <b14_record>/*/train_settings.txt 의 lora_dir, (loss, lr, λ0) 마다 conf.json 이 가장 늦은 것 (= 마지막 code 판; 옛 판은 excluded).
    각 LoRA 의 학습 conf 가 지금 probe 입력과 같은지 확인 (다르면 멈춤): ident.data.hash = 지금 latent 폴더로 다시 계산한 값,
    ident.ckpt = 지금 ckpt 의 path_id (ckpt 를 주면), shift = 지금 ckpt flow_shift. require 의 loss 가 하나라도 없으면 멈춤."""
    man = json.load(open(os.path.join(data, "manifest.json")))
    stems = man["stems"][:n_clips]
    if len(stems) < n_clips:
        raise SystemExit(f"[b17] {data} manifest 의 clip {len(man['stems'])} 개 < n_clips {n_clips}")
    cands = []
    for p in sorted(glob.glob(os.path.join(lora_root, "ours", base_model, "*", "B9", b9_glob, "seed=0", "lora.safetensors"))
                    + glob.glob(os.path.join(lora_root, "baselines", "videorepa", base_model, "B9", b9_glob, "seed=0", "lora.safetensors"))):
        cands.append(("B9", p))
    b14 = {}
    for ts in sorted(glob.glob(os.path.join(b14_record, "*", "train_settings.txt"))):
        kv = dict(l.split("=", 1) for l in open(ts).read().splitlines() if "=" in l)
        ld = kv.get("lora_dir", "")
        p = os.path.join(ld, "lora.safetensors")
        if not (ld and os.path.isfile(p) and os.path.isfile(p + ".json")):
            continue
        g = (kv.get("loss"), kv.get("lr"), kv.get("lambda0"), kv.get("lambda_mode"))
        b14.setdefault(g, []).append((os.path.getmtime(os.path.join(ld, "conf.json")), p, kv.get("motion_src", "")))
    excluded = []
    for g, xs in sorted(b14.items()):
        xs.sort()
        cands.append(("B14", xs[-1][1]))
        excluded += [{"lora": p, "why": f"B14 같은 설정 {g} 의 옛 code 판 (motion_src {ms}); 가장 늦은 {xs[-1][1]} 을 씀"} for _, p, ms in xs[:-1]]
    models = [{"key": "before", "loss": "before", "label": LABELS["before"], "setting": "-", "source": "-", "lora": "", "conf": ""}]
    want_dh = train_data_hash(data)
    want_ck = ckpt_ident(ckpt) if ckpt else None
    if ckpt:
        from utils_local.jepa_reward import wan
        want_shift = wan.flow_shift(ckpt)
    bad = []
    for src, p in cands:
        d = os.path.dirname(p)
        if not os.path.isfile(p + ".json"):
            excluded.append({"lora": p, "why": "lora.safetensors.json 없음 (끝나지 않음)"}); continue
        c = json.load(open(p + ".json")).get("conf") or json.load(open(os.path.join(d, "conf.json")))
        c_st = c.get("data", "").split(":", 1)[-1].split(",")
        why = []
        if c_st != stems:
            why.append(f"학습 clip {c_st} ≠ probe clip {stems}")
        if c.get("rank") != 16 or c.get("steps") != 40:
            why.append(f"rank {c.get('rank')} steps {c.get('steps')} (16·40 이 아님)")
        if why:
            excluded.append({"lora": p, "why": "; ".join(why)}); continue
        idt = c.get("ident") or {}
        if idt.get("data", {}).get("hash") != want_dh:
            bad.append(f"{p}: 학습 latent hash {idt.get('data', {}).get('hash')} ≠ 지금 probe latent {want_dh}")
        if want_ck is not None and idt.get("ckpt") != want_ck:
            bad.append(f"{p}: 학습 ckpt {idt.get('ckpt')} ≠ 지금 ckpt {want_ck}")
        if ckpt and float(c.get("shift", -1)) != float(want_shift):
            bad.append(f"{p}: 학습 shift {c.get('shift')} ≠ {want_shift}")
        loss = "videorepa" if c["loss"] == "repa" else c["loss"]
        hp = os.path.basename(os.path.dirname(d))
        models.append({"key": f"{loss}_t{_hp_tag(hp)}", "loss": loss, "label": LABELS.get(loss, loss), "setting": _setting(c),
                       "source": src, "lora": os.path.abspath(p), "conf": os.path.abspath(os.path.join(d, "conf.json"))})
    if bad:
        raise SystemExit("[b17] LoRA 학습 입력이 지금 probe 입력과 다름 (섞지 않음):\n  " + "\n  ".join(bad))
    cnt = {}
    for m in models:
        cnt[m["loss"]] = cnt.get(m["loss"], 0) + 1
    miss = [r for r in require if cnt.get(r.split(":")[0], 0) < int((r.split(":") + ["1"])[1])]
    if miss or len(models) < 2:
        raise SystemExit(f"[b17] 비교할 LoRA 가 없음·필수 arm 없음: {miss} (찾은 model {[m['key'] for m in models]})")
    keys = [m["key"] for m in models]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"[b17] model key 가 겹침: {keys}")
    rank = {k: i for i, k in enumerate(ORDER)}
    models = models[:1] + sorted(models[1:], key=lambda m: (rank.get(m["loss"], 99), m["setting"], m["key"]))
    return models, excluded, stems


# ------------------------------------------------------------------ probe
def code_fp():
    """계산 code 지문 (Codex r3): WanBackend 의 prepare·forward·per_sample·x0hat 원문 (backbone.py 의 다른 부분 수정에는 안 바뀜),
    motion loss 함수 file (motion.py·b14_pgml_full.py·b5_losses.py)·wan.py, motion 인자. 다르면 이어 하지 않음."""
    import inspect
    from utils_local.jepa_reward import wan
    from utils_local.lora_train import backbone as BB
    from utils_local.lora_train.losses import motion as M
    from utils_local.physical_aware import b14_pgml_full as PF, b5_losses as ML
    h = hashlib.sha256()
    for f in ("prepare", "forward", "per_sample", "x0hat"):
        h.update(inspect.getsource(getattr(BB.WanBackend, f)).encode())
    for mod in (wan, M, PF, ML):
        h.update(open(mod.__file__, "rb").read())
    h.update(json.dumps({n: lo.kwargs() for n, lo in motion_fns().items()}, sort_keys=True).encode())
    return h.hexdigest()[:16]


def probe_conf(a, stems, shift, sig, lat_h):
    return {"stems": stems, "n_noise": a.n_noise, "noise_base": a.noise_base, "n_sigma": a.n_sigma, "shift": shift,
            "sigmas": [round(float(s), 7) for s in sig], "batch_size": a.batch_size, "rank": a.rank, "latent_hash": lat_h,
            "ckpt": ckpt_ident(a.ckpt), "motion": MOTIONS, "lfm": "WanBackend.per_sample (train.py)", "code": code_fp(), "v": 3}


def read_rows(path, repair=True):
    """jsonl → {unit: row}. 반쯤 쓴 (파싱 안 되는) 마지막 줄은 버리고 파일을 tmp → rename 으로 다시 씀. 중간 줄이 깨졌으면 멈춤."""
    if not os.path.exists(path):
        return {}
    text = open(path).read()
    lines = [x for x in text.split("\n") if x.strip()]
    rows, good = {}, []
    for i, l in enumerate(lines):
        try:
            r = json.loads(l)
            ukey(r)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            if i == len(lines) - 1:
                print(f"[b17] {path}: 끊겨 반쯤 쓴 마지막 줄을 버림", flush=True)
                break
            raise SystemExit(f"[b17] {path} 의 {i + 1} 번째 줄이 깨짐 (마지막 줄이 아님)")
        rows.setdefault(ukey(r), r)
        good.append(l)
    if repair and (len(good) != len(lines) or (text and not text.endswith("\n"))):
        _wtext(path, "".join(x + "\n" for x in good))
    return rows


def motion_fns():
    from utils_local.lora_train import losses as L
    ns = SimpleNamespace(lambda_mode=None, lambda0=None, batch_size=1, motion_ref=0)
    return {n: L.get(n)(ns) for n in MOTIONS}


def eval_batch(tr, bk, x0, eps, sig, c, dev, mfns):
    """한 batch (CPU x0·ε·σ, device c) → 표본마다 (L_FM, {motion: 값}). train.py 와 같은 prepare·forward·per_sample, no_grad."""
    b = {"x0": x0, "eps": eps, "sig": sig}
    bk.prepare(b, dev)
    with torch.no_grad():
        v = bk.forward(tr, b, c, False, dev)
        per = bk.per_sample(v, b)
        x0hat = bk.x0hat(b, v)
        out = []
        for i in range(len(per)):
            m = {}
            for n, lo in mfns.items():
                val = float(lo.motion(x0hat[i:i + 1])["loss"])
                m[n] = val if math.isfinite(val) else None
            out.append((float(per[i]), m))
    return out


def set_lora(tr, path, rank):
    """path = "" → up 을 0 으로 (바탕 모델과 같은 출력). 아니면 파일의 down·up 을 그대로 (key 가 하나라도 다르면 멈춤)."""
    from utils_local.jepa_reward import wan
    keys = set(wan.lora_state(tr))
    if not path:
        sd = {k: torch.zeros_like(v) for k, v in tr.state_dict().items() if k in keys and ".up." in k}
        tr.load_state_dict(sd, strict=False)
        return
    from safetensors.torch import load_file
    meta = json.load(open(path + ".json"))
    if int(meta.get("rank", rank)) != rank:
        raise SystemExit(f"[b17] {path}: rank {meta.get('rank')} ≠ {rank}")
    sd = load_file(path)
    if set(sd) != keys:
        raise SystemExit(f"[b17] {path}: LoRA key 가 다름 (없음 {len(keys - set(sd))}, 남음 {len(set(sd) - keys)})")
    tr.load_state_dict(sd, strict=False)


def run_probe(a):
    from utils_local.jepa_reward import wan
    from utils_local.lora_train import backbone as BB
    models = list(csv.DictReader(open(a.models)))
    man = json.load(open(os.path.join(a.data, "manifest.json")))
    stems = man["stems"][:a.n_clips]
    shift = a.shift or wan.flow_shift(a.ckpt)
    sig = sigma_grid(a.n_sigma, shift)
    lat_h = latent_hash(a.data, stems)
    pc = probe_conf(a, stems, shift, sig, lat_h)
    U = units(len(stems), a.n_noise, a.n_sigma)
    Us = set(U)
    if a.status_only:                                     # 읽기만 (lock·쓰기 없음): 끝남 0, 남음 10
        lockf = None
    else:                                                 # rows 폴더에 쓰는 probe 는 하나만 (복구·append 를 같은 lock 안에서)
        import fcntl
        os.makedirs(a.rows, exist_ok=True)
        lockf = open(os.path.join(a.rows, ".probe.lock"), "w")
        try:
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"[b17] 다른 probe 가 {a.rows} 에 쓰는 중 (.probe.lock) → 멈춤")
    todo = []
    for m in models:
        cf = os.path.join(a.rows, m["key"] + ".conf.json")
        want = dict(pc, model=m["key"], lora=m["lora"], lora_sig=file_sig(m["lora"]) if m["lora"] else None)
        rp = os.path.join(a.rows, m["key"] + ".jsonl")
        if os.path.exists(rp) and not os.path.exists(cf):
            raise SystemExit(f"[b17] {rp} 는 있는데 {cf} 가 없음 → 어떤 설정의 값인지 모름 (섞지 않음; 옮기고 다시)")
        if os.path.exists(cf):
            old = json.load(open(cf))
            if old != json.loads(json.dumps(want)):
                diff = {k: (old.get(k), v) for k, v in json.loads(json.dumps(want)).items() if old.get(k) != v}
                raise SystemExit(f"[b17] {cf} 설정이 지금과 다름 (섞지 않음): {diff}")
        elif not a.status_only:
            _wtext(cf, json.dumps(want, indent=1, ensure_ascii=False))
        done = read_rows(rp, repair=not a.status_only)
        nonf = [u for u, r in done.items() if not finite_row(r)]
        if nonf:
            raise SystemExit(f"[b17] {rp}: 유한하지 않은 값의 unit {nonf[:3]} (섞지 않음)")
        extra = set(done) - Us
        if extra:
            raise SystemExit(f"[b17] {m['key']}: probe 에 없는 unit 이 rows 에 있음 {sorted(extra)[:3]} (섞지 않음)")
        left = [u for u in U if u not in done]
        print(f"[b17] {m['key']}: {len(U) - len(left)}/{len(U)} unit 끝남", flush=True)
        if left:
            todo.append((m, left))
    if not todo:
        print("[b17] 모든 model 끝남 (건너뜀)", flush=True)
        return 0
    if a.status_only:
        print(f"[b17] --status_only: 남은 model {len(todo)} 개 → exit 10", flush=True)
        return 10
    data = {s: torch.load(os.path.join(a.data, s + ".pt"), map_location="cpu", weights_only=False) for s in stems}
    x0s = [data[s]["latents"].float() for s in stems]
    eps = {(c, k): noise(x0s[c].shape, a.noise_base, k, c) for c in range(len(stems)) for k in range(a.n_noise)}
    dev = torch.device(a.device)
    bk = BB.WanBackend(SimpleNamespace(ckpt=a.ckpt, shift=a.shift, lora_alpha=None))
    tr = bk.load_transformer(a.ckpt, dev)
    for p in tr.parameters():
        p.requires_grad_(False)
    torch.manual_seed(0)
    bk.inject(tr, a.rank)
    tr.eval()
    mfns = motion_fns()
    nb = 0                                                 # 이번 실행에서 돈 batch 수 (모든 model 합; --stop_after_batches)
    for m, left in todo:
        t0 = time.time()
        set_lora(tr, m["lora"], a.rank)
        path = os.path.join(a.rows, m["key"] + ".jsonl")
        with open(path, "a") as f:
            for i in range(0, len(left), a.batch_size):
                ub = left[i:i + a.batch_size]
                x0 = torch.stack([x0s[c] for c, _, _ in ub])
                e = torch.stack([eps[(c, k)] for c, k, _ in ub])
                s = torch.stack([sig[j] for _, _, j in ub])
                cc = torch.stack([data[stems[c]]["prompt_embeds"] for c, _, _ in ub]).to(dev, torch.bfloat16)
                res = eval_batch(tr, bk, x0, e, s, cc, dev, mfns)
                if not all(math.isfinite(l) and all(v is not None for v in mv.values()) for l, mv in res):
                    raise SystemExit(f"[b17] {m['key']}: L_FM 또는 motion 항이 유한하지 않음 {ub} {res} → 기록하지 않고 멈춤")
                for (c, k, j), (l, mv) in zip(ub, res):
                    f.write(json.dumps({"ci": c, "ni": k, "si": j, "clip": stems[c], "noise_seed": int(a.noise_base) + 1000003 * k + c,
                                        "sigma": round(float(sig[j]), 7),
                                        "L_FM": l, **{"m_" + n: mv[n] for n in MOTIONS}}) + "\n")
                f.flush(); os.fsync(f.fileno())
                print(f"[b17] {m['key']}: {min(i + a.batch_size, len(left))}/{len(left)} unit ({time.time() - t0:.1f} s)", flush=True)
                nb += 1
                if a.stop_after_batches and nb >= a.stop_after_batches:
                    print(f"[b17] --stop_after_batches {a.stop_after_batches}: 멈춤 (시험용; 같은 명령으로 이어서)", flush=True)
                    return 0
    print("[b17] probe 끝", flush=True)
    return 0


# ------------------------------------------------------------------ report
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _f(x, nd=5):
    return "" if x is None else f"{x:.{nd}f}"


def _pct(d, b):
    return None if d is None or not b else 100.0 * d / b


def paired(before, after, field):
    """같은 unit 끼리 짝: (before 평균, after 평균, Δ, %, 낮아진 unit 수, 짝 수). 둘 다 값이 있는 unit 만."""
    ks = [k for k in after if k in before and before[k].get(field) is not None and after[k].get(field) is not None]
    if not ks:
        return None
    b = _mean([before[k][field] for k in ks]); af = _mean([after[k][field] for k in ks])
    lower = sum(after[k][field] < before[k][field] for k in ks)
    return {"before": b, "after": af, "delta": af - b, "pct": _pct(af - b, b), "lower": lower, "n": len(ks)}


def report(a):
    models = list(csv.DictReader(open(a.models)))
    if not models or models[0]["key"] != "before":
        raise SystemExit(f"[b17] {a.models} 의 첫 model 이 before 가 아님")
    nocf = [m["key"] for m in models if not os.path.isfile(os.path.join(a.rows, m["key"] + ".conf.json"))]
    if nocf:
        raise SystemExit(f"[b17] probe 가 아직 안 된 model (conf 없음): {nocf}")
    rows = {m["key"]: read_rows(os.path.join(a.rows, m["key"] + ".jsonl"), repair=False) for m in models}   # 보고는 읽기만 (Codex r2)
    conf0 = json.load(open(os.path.join(a.rows, "before.conf.json")))
    N = len(conf0["stems"]) * conf0["n_noise"] * conf0["n_sigma"]
    U = set(units(len(conf0["stems"]), conf0["n_noise"], conf0["n_sigma"]))
    miss = {k: len(U - set(v)) for k, v in rows.items() if set(v) != U}
    if miss:
        raise SystemExit(f"[b17] probe unit 이 맞지 않음 (model: 빠진 unit 수; 남는 unit 도 멈춤): {miss}")
    for k, v in rows.items():
        bad = [u for u, r in v.items() if not finite_row(r)]
        if bad:
            raise SystemExit(f"[b17] {k}: 값이 없는 unit {bad[:3]}")
    for m in models:
        c = json.load(open(os.path.join(a.rows, m["key"] + ".conf.json")))
        cur = {"model": m["key"], "lora": m["lora"], "lora_sig": file_sig(m["lora"]) if m["lora"] else None}
        if {k: c.get(k) for k in cur} != json.loads(json.dumps(cur)):
            raise SystemExit(f"[b17] {m['key']}: rows 의 LoRA (경로·지문) 가 지금 models.csv 의 LoRA 와 다름 — {c.get('lora')} {c.get('lora_sig')} vs {cur}")
        if {k: v for k, v in c.items() if k not in ("model", "lora", "lora_sig")} != {k: v for k, v in conf0.items() if k not in ("model", "lora", "lora_sig")}:
            raise SystemExit(f"[b17] {m['key']} 의 probe 설정이 before 와 다름")
    B = rows["before"]
    tab, per_sig, js = [], [], []
    for m in models[1:]:
        R = rows[m["key"]]
        fm = paired(B, R, "L_FM")
        mo = paired(B, R, "m_" + m["loss"]) if m["loss"] in MOTIONS else None
        tab.append({"arm": m["label"], "setting": m["setting"], "source": m["source"], "key": m["key"],
                    "L_FM_before": _f(fm["before"], 6), "L_FM_after": _f(fm["after"], 6), "L_FM_delta": _f(fm["delta"], 6),
                    "L_FM_pct": _f(fm["pct"], 2), "L_FM_lower_units": f"{fm['lower']}/{fm['n']}",
                    "motion_term": m["loss"] if mo else "", "motion_before": _f(mo and mo["before"], 6), "motion_after": _f(mo and mo["after"], 6),
                    "motion_delta": _f(mo and mo["delta"], 6), "motion_pct": _f(mo and mo["pct"], 2),
                    "motion_lower_units": f"{mo['lower']}/{mo['n']}" if mo else ""})
        js.append({"key": m["key"], "arm": m["label"], "setting": m["setting"], "lora": m["lora"], "L_FM": fm, "motion": mo,
                   "L_FM_down": fm["delta"] < 0, "motion_down": (mo["delta"] < 0) if mo else None})
        for j, s in enumerate(conf0["sigmas"]):
            sb = {k: v for k, v in B.items() if k[2] == j}; sa = {k: v for k, v in R.items() if k[2] == j}
            f2 = paired(sb, sa, "L_FM"); m2 = paired(sb, sa, "m_" + m["loss"]) if m["loss"] in MOTIONS else None
            per_sig.append({"arm": m["label"], "setting": m["setting"], "key": m["key"], "sigma_idx": j, "sigma": s,
                            "L_FM_before": _f(f2["before"], 6), "L_FM_after": _f(f2["after"], 6), "L_FM_delta": _f(f2["delta"], 6),
                            "L_FM_pct": _f(f2["pct"], 2), "L_FM_lower_units": f"{f2['lower']}/{f2['n']}",
                            "motion_before": _f(m2 and m2["before"], 6), "motion_after": _f(m2 and m2["after"], 6),
                            "motion_delta": _f(m2 and m2["delta"], 6), "motion_pct": _f(m2 and m2["pct"], 2)})
    cols = list(tab[0].keys()) if tab else ["arm"]
    _wcsv(a.out + ".csv", cols, tab)
    _wcsv(a.out + "_per_sigma.csv", list(per_sig[0].keys()) if per_sig else ["arm"], per_sig)
    md = [f"고정 probe: 학습 clip {len(conf0['stems'])} × σ {conf0['n_sigma']} (u 분위수, shift {conf0['shift']}) × noise {conf0['n_noise']} = {N} unit, "
          f"before = Wan2.2 (LoRA 없음). Δ = after − before (같은 unit 짝 평균), 낮아진 unit = after < before 인 unit 수.", "",
          "| arm | setting | L_FM ↓ before → after | Δ (%) | 낮아진 unit | motion 항 ↓ before → after | Δ (%) | 낮아진 unit |",
          "|---|---|---|---|---|---|---|---|"]
    for r in tab:
        mo = (f"{r['motion_term']}: {r['motion_before']} → {r['motion_after']}", f"{r['motion_delta']} ({r['motion_pct']}%)", r["motion_lower_units"]) \
            if r["motion_term"] else ("-", "-", "-")
        md.append(f"| {r['arm']} | {r['setting']} | {r['L_FM_before']} → {r['L_FM_after']} | {r['L_FM_delta']} ({r['L_FM_pct']}%) | {r['L_FM_lower_units']} "
                  f"| {mo[0]} | {mo[1]} | {mo[2]} |")
    _wtext(a.out + ".md", "\n".join(md) + "\n")
    _wtext(a.out + "_table.json", json.dumps({"probe": conf0, "units": N, "arms": js}, indent=1, ensure_ascii=False))
    down = [x["arm"] + (f" [{x['setting']}]") for x in js if x["L_FM_down"]]
    print(f"[b17] 표 → {a.out}.{{csv,md}}, {a.out}_table.json, σ 별 → {a.out}_per_sigma.csv | L_FM 내려간 arm {len(down)}/{len(js)}: {down}", flush=True)
    print("\n".join(md), flush=True)
    return 0


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("discover")
    d.add_argument("--lora_root", required=True); d.add_argument("--b14_record", required=True); d.add_argument("--data", required=True)
    d.add_argument("--n_clips", type=int, default=8); d.add_argument("--out", required=True); d.add_argument("--b9_glob", default="*steps40_clips8*")
    d.add_argument("--ckpt", default="", help="주면 각 LoRA 학습 conf 의 ident.ckpt·shift 가 이 ckpt 와 같은지 확인")
    d.add_argument("--require", default=",".join(REQUIRE), help="없으면 멈출 loss (쉼표)")
    p = sp.add_parser("probe")
    p.add_argument("--models", required=True); p.add_argument("--ckpt", required=True); p.add_argument("--data", required=True)
    p.add_argument("--rows", required=True); p.add_argument("--n_clips", type=int, default=8); p.add_argument("--n_sigma", type=int, default=8)
    p.add_argument("--n_noise", type=int, default=2); p.add_argument("--noise_base", type=int, default=17000)
    p.add_argument("--shift", type=float, default=0.0, help="0 = ckpt scheduler flow_shift (학습과 같음)")
    p.add_argument("--batch_size", type=int, default=8); p.add_argument("--rank", type=int, default=16)
    p.add_argument("--device", default="cuda"); p.add_argument("--stop_after_batches", type=int, default=0, help="시험용: n batch 뒤 멈춤")
    p.add_argument("--status_only", type=int, default=0, help="1 = 설정 확인·남은 unit 만 보고 (GPU 안 씀): 다 끝남 0, 남음 10")
    r = sp.add_parser("report")
    r.add_argument("--models", required=True); r.add_argument("--rows", required=True); r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "discover":
        models, excl, stems = discover(a.lora_root, a.b14_record, a.data, a.n_clips, b9_glob=a.b9_glob, ckpt=a.ckpt or None,
                                       require=[x for x in a.require.split(",") if x])
        _wcsv(a.out, MODEL_COLS, models)
        _wcsv(os.path.splitext(a.out)[0] + "_excluded.csv", ["lora", "why"], excl)
        print(f"[b17] model {len(models)} 개 → {a.out} (제외 {len(excl)}), probe clip {stems}", flush=True)
        for m in models:
            print(f"  {m['key']:40s} {m['label']:28s} {m['setting']}", flush=True)
        return 0
    if a.cmd == "probe":
        if a.batch_size < 1:
            raise SystemExit("--batch_size ≥ 1")
        return run_probe(a)
    return report(a)


def _cli():
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return main()
    except KeyboardInterrupt:
        print("[b17] 중단 (신호; 같은 명령으로 이어서 — 끝난 unit 은 jsonl 에 있음)", flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(_cli())
