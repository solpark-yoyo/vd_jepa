"""B13: WMReward baseline (BoN). WMReward (Yuan et al., CVPR 2026, arXiv 2601.10553) 의 V-JEPA 2 surprise 를 공식 code 그대로 불러
Best-of-N 으로 (prompt, slot) 마다 후보 N 개 중 surprise 가 가장 낮은 것을 고른다. scorer 는 다시 짜지 않는다.

공식 code: utils_local/third_party/WMReward (commit f2af537, submodule vjepa2 @ c2963a4; 고치지 않음)
  BoN 경로 = generator_i2v_multinode.py 의 sampling_method 'rejection': 후보 video 를 load_video (decord, 전 frame, RGB) → [1,C,T,H,W] float →
    /127.5 − 1 → torch.no_grad() 아래 utils.compute_vjepa_loss_sliding_window(img_size 256, window_size 16, loss_exp 2, masking_mode 'causal',
    context_frames 8, mask_ratio 0.75, is_vae_output True, seed 42, stride 4, mode 'max') → np.argmin (가장 낮은 surprise, 같으면 앞 후보).
    (위 값 = 그 script 의 argparse 기본값; compute_wmreward.py 는 mean·stride 8 인데 17 frame video 는 window 가 하나라 결과가 같음.)
  surprise (window 하나) = 1 − cos(predictor(encoder(앞 8 frame token)), layer_norm(target_encoder(16 frame))[뒤 8 frame token]) 의 token 평균,
    target_encoder = copy.deepcopy(encoder) (EMA target 아님, 공식 그대로). 전처리 = vjepa2 video_transforms Resize((256,256), bilinear)
    (가로세로 비율 무시) → ClipToTensor → ImageNet Normalize.
  모델 (우리 쪽 바꾼 점): 공식 기본 ViT-g (vitg.pt 16.5 GB) 대신 이미 있는 ViT-L (vitl.pt = ckpt/original_ckpt/vjepa2-vitl-fpc64-256/original/model.pth,
    5 127 726 842 byte = dl.fbaipublicfiles.com/vjepa2/vitl.pt 와 같은 크기). 만들기는 공식 hub 함수 vjepa2 src.hub.backbones.vjepa2_vit_large
    그대로, torch.hub.load_state_dict_from_url 만 그 URL 일 때 local 파일을 읽게 바꿈 (내려받지 않음). 빠진 key 가 있으면 멈춤.
  timm: vjepa2 src/models/utils/modules.py 가 timm.models.layers.drop_path 만 import. env vd 에 timm 이 없어 (설치 금지) timm 이 없을 때만
    같은 이름의 작은 대체 module 을 sys.modules 에 넣음 (eval·drop_path_rate 0 에서는 항등; 학습 모드에서 쓰이면 timm 과 같은 식).

  python -m utils_local.physical_aware.wmreward_bon plan  --prompts <txt> --limit_prompts 8 --n_seeds 2 --seed0 1000 --n_cand 4 --seed_stride 1000 --out <rec>/candidates.csv
  python -m utils_local.physical_aware.wmreward_bon score --cands <rec>/candidates.csv --cand_root <rec>/cand --out <rec>/scores.jsonl [--batch_size 4]
  python -m utils_local.physical_aware.wmreward_bon select --cands … --cand_root … --scores … --gen_out <rec>/gen --results <results>/wmreward_bon
         --captions <rec>/captions.csv --selection <rec>/selection.csv [--ref_gen <cond>/record/baseline/gen]

seed (결정적, 기록): slot = (prompt_id, slot seed s = seed0 + j, j < n_seeds) — 다른 arm 과 같은 짝 키. 후보 k (k < n_cand) 의 seed = s + k·seed_stride
  (seed_stride > n_seeds 라 slot 사이·후보 사이 겹치지 않음). 후보 0 = slot seed 그대로 = baseline arm 과 같은 noise (같은 바탕 모델·생성 설정이면 같은 video)
  → BoN 은 baseline 을 후보로 포함한 N 개 중 고름. 후보 k 는 gen.py 로 --seed0 seed0 + k·seed_stride --n_seeds n_seeds 를 <cand_root>/c<k>/ 에 만듦.
선택 결과 이름: <prompt_id>_s<slot seed>.mp4 (b9_table 짝 키 (prompt_id, seed) = slot seed) — 실제 고른 후보 seed 는 selection.csv
  (chosen_k, chosen_seed, 후보별 surprise) 에 남김.
이어 하기: score 는 video 마다 scores.jsonl 에 한 줄 (끊긴 마지막 줄 무시), 같은 video 지문 (file_fp) 이고 유한하면 건너뜀. condition.json
  (모델 지문·공식 commit·scorer 설정) 이 다르면 멈춤. select 는 매번 다시 계산 (CPU), 파일은 tmp → rename.
batch: --batch_size = 한 번에 decode 하는 video 수. 공식 compute_vjepa_loss_sliding_window 는 batch 안 모든 window 의 loss 를 하나로
  평균하므로 (video 별 점수가 섞임) scorer 호출은 공식 _vjepa_surprise_batch 처럼 video 하나씩."""
import argparse
import copy
import csv
import glob
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import types
from utils_local.common.baselines import baseline_dir

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WM_ROOT = baseline_dir("WMReward")   # common/baselines.py
VITL_URL = "https://dl.fbaipublicfiles.com/vjepa2/vitl.pt"
VITL_LOCAL = os.path.join(ROOT, "ckpt", "original_ckpt", "vjepa2-vitl-fpc64-256", "original", "model.pth")
# generator_i2v_multinode.py (sampling_method 'rejection') 의 argparse 기본값 = BoN 공식 설정
SCORER = {"img_size": 256, "window_size": 16, "loss_exp": 2, "masking_mode": "causal", "context_frames": 8, "mask_ratio": 0.75,
          "is_vae_output": True, "seed": 42, "stride": 4, "mode": "max"}
SELECT_RULE = "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)"


# ---------------------------------------------------------------- plan (seed 표)
def read_prompts(path, limit=0):
    from utils_local.jepa_reward.gen import read_prompts as rp       # gen.py 와 같은 prompt id (p00, p01, …)
    p = rp(path)
    return p[:limit] if limit else p


def cand_seed(slot_seed, k, stride):
    return int(slot_seed) + int(k) * int(stride)


def plan_rows(prompts, n_seeds, seed0, n_cand, stride):
    if n_cand < 1 or n_seeds < 1:
        raise SystemExit(f"[wmreward_bon] n_cand {n_cand}, n_seeds {n_seeds} 는 1 이상")
    if stride <= n_seeds - 1 and n_cand > 1:
        raise SystemExit(f"[wmreward_bon] seed_stride {stride} 가 n_seeds {n_seeds} 보다 커야 후보 seed 가 slot 사이에서 겹치지 않음")
    rows = []
    for pid, p in prompts:
        for j in range(n_seeds):
            s = seed0 + j
            for k in range(n_cand):
                cs = cand_seed(s, k, stride)
                rows.append({"prompt_id": pid, "slot_seed": s, "cand_k": k, "cand_seed": cs, "cand_video": f"c{k}/videos/{pid}_s{cs}.mp4",
                             "prompt": p})
    seen = {}
    for r in rows:                                   # (prompt, 후보 seed) 가 겹치면 같은 video 를 두 후보로 쓰게 됨
        key = (r["prompt_id"], r["cand_seed"])
        if key in seen:
            raise SystemExit(f"[wmreward_bon] 후보 seed 가 겹침: {key}")
        seen[key] = r
    return rows


def write_csv(path, rows, cols):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    os.replace(path + ".tmp", path)


PLAN_COLS = ["prompt_id", "slot_seed", "cand_k", "cand_seed", "cand_video", "prompt"]


def cmd_plan(a):
    rows = plan_rows(read_prompts(a.prompts, a.limit_prompts), a.n_seeds, a.seed0, a.n_cand, a.seed_stride)
    if os.path.exists(a.out):                        # 옛 표와 다르면 섞지 않음 (후보 폴더·점수가 옛 seed 로 만들어졌을 수 있음)
        old = list(csv.DictReader(open(a.out)))
        new = [{c: str(r[c]) for c in PLAN_COLS} for r in rows]
        if old != new:
            raise SystemExit(f"[wmreward_bon] {a.out} 의 후보 표가 지금 설정과 다름 → 다른 arm 이름·폴더로")
    write_csv(a.out, rows, PLAN_COLS)
    print(f"[wmreward_bon] plan {len(rows)} 후보 ({len(rows) // a.n_cand} slot × {a.n_cand}) -> {a.out}")
    return 0


# ---------------------------------------------------------------- 공식 scorer 불러오기
def _timm_shim():
    """timm 이 없을 때만: vjepa2 src/models/utils/modules.py 가 쓰는 timm.models.layers.drop_path 하나 (timm 0.9 의 식과 같음)."""
    if importlib.util.find_spec("timm") is not None:
        return False
    import diffusers.utils  # noqa: F401  diffusers 가 timm 유무를 먼저 기록하게 (가짜 module 을 진짜로 보지 않게)

    def drop_path(x, drop_prob=0.0, training=False, scale_by_keep=True):
        if drop_prob == 0.0 or not training:
            return x
        keep = 1 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        t = x.new_empty(shape).bernoulli_(keep)
        if keep > 0.0 and scale_by_keep:
            t.div_(keep)
        return x * t
    for n in ("timm", "timm.models", "timm.models.layers"):
        m = types.ModuleType(n); m.__spec__ = importlib.machinery.ModuleSpec(n, None); m.__path__ = []
        sys.modules[n] = m
    sys.modules["timm.models.layers"].drop_path = drop_path
    sys.modules["timm"].models = sys.modules["timm.models"]; sys.modules["timm.models"].layers = sys.modules["timm.models.layers"]
    return True


def load_official(wm_root=WM_ROOT):
    """→ (wm_utils module, backbones module, timm_shim 여부). 공식 utils.py 를 그대로 import (그 안에서 vjepa2 를 sys.path 에 더함)."""
    if not os.path.isfile(os.path.join(wm_root, "vjepa2", "src", "models", "predictor.py")):
        raise SystemExit(f"[wmreward_bon] {wm_root}/vjepa2 submodule 이 비었음 (git submodule update --init --depth 1 vjepa2)")
    shim = _timm_shim()
    for d in (os.path.join(wm_root, "vjepa2"), wm_root):
        if d not in sys.path:
            sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location("wmreward_official_utils", os.path.join(wm_root, "utils.py"))
    wm = importlib.util.module_from_spec(spec); spec.loader.exec_module(wm)
    from src.hub import backbones
    return wm, backbones, shim


def git_head(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def build_models(backbones, local_ckpt=VITL_LOCAL, device="cuda"):
    """공식 hub 함수 vjepa2_vit_large (pretrained=True) 를 그대로 부르되 vitl.pt URL 만 local 파일로. → encoder, target_encoder, predictor."""
    import torch
    if not os.path.isfile(local_ckpt):
        raise SystemExit(f"[wmreward_bon] ViT-L 원본 가중치 없음: {local_ckpt}")
    orig = torch.hub.load_state_dict_from_url
    loaded = {}

    def local_url(url, *args, map_location=None, **kw):
        if url != VITL_URL:
            raise SystemExit(f"[wmreward_bon] 예상 밖 URL {url} (내려받지 않음)")
        sd = torch.load(local_ckpt, map_location="cpu", weights_only=False)
        loaded["sd"] = {k: dict(sd[k]) for k in ("encoder", "predictor")}
        return sd
    torch.hub.load_state_dict_from_url = local_url
    try:
        encoder, predictor = backbones.vjepa2_vit_large(pretrained=True)
    finally:
        torch.hub.load_state_dict_from_url = orig
    for name, mod in (("encoder", encoder), ("predictor", predictor)):   # 공식은 strict=False: 빠진 key 가 없는지 따로 확인
        ck = set(backbones._clean_backbone_key(dict(loaded["sd"][name])).keys())
        miss = sorted(set(mod.state_dict().keys()) - ck)
        if miss:
            raise SystemExit(f"[wmreward_bon] {name} 에 ckpt 에 없는 key {len(miss)} 개: {miss[:5]}")
    target_encoder = copy.deepcopy(encoder)                              # 공식 load_vjepa_models_torchhub 와 같음
    return [m.to(device).eval() for m in (encoder, target_encoder, predictor)]


def load_frames(path):
    """generator_i2v_multinode.py 의 load_video (decord, 전 frame, PIL RGB) 와 같음. diffusers 0.35 load_video 는 imageio 가 필요 (env vd 에 없음)."""
    from decord import VideoReader
    from PIL import Image
    vr = VideoReader(str(path))
    return [Image.fromarray(fr.asnumpy()) for fr in vr]


def frames_to_tensor(frames):
    """generator_i2v_multinode.py rejection 경로 그대로: [T,C,H,W] stack → [1,C,T,H,W] float → /127.5 − 1."""
    import numpy as np
    import torch
    t = torch.stack([torch.from_numpy(np.array(fr)).permute(2, 0, 1) for fr in frames])
    t = t.unsqueeze(0).float().permute(0, 2, 1, 3, 4)
    return (t / 127.5) - 1.0


def surprise(wm, models, video_tensor):
    import torch
    enc, tgt, pred = models
    with torch.no_grad():
        loss = wm.compute_vjepa_loss_sliding_window(
            video_tensor=video_tensor, encoder=enc, target_encoder=tgt, predictor=pred, img_size=SCORER["img_size"],
            window_size=SCORER["window_size"], loss_exp=SCORER["loss_exp"], masking_mode=SCORER["masking_mode"],
            context_frames=SCORER["context_frames"], mask_ratio=SCORER["mask_ratio"], spatial_pred_mask_scale=None,
            temporal_pred_mask_scale=None, aspect_ratio=None, npred=None, max_context_frames_ratio=None,
            is_vae_output=SCORER["is_vae_output"], seed=SCORER["seed"], stride=SCORER["stride"], mode=SCORER["mode"])
    return float(loss.item())


# ---------------------------------------------------------------- score
def read_jsonl(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                              # 끊긴 마지막 줄
            out[r["cand_video"]] = r
    return out


def trim_partial(path):
    """append 전에 개행 없이 끊긴 마지막 줄을 잘라 냄."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        data = f.read()
        if data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        f.seek(cut); f.truncate()


def sha256_full(path):
    """가중치 파일 전체 sha256 (이어 하기 조건; Codex r2: 앞뒤 1 MiB 지문은 같은 크기의 다른 가중치를 못 가름)."""
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def condition(local_ckpt, wm_root):
    return {"official": "facebookresearch/WMReward", "official_commit": git_head(wm_root), "vjepa2_commit": git_head(os.path.join(wm_root, "vjepa2")),
            "path": "generator_i2v_multinode.py rejection -> utils.compute_vjepa_loss_sliding_window", "model": "vjepa2_vit_large (hub builder)",
            "model_ckpt": os.path.relpath(local_ckpt, ROOT) if local_ckpt.startswith(ROOT) else local_ckpt, "model_sha256": sha256_full(local_ckpt),
            "target_encoder": "deepcopy(encoder)", "scorer": SCORER, "loader": "decord all frames RGB", "select": SELECT_RULE}


def cmd_score(a):
    if a.num_gpus > 1:
        return score_multi_gpu(a)
    import torch
    from utils_local.jepa_reward.wan import file_fp
    rows = list(csv.DictReader(open(a.cands)))
    cond = condition(a.vjepa_ckpt, a.wm_root)
    cp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "condition.json")
    olds = [x for x in [a.out] + glob.glob(f"{a.out[:-6]}.s*of*.jsonl") if read_jsonl(x)] if a.out.endswith(".jsonl") else ([a.out] if read_jsonl(a.out) else [])
    if not os.path.exists(cp) and olds:              # Codex r2 (+ H100 r1: shard 파일도): 조건 기록 없는 옛 점수는 재사용하지 않음
        raise SystemExit(f"[wmreward_bon] {olds[:2]} 에 점수가 있는데 {cp} 가 없음 → 조건을 모르는 점수와 섞지 않음 (옛 파일을 옮긴 뒤 다시)")
    if os.path.exists(cp):
        old = json.load(open(cp))
        if old != cond:
            raise SystemExit(f"[wmreward_bon] {cp} 의 scorer 조건이 다름: { {k: (old.get(k), v) for k, v in cond.items() if old.get(k) != v} } → 섞지 않음")
    missing = [r["cand_video"] for r in rows if not os.path.isfile(os.path.join(a.cand_root, r["cand_video"]))]
    if missing:
        raise SystemExit(f"[wmreward_bon] 후보 video 없음 {len(missing)} 개: {missing[:3]} (gen 단계를 먼저)")
    out_w = shard_out(a.out, a.shard_id, a.num_shards)  # shard 마다 따로 쓰고 (scores.s<i>of<n>.jsonl) merge 로 합침 (2026-11-27 H100 × 4)
    trim_partial(out_w)                              # 끊긴 마지막 줄을 먼저 잘라 낸 뒤 완료 목록을 읽음 (Codex r1)
    done = {**read_jsonl(a.out), **read_jsonl(out_w)} if out_w != a.out else read_jsonl(a.out)
    fps = {r["cand_video"]: file_fp(os.path.join(a.cand_root, r["cand_video"])) for r in rows}
    ok = lambda r: (r["cand_video"] in done and done[r["cand_video"]].get("video_fp") == fps[r["cand_video"]]
                    and isinstance(done[r["cand_video"]].get("surprise"), float) and math.isfinite(done[r["cand_video"]]["surprise"]))
    mine = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard_id]       # 고정 i % n 분할 (공용 shard_items 와 같은 규칙)
    todo = [r for r in mine if not ok(r)]
    print(f"[wmreward_bon] score (shard {a.shard_id}/{a.num_shards}): {len(mine) - len(todo)} done, {len(todo)} to do -> {out_w}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = f"{cp}.tmp.{os.getpid()}"                  # shard 가 동시에 써도 겹치지 않게 (내용은 같음)
    with open(tmp, "w") as f:
        json.dump(cond, f, indent=1)
    os.replace(tmp, cp)
    if not todo:
        return 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wm, backbones, shim = load_official(a.wm_root)
    wm.set_deterministic(SCORER["seed"])                      # generator_i2v_multinode.py main 과 같음
    t0 = time.time()
    models = build_models(backbones, a.vjepa_ckpt, dev)
    print(f"[wmreward_bon] ViT-L load {time.time() - t0:.1f} s on {dev} (timm shim {shim})", flush=True)
    bad = 0
    from tqdm import tqdm
    pbar = tqdm(total=len(todo), desc=f"wmreward score s{a.shard_id}/{a.num_shards}", unit="video", mininterval=30, file=sys.stdout)
    with open(out_w, "a") as f:
        for s in range(0, len(todo), a.batch_size):
            chunk = todo[s:s + a.batch_size]
            tensors = [frames_to_tensor(load_frames(os.path.join(a.cand_root, r["cand_video"]))) for r in chunk]
            for r, vt in zip(chunk, tensors):
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t1 = time.time()
                try:
                    v = surprise(wm, models, vt)
                except Exception as e:                       # 한 video 실패는 기록하고 계속 (끝에 exit 1)
                    print(f"[wmreward_bon] {r['cand_video']}: 실패 {e!r}", flush=True); bad += 1; pbar.update(1); continue
                if not math.isfinite(v):
                    print(f"[wmreward_bon] {r['cand_video']}: surprise 가 유한하지 않음 → 완료로 치지 않음", flush=True); bad += 1; pbar.update(1); continue
                peak = torch.cuda.max_memory_allocated() / (1 << 20) if torch.cuda.is_available() else 0
                rec = {"cand_video": r["cand_video"], "prompt_id": r["prompt_id"], "slot_seed": int(r["slot_seed"]), "cand_k": int(r["cand_k"]),
                       "cand_seed": int(r["cand_seed"]), "surprise": v, "similarity": 1.0 - v, "n_frames": int(vt.shape[2]),
                       "video_fp": fps[r["cand_video"]], "sec": round(time.time() - t1, 3), "peak_vram_mib": round(peak)}
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(f"[wmreward_bon] {r['cand_video']}  surprise {v:.6f}  {rec['sec']} s", flush=True)
                pbar.update(1)
    pbar.close()
    if bad:
        print(f"[wmreward_bon] 실패 {bad} 개 (같은 명령으로 다시)", flush=True)
        return 1
    print(f"[Done] score -> {out_w}", flush=True)
    return 0


def score_multi_gpu(a):
    """--num_gpus N (2026-11-27, 폐쇄망 H100 × 4): 처음 N 개 보이는 GPU 마다 이 명령을 --shard_id i --num_shards N 으로 하나씩 띄우고
    (GPU 마다 scorer 하나, --batch_size 는 GPU 하나당), 모두 끝나면 merge 로 N=1 과 같은 --out 을 씀. 점수는 영상별 (scorer 는 영상 하나씩).
    이어 하기: 각 shard 가 본 파일·자기 shard 파일의 완료를 건너뜀 → 같은 명령으로 다시 (N 을 바꿔도 본 파일에 합친 것은 재사용).
    신호를 받으면 모든 shard 에 TERM 을 보내고 기다린 뒤 130."""
    import signal
    vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if not vis:
        import torch
        vis = [str(i) for i in range(torch.cuda.device_count())]
    if len(vis) < a.num_gpus:
        raise SystemExit(f"[wmreward_bon] --num_gpus {a.num_gpus} > 보이는 GPU {len(vis)} 개 ({vis})")
    base = [sys.executable, "-m", "utils_local.physical_aware.wmreward_bon", "score", "--cands", a.cands, "--cand_root", a.cand_root, "--out", a.out,
            "--batch_size", str(a.batch_size), "--vjepa_ckpt", a.vjepa_ckpt, "--wm_root", a.wm_root, "--num_gpus", "1", "--num_shards", str(a.num_gpus)]
    procs = []
    def stop(signum, frame):
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            p.wait()
        raise SystemExit(130)
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    for i in range(a.num_gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=vis[i], SHARD_ID=str(i), NUM_SHARDS=str(a.num_gpus))
        print(f"[wmreward_bon] shard {i}/{a.num_gpus} → GPU {vis[i]}", flush=True)
        procs.append(subprocess.Popen(base + ["--shard_id", str(i)], env=env, stdin=subprocess.DEVNULL))
    rcs = [p.wait() for p in procs]
    if any(r < 0 or r in (130, 137, 143) for r in rcs):
        return 130
    if any(rcs):
        print(f"[wmreward_bon] shard 실패 rc={rcs} (같은 명령으로 이어서)", flush=True)
        return next(r for r in rcs if r)
    return cmd_merge(argparse.Namespace(cands=a.cands, cand_root=a.cand_root, out=a.out, num_shards=a.num_gpus))


def shard_out(out, shard_id, num_shards):
    if num_shards == 1:
        return out
    if not out.endswith(".jsonl"):
        raise SystemExit(f"[wmreward_bon] --out 은 .jsonl: {out}")
    return f"{out[:-6]}.s{shard_id}of{num_shards}.jsonl"


def cmd_merge(a):
    """shard 점수 (scores.s<i>of<n>.jsonl) 를 --out 에 합침 (tmp → rename). 후보마다 유효한 마지막 기록 (본 파일 → shard 0..n−1 순).
    --cands 의 모든 후보에 지금 영상 지문과 같은 유한 점수가 있어야 씀 (빠지면 exit 3: score 를 같은 명령으로 이어서)."""
    from utils_local.jepa_reward.wan import file_fp
    rows = list(csv.DictReader(open(a.cands)))
    cp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "condition.json")
    if not os.path.exists(cp):
        raise SystemExit(f"[wmreward_bon] merge: {cp} 없음 → 조건을 모르는 점수는 합치지 않음")
    fps = {r["cand_video"]: file_fp(os.path.join(a.cand_root, r["cand_video"])) for r in rows}
    parts = [a.out] + [shard_out(a.out, i, a.num_shards) for i in range(a.num_shards)]
    merged = {}
    for p in parts:                                  # 지금 영상 지문과 같은 유한 점수만 (옛 영상·순서가 바뀐 shard 의 기록은 버림; Codex H100 r1)
        for k, r in read_jsonl(p).items():
            if k in fps and r.get("video_fp") == fps[k] and isinstance(r.get("surprise"), float) and math.isfinite(r["surprise"]):
                merged[k] = r
    miss = [r["cand_video"] for r in rows if r["cand_video"] not in merged]
    if miss:
        print(f"[wmreward_bon] merge: 점수가 없거나 영상과 다른 후보 {len(miss)} 개 (예 {miss[:3]}) → score 를 같은 명령으로 이어서", flush=True)
        return 3
    tmp = f"{a.out}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(merged[r["cand_video"]]) + "\n")
    os.replace(tmp, a.out)
    print(f"[wmreward_bon] merge: {len(rows)} 후보 ← {len(parts)} 파일 → {a.out}", flush=True)
    return 0


# ---------------------------------------------------------------- select
def choose(cands):
    """cands: [(k, surprise)] (k 오름차순) → 고른 k. 공식 np.argmin 과 같음 (같은 값이면 앞)."""
    import numpy as np
    ks = [k for k, _ in cands]
    return ks[int(np.argmin([v for _, v in cands]))]


def copy_if_diff(src, dst, replace=False):
    """dst 가 없으면 복사. 있고 내용이 다르면 (선택이 바뀜: 후보를 다시 만들었거나 점수가 바뀜) replace 일 때만 덮어씀 — 아니면 멈춤:
    VideoPhy·VJS (measure 는 이름으로 이어 함) 의 옛 결과가 새 video 와 섞이지 않게 (Codex r1)."""
    import filecmp
    if os.path.exists(dst) and filecmp.cmp(src, dst, shallow=False):
        return False
    if os.path.exists(dst) and not replace:
        raise SystemExit(f"[wmreward_bon] {dst} 가 이번 선택과 다른 video 임 → 이 arm 의 옛 평가 (eval/<arm>, record/<arm>/{{videophy,vjs}}) 를 옮긴 뒤 --replace 로")
    shutil.copy2(src, dst + ".tmp"); os.replace(dst + ".tmp", dst)
    return True


def cmd_select(a):
    from utils_local.jepa_reward.wan import file_fp
    if not a.selection.endswith(".csv"):
        raise SystemExit(f"[wmreward_bon] --selection 은 .csv: {a.selection}")
    sj = a.selection[:-4] + ".json"
    rows = list(csv.DictReader(open(a.cands)))
    sc = read_jsonl(a.scores)
    n_cand = len({int(r["cand_k"]) for r in rows})
    confs = {}
    for k in sorted({int(r["cand_k"]) for r in rows}):
        p = os.path.join(a.cand_root, f"c{k}", "gen_conf.json")
        if not os.path.exists(p):
            raise SystemExit(f"[wmreward_bon] {p} 없음 (gen 단계)")
        c = json.load(open(p)); c.pop("legacy_adopted", None); confs[k] = c
    if any(c != confs[0] for c in confs.values()):
        raise SystemExit(f"[wmreward_bon] 후보 폴더 사이 생성 조건이 다름: {confs}")
    if confs[0].get("lora_sha") is not None:
        raise SystemExit("[wmreward_bon] 후보가 LoRA 로 만들어짐 (WMReward baseline 은 바탕 모델 그대로여야 함)")
    slots = {}
    for r in rows:
        slots.setdefault((r["prompt_id"], int(r["slot_seed"])), []).append(r)
    for key, rs in slots.items():                     # slot 마다 후보 k = 0..N−1 이 빠짐·겹침 없이 (Codex r1)
        ks = sorted(int(r["cand_k"]) for r in rs)
        if ks != list(range(int(n_cand))):
            raise SystemExit(f"[wmreward_bon] slot {key} 의 후보 {ks} 가 0..{n_cand - 1} 이 아님 (candidates.csv 확인)")
    sel, lst, caps, n_copy = [], [], [], 0
    for d in ("videos",):
        os.makedirs(os.path.join(a.gen_out, d), exist_ok=True)
    os.makedirs(a.results, exist_ok=True)
    for (pid, s), rs in sorted(slots.items()):
        rs = sorted(rs, key=lambda r: int(r["cand_k"]))
        vals = []
        for r in rs:
            x = sc.get(r["cand_video"])
            fp = file_fp(os.path.join(a.cand_root, r["cand_video"]))
            if x is None or x.get("video_fp") != fp or not math.isfinite(float(x.get("surprise", float("nan")))):
                raise SystemExit(f"[wmreward_bon] {r['cand_video']} 의 점수가 없거나 video 와 다름 (score 단계)")
            vals.append((int(r["cand_k"]), float(x["surprise"])))
        k = choose(vals)
        ch = rs[[int(r["cand_k"]) for r in rs].index(k)]
        name = f"{pid}_s{s}.mp4"                                    # slot seed 이름 = 다른 arm 과 같은 짝 키
        src = os.path.join(a.cand_root, ch["cand_video"])
        n_copy += copy_if_diff(src, os.path.join(a.gen_out, "videos", name), a.replace)
        n_copy += copy_if_diff(src, os.path.join(a.results, name), a.replace)
        row = {"prompt_id": pid, "slot_seed": s, "video": name, "chosen_k": k, "chosen_seed": ch["cand_seed"],
               "chosen_video": ch["cand_video"], "chosen_surprise": dict(vals)[k], "c0_surprise": dict(vals).get(0),
               "n_cand": len(vals)}
        for kk, v in vals:
            row[f"surprise_c{kk}"] = v; row[f"seed_c{kk}"] = int(rs[kk]["cand_seed"]) if kk < len(rs) else ""
        sel.append(row)
        lst.append({"video": f"videos/{name}", "prompt_id": pid, "seed": s, "prompt": ch["prompt"]})
        caps.append({"video": name, "caption": ch["prompt"]})
    kcols = [f"{p}_c{k}" for k in range(n_cand) for p in ("seed", "surprise")]
    write_csv(a.selection, sel, ["prompt_id", "slot_seed", "video", "chosen_k", "chosen_seed", "chosen_video", "chosen_surprise", "c0_surprise",
                                 "n_cand"] + kcols)
    write_csv(os.path.join(a.gen_out, "list.csv"), lst, ["video", "prompt_id", "seed", "prompt"])
    write_csv(a.captions, caps, ["video", "caption"])
    gp = os.path.join(a.gen_out, "gen_conf.json")                  # b9_table 의 arm 사이 생성 조건 확인용 (후보와 같은 조건)
    with open(gp + ".tmp", "w") as f:
        json.dump(confs[0], f, indent=1)
    os.replace(gp + ".tmp", gp)
    summ = {"n_slots": len(sel), "n_cand": n_cand, "chosen_k_counts": {str(k): sum(1 for r in sel if r["chosen_k"] == k) for k in range(n_cand)},
            "mean_chosen_surprise": sum(r["chosen_surprise"] for r in sel) / len(sel),
            "mean_c0_surprise": sum(r["c0_surprise"] for r in sel) / len(sel), "select": SELECT_RULE}
    if a.ref_gen:
        summ["c0_vs_ref"] = compare_ref(a.cand_root, rows, a.ref_gen)
    with open(sj + ".tmp", "w") as f:
        json.dump(summ, f, indent=1)
    os.replace(sj + ".tmp", sj)
    print(f"[wmreward_bon] select {len(sel)} slot, 고른 후보 분포 {summ['chosen_k_counts']}, surprise 평균 고른 {summ['mean_chosen_surprise']:.6f} "
          f"vs 후보 0 {summ['mean_c0_surprise']:.6f}, 새로/고쳐 복사 {n_copy} -> {a.gen_out}, {a.results}", flush=True)
    if a.ref_gen:
        print(f"[wmreward_bon] 후보 0 vs {a.ref_gen}: {summ['c0_vs_ref']}", flush=True)
    return 0


def compare_ref(cand_root, rows, ref_gen):
    """후보 0 (slot seed) 과 기준 arm (baseline: 같은 바탕 모델·seed) 의 latent 가 같은지 (재현 확인; 판정에 쓰지 않음)."""
    import torch
    out = {"n": 0, "n_equal": 0, "max_abs_diff": 0.0, "missing": 0}
    for r in rows:
        if int(r["cand_k"]) != 0:
            continue
        stem = os.path.splitext(os.path.basename(r["cand_video"]))[0]
        a, b = os.path.join(cand_root, "c0", "latents", f"{stem}.pt"), os.path.join(ref_gen, "latents", f"{stem}.pt")
        if not (os.path.exists(a) and os.path.exists(b)):
            out["missing"] += 1; continue
        x, y = torch.load(a, map_location="cpu", weights_only=True).float(), torch.load(b, map_location="cpu", weights_only=True).float()
        out["n"] += 1; d = float((x - y).abs().max()) if x.shape == y.shape else float("inf")
        out["n_equal"] += int(d == 0.0); out["max_abs_diff"] = max(out["max_abs_diff"], d)
    return out


def cmd_check(a):
    """완료 확인 (판정 '예' 의 조건): slot 마다 VideoPhy (+ VideoPhy-2) sa·pc, 정확 VJS, b5 지표 (요청 key) 가 유한. 빠진 것을 출력하고 exit 1."""
    lst = list(csv.DictReader(open(os.path.join(a.gen, "list.csv"))))
    names = {os.path.basename(r["video"]) for r in lst}
    miss = {}

    def fin(x):
        try:
            return math.isfinite(float(x))
        except (TypeError, ValueError):
            return False
    for f in [x for x in a.videophy.split(",") if x]:
        ok = {os.path.basename(r["video"]) for r in csv.DictReader(open(f)) if fin(r.get("sa")) and fin(r.get("pc"))} if os.path.exists(f) else set()
        miss[os.path.basename(f)] = sorted(names - ok)
    def last(path):                                  # video 별 마지막 기록 (b9_table·b5 read_done 과 같게; Codex r2)
        out = {}
        if path and os.path.exists(path):
            for line in open(path):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "id" in r:
                    out[os.path.basename(r["id"])] = r
        return out
    if a.vjs:
        miss["vjs"] = sorted(n for n in names if not fin(last(a.vjs).get(n, {}).get("score")))
    if a.metrics:
        keys = [k for k in a.metric_keys.split(",") if k]
        lm = last(a.metrics)
        miss["metrics"] = sorted(n for n in names if not all(fin(lm.get(n, {}).get(k)) for k in keys))
    bad = {k: v for k, v in miss.items() if v}
    print(f"[wmreward_bon] check {len(names)} video: " + ("모두 완료" if not bad else f"빠짐 { {k: (len(v), v[:3]) for k, v in bad.items()} }"))
    return 1 if bad else 0


def cmd_check_base(a):
    """B9 baseline 생성이 이 평가 틀과 같은지 (같은 prompt·seed 의 slot 이 모두 있고, 생성 조건이 같고, LoRA 없음). 확인할 수 없으면 멈춤 (Codex layout r2)."""
    lp, cp = os.path.join(a.gen, "list.csv"), os.path.join(a.gen, "gen_conf.json")
    for f in (lp, cp):
        if not os.path.isfile(f):
            raise SystemExit(f"[wmreward_bon] B9 baseline 을 확인할 수 없음: {f} 없음 (먼저 같은 설정으로 run_B9.sh)")
    c = json.load(open(cp))
    want = {"H": a.H, "W": a.W, "T": a.T, "nfe": a.nfe}
    bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
    if bad:
        raise SystemExit(f"[wmreward_bon] {cp} 의 생성 조건이 평가 틀과 다름 (있는 값, 평가 틀): {bad}")
    if c.get("lora_sha") is not None:
        raise SystemExit(f"[wmreward_bon] {cp}: baseline 이 LoRA 로 만들어짐")
    have = {r["video"]: r for r in csv.DictReader(open(lp))}
    rows = plan_rows(read_prompts(a.prompts, a.limit_prompts), a.n_seeds, a.seed0, 1, 1)
    miss, diff = [], []
    for r in rows:
        v = f"videos/{r['prompt_id']}_s{r['slot_seed']}.mp4"
        h = have.get(v)
        if h is None or not os.path.isfile(os.path.join(a.gen, v)):
            miss.append(v)
        elif h["prompt_id"] != r["prompt_id"] or int(h["seed"]) != r["slot_seed"] or h["prompt"] != r["prompt"]:
            diff.append(v)
    if miss or diff:
        raise SystemExit(f"[wmreward_bon] {a.gen}: 평가 틀의 slot {len(rows)} 개 중 없음 {len(miss)} (예 {miss[:3]}), prompt·seed 다름 {len(diff)} (예 {diff[:3]})")
    print(f"[wmreward_bon] B9 baseline 확인: slot {len(rows)} 개, {a.H}×{a.W}×{a.T} nfe {a.nfe}, LoRA 없음", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--prompts", required=True); p.add_argument("--limit_prompts", type=int, default=0)
    p.add_argument("--n_seeds", type=int, required=True); p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--n_cand", type=int, default=4); p.add_argument("--seed_stride", type=int, default=1000); p.add_argument("--out", required=True)
    p = sp.add_parser("score")
    p.add_argument("--cands", required=True); p.add_argument("--cand_root", required=True); p.add_argument("--out", required=True)
    p.add_argument("--batch_size", type=int, default=4, help="한 번에 decode 하는 video 수 (scorer 는 video 하나씩)")
    p.add_argument("--vjepa_ckpt", default=VITL_LOCAL); p.add_argument("--wm_root", default=WM_ROOT)
    p.add_argument("--shard_id", type=int, default=int(os.environ.get("SHARD_ID", 0)), help="후보 i 중 i %% num_shards == shard_id 만 (기본 env SHARD_ID)")
    p.add_argument("--num_shards", type=int, default=int(os.environ.get("NUM_SHARDS", 1)), help="1 = 나누지 않음 (기본 env NUM_SHARDS)")
    p.add_argument("--num_gpus", type=int, default=1, help="N > 1: 처음 N 개 보이는 GPU 마다 shard 하나 (batch_size 는 GPU 하나당) 뒤 merge")
    p = sp.add_parser("merge")
    p.add_argument("--cands", required=True); p.add_argument("--cand_root", required=True); p.add_argument("--out", required=True)
    p.add_argument("--num_shards", type=int, required=True)
    p = sp.add_parser("select")
    p.add_argument("--cands", required=True); p.add_argument("--cand_root", required=True); p.add_argument("--scores", required=True)
    p.add_argument("--gen_out", required=True); p.add_argument("--results", required=True); p.add_argument("--captions", required=True)
    p.add_argument("--selection", required=True); p.add_argument("--ref_gen", default="")
    p.add_argument("--replace", type=int, default=0, help="1 = 이미 있는 선택 video 가 다르면 덮어씀 (옛 평가를 옮긴 뒤에만)")
    p = sp.add_parser("check")
    p.add_argument("--gen", required=True); p.add_argument("--videophy", default="", help="per_video csv 쉼표 목록")
    p.add_argument("--vjs", default=""); p.add_argument("--metrics", default=""); p.add_argument("--metric_keys", default="lpmc_trans,pgml_trans,valid_frac,u_mag,clip_temp,clip_text")
    p = sp.add_parser("check_base")
    p.add_argument("--gen", required=True); p.add_argument("--prompts", required=True); p.add_argument("--limit_prompts", type=int, default=0)
    p.add_argument("--n_seeds", type=int, required=True); p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--H", type=int, required=True); p.add_argument("--W", type=int, required=True); p.add_argument("--T", type=int, required=True); p.add_argument("--nfe", type=int, required=True)
    a = ap.parse_args(argv)
    if getattr(a, "batch_size", 1) < 1:
        raise SystemExit("--batch_size 는 1 이상")
    if hasattr(a, "num_shards") and (a.num_shards < 1 or not 0 <= getattr(a, "shard_id", 0) < a.num_shards):
        raise SystemExit("--num_shards ≥ 1, 0 ≤ --shard_id < --num_shards")
    if getattr(a, "num_gpus", 1) < 1 or (getattr(a, "num_gpus", 1) > 1 and getattr(a, "num_shards", 1) != 1):
        raise SystemExit("--num_gpus ≥ 1, --num_gpus > 1 이면 --num_shards 는 주지 않음 (스스로 나눔)")
    return {"plan": cmd_plan, "score": cmd_score, "select": cmd_select, "check": cmd_check, "check_base": cmd_check_base, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
