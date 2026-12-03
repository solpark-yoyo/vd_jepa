"""PGML 논문 Table 6 지표 (EvalCrafter: VQA_A · VQA_T · IS · SD-Score · Visual Quality) 를 영상 폴더 하나에 잰다 (2026-11-29).

  python -m utils_local.physbench.evalcrafter_t6 --videos <mp4 폴더> --captions <csv: video, caption> --eval_dir <eval> --record_dir <record> \
      [--metrics vqa,is,sd] [--sd_cache <SDXL 이미지 폴더 (arm 끼리 같이 씀)>] [--device cuda]

공식 code: EvalCrafter (github evalcrafter/EvalCrafter @ 1275bda) = baselines/EvalCrafter (common.baselines.baseline_dir). 원본은 고치지 않고 모듈을 import 해서
같은 계산을 영상 하나씩 함 (공식 script 는 cwd 상대 경로·폴더 전체 단위라 resume 이 없음). 가중치 = ckpt/original_ckpt/evaluator/evalcrafter/
  {DOVER/DOVER.pth, DOVER/convnext_tiny_1k_224_ema.pth, inception/pt_inception-2015-12-05-6726825d.pth, stable-diffusion-xl-base-1.0 (fp16 파일)},
  CLIP = ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32 (EvalCrafter checkpoints/clip-vit-base-patch32 와 같은 파일).
  VQA_A·VQA_T  metrics/DOVER/evaluate_a_set_of_videos.py: dover.yml 의 val-l1080p sample 설정 · DOVER 모델 · fuse_results (prompt700 평균·표준편차로 정규화
               뒤 sigmoid) × 100. 영상 평균.
  IS           metrics/is.py: 영상의 모든 frame (decord, [0,1]) → pytorch_gan_metrics get_inception_feature (1008 probs) → 모든 영상 frame 을
               이어 붙여 calculate_inception_score (splits 10). 이어 붙이는 순서는 파일 이름 순 (공식은 os.listdir 순 = 정해지지 않음).
  SD-Score     metrics/Scores_with_CLIP/Scores_with_CLIP.py calculate_sd_score: prompt 마다 SDXL 512×512 20 step 이미지 5 장 → 224 resize →
               CLIP ViT-B/32 image feature (정규화 없는 0–255 frame, 공식 그대로) 의 frame×이미지 cosine 평균. × 100 으로 적음 (논문 표 단위).
               공식은 SDXL 에 seed 를 주지 않음 → 여기서는 Generator(sd_seed·1000 + i) 로 고정 (arm 끼리 같은 이미지; --sd_cache 에 prompt sha 로 저장).
  Visual Quality  eval_from_metrics.py 의 quality = 100·(5·[0.03004555, 0.02887537, −0.01382558]·[VQA_A, VQA_T, IS]/100 + 5·0.08707462696457707).
출력: <record_dir>/evalcrafter_per_video.jsonl (영상마다 한 줄: video, sha256, aesthetic, technical, sd_score — 끝난 영상은 건너뜀),
      <record_dir>/is_probs/<video>.npy, <eval_dir>/evalcrafter_t6.json (VQA_A, VQA_T, IS, IS_std, SD_Score, Vis_Qual, n).
영상 내용 (sha256) 이 바뀌면 그 영상의 옛 값·probs 를 버리고 다시 잼."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

from utils_local.common.baselines import baseline_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVC = os.path.join(ROOT, "ckpt", "original_ckpt", "evaluator", "evalcrafter")
CLIP_DEFAULT = os.path.join(ROOT, "ckpt", "original_ckpt", "evaluator", "phyeval", "pgml", "clip-vit-base-patch32")
Q_W, Q_B = np.array([0.03004555, 0.02887537, -0.01382558]) * 5, 0.08707462696457707 * 5


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def read_jsonl(p):
    out = {}
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            try:
                j = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[j["video"]] = j
    return out


def append_jsonl(p, row):
    if os.path.exists(p) and os.path.getsize(p):
        with open(p, "rb") as f:
            f.seek(-1, 2)
            nl = f.read(1) == b"\n"
        if not nl:
            with open(p, "a") as f:
                f.write("\n")
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush(); os.fsync(f.fileno())


def fuse_results(results):
    """metrics/DOVER/evaluate_a_set_of_videos.py:fuse_results 그대로 (그 script 는 import 하면 ipdb 를 요구해 복사)."""
    t, a = (results[1] + 0.0758) / 0.0129, (results[0] - 0.1253) / 0.0318
    x = t * 0.6104 + a * 0.3896
    return {"aesthetic": 1 / (1 + np.exp(-a)), "technical": 1 / (1 + np.exp(-t)), "overall": 1 / (1 + np.exp(-x))}


def vqa_model(ec, dev):
    sys.path.insert(0, os.path.join(ec, "metrics", "DOVER"))
    import yaml
    from dover.models import DOVER
    from dover.models import conv_backbone as CB
    CB.model_urls["convnext_tiny_1k"] = os.path.join(EVC, "DOVER", "convnext_tiny_1k_224_ema.pth")   # 공식은 cwd 상대 경로
    opt = yaml.safe_load(open(os.path.join(ec, "metrics", "DOVER", "dover.yml")))
    m = DOVER(**opt["model"]["args"]).to(dev).eval()
    m.load_state_dict(torch.load(os.path.join(EVC, "DOVER", "DOVER.pth"), map_location=dev))
    return m, opt


def vqa_scores(model, opt, paths, dev, seeds=None):
    """공식 evaluate_a_set_of_videos.py 의 반복 그대로 (batch 1). → {path: (aesthetic×100, technical×100)}"""
    from dover.datasets import ViewDecompositionDataset
    dopt = dict(opt["data"]["val-l1080p"]["args"])
    dopt["anno_file"] = [dict(filename=p, label=-1) for p in paths]
    dopt["data_prefix"] = ""
    ds = ViewDecompositionDataset(dopt)
    out = {}
    for i in range(len(ds)):
        if seeds is not None:                                         # DOVER frame 표본·crop 의 무작위를 영상마다 고정 (Codex r1)
            np.random.seed(seeds[i]); torch.manual_seed(seeds[i])
            import random as _r; _r.seed(seeds[i])
        data = ds[i]
        if len(data.keys()) == 1:
            out[paths[i]] = None; continue
        video = {}
        for key in ("aesthetic", "technical"):
            v = data[key].unsqueeze(0).to(dev)
            b, c, t, h, w = v.shape
            nc = data["num_clips"][key]
            video[key] = v.reshape(b, c, nc, t // nc, h, w).permute(0, 2, 1, 3, 4, 5).reshape(b * nc, c, t // nc, h, w)
        with torch.no_grad():
            res = [float(np.mean(l.cpu().numpy())) for l in model(video, reduce_scores=False)]
        r = fuse_results(res)
        va, vt = float(r["aesthetic"]) * 100, float(r["technical"]) * 100
        out[paths[i]] = (va, vt) if math.isfinite(va) and math.isfinite(vt) else None
    return out


def inception_probs(paths, dev, rec):
    from pytorch_gan_metrics import inception as INC
    from pytorch_gan_metrics.core import get_inception_feature
    from decord import VideoReader, cpu
    orig = INC.fid_inception_v3

    def patched():                                                  # 공식은 '../checkpoints/pt_inception…' (cwd 상대) 를 읽음
        cwd = os.getcwd()
        d = os.path.join(rec, "_is_cwd", "x"); os.makedirs(d, exist_ok=True)
        os.makedirs(os.path.join(rec, "_is_cwd", "checkpoints"), exist_ok=True)
        tgt = os.path.join(rec, "_is_cwd", "checkpoints", "pt_inception-2015-12-05-6726825d.pth")
        src = os.path.join(EVC, "inception", "pt_inception-2015-12-05-6726825d.pth")
        if not os.path.exists(tgt) or os.path.getsize(tgt) != os.path.getsize(src):
            import shutil
            shutil.copyfile(src, tgt + ".tmp"); os.replace(tgt + ".tmp", tgt)
        os.chdir(d)
        try:
            return orig()
        finally:
            os.chdir(cwd)
    INC.fid_inception_v3 = patched
    out = {}
    for p in paths:
        vr = VideoReader(p, ctx=cpu(0))
        bt = vr.get_batch(list(range(len(vr))))                           # DOVER 가 decord bridge 를 torch 로 바꿔 두면 Tensor, 아니면 NDArray (2026-12-02 실행 중 확인)
        bt = bt if torch.is_tensor(bt) else torch.from_numpy(bt.asnumpy())
        fr = bt.float().permute(0, 3, 1, 2).contiguous() / 255.
        _, probs = get_inception_feature(fr, dims=[2048, 1008], use_torch=True, device=torch.device(dev))
        out[p] = probs.float().cpu().numpy()
    INC.fid_inception_v3 = orig
    return out


def sd_scores(items, dev, cache, seed, clip_path):
    """items: [(path, caption)] → {path: sd_score (0–1)}. 공식 calculate_sd_score 와 같은 계산 (SDXL 이미지 seed 만 고정)."""
    import cv2
    from diffusers import StableDiffusionXLPipeline
    from PIL import Image
    from torchvision import transforms
    from torchvision.utils import save_image
    from utils_local.physical_aware.b5_metrics import load_clip       # 같은 EvalCrafter CLIP 을 torch<2.6 에서 읽는 기존 함수 (.bin → strict)
    clip = load_clip(clip_path, dev)[0].to(dev).eval()
    to_tensor, resize = transforms.ToTensor(), transforms.Resize([224, 224])
    pipe = None
    out = {}
    for p, text in items:
        key = hashlib.sha256(text.encode()).hexdigest()[:16]
        imgs = []
        for i in range(5):
            ip = os.path.join(cache, f"{key}_s{seed}_{i}.png")
            os.makedirs(cache, exist_ok=True)
            with open(ip + ".lock", "w") as lk:                       # GPU 여러 장이 같은 cache 를 쓸 때 같은 이미지를 동시에 만들지 않게 (2026-12-01 실행 중 충돌)
                fcntl.flock(lk, fcntl.LOCK_EX)
                ok_img = False
                if os.path.exists(ip):
                    try:
                        with Image.open(ip) as im_:
                            im_.verify()                              # PNG chunk CRC·IEND (Codex r2)
                        with Image.open(ip) as im_:
                            im_.convert("RGB").load()                 # 끝까지 디코딩 (verify 는 압축 data 를 안 봄; Codex r1)
                        ok_img = True
                    except Exception:
                        os.remove(ip)                                 # 깨진 cache (예전 충돌로 생긴 것) → 다시 만듦
                if not ok_img:
                    if pipe is None:
                        pipe = StableDiffusionXLPipeline.from_pretrained(os.path.join(EVC, "stable-diffusion-xl-base-1.0"), torch_dtype=torch.float16,
                                                                         variant="fp16").to(dev)
                    g = torch.Generator(device=dev).manual_seed(seed * 1000 + i)
                    im = pipe(text, height=512, width=512, num_inference_steps=20, generator=g).images[0]
                    t_ = resize(to_tensor(im))
                    tmp = f"{ip}.{os.getpid()}.tmp.png"
                    save_image(t_, tmp); os.replace(tmp, ip)
                imgs.append(resize(to_tensor(Image.open(ip).convert("RGB"))).unsqueeze(0))   # PNG 에서 읽음 → arm 순서와 무관 (Codex r2)
        cap = cv2.VideoCapture(p); frames = []
        while cap.isOpened():
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()
        tf = [resize(torch.from_numpy(f).permute(2, 0, 1).float()) for f in frames]
        with torch.no_grad():
            ff = torch.cat([clip.get_image_features(f.unsqueeze(0).to(dev)) for f in tf], 0)
            sf = torch.cat([clip.get_image_features(x.to(dev)) for x in imgs], 0)
        ff = ff / ff.norm(p=2, dim=-1, keepdim=True); sf = sf / sf.norm(p=2, dim=-1, keepdim=True)
        v = float((ff @ sf.T).mean())
        out[p] = v if math.isfinite(v) else None
    if pipe is not None:
        del pipe; torch.cuda.empty_cache()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--captions", required=True, help="csv: video (파일 이름), caption")
    ap.add_argument("--eval_dir", required=True); ap.add_argument("--record_dir", required=True)
    ap.add_argument("--metrics", default="vqa,is,sd"); ap.add_argument("--sd_cache", default=""); ap.add_argument("--sd_seed", type=int, default=0)
    ap.add_argument("--clip_model", default=CLIP_DEFAULT); ap.add_argument("--device", default="cuda"); ap.add_argument("--is_splits", type=int, default=10)
    a = ap.parse_args(argv)
    mets = [m for m in a.metrics.split(",") if m]
    if any(m not in ("vqa", "is", "sd") for m in mets):
        raise SystemExit(f"[evalcrafter_t6] --metrics 는 vqa,is,sd 중: {a.metrics}")
    ec = baseline_dir("EvalCrafter")
    if not os.path.isdir(os.path.join(ec, "metrics")):
        raise SystemExit(f"[evalcrafter_t6] EvalCrafter 공식 code 없음: {ec}")
    if os.path.isdir(os.path.join(ec, "_pylib")):                     # 공식 code 가 요구하는 작은 package (scikit-video, timm; pip --target, env vd 는 그대로)
        sys.path.append(os.path.join(ec, "_pylib"))
    sys.path.insert(0, os.path.join(ec, "metrics"))                   # 공식 사본 pytorch_gan_metrics (Codex r1: 다른 설치본이 아니게)
    import pytorch_gan_metrics as _pgm
    if not os.path.abspath(_pgm.__file__).startswith(os.path.join(ec, "metrics")):
        raise SystemExit(f"[evalcrafter_t6] pytorch_gan_metrics 가 공식 사본이 아님: {_pgm.__file__}")
    caps = {r["video"]: r["caption"] for r in csv.DictReader(open(a.captions, newline="", encoding="utf-8"))}
    vids = sorted(caps)
    bad_name = [v for v in vids if os.path.basename(v) != v or v in (".", "..") or not v.endswith(".mp4")]
    if bad_name:
        raise SystemExit(f"[evalcrafter_t6] captions 의 video 는 파일 이름 (.mp4) 하나: {bad_name[:3]}")
    paths = {v: os.path.join(a.videos, v) for v in vids}
    miss = [v for v in vids if not os.path.exists(paths[v])]
    if miss:
        raise SystemExit(f"[evalcrafter_t6] 영상 없음 {len(miss)} 개 (예 {miss[:3]})")
    wd = os.path.realpath(os.path.join(ROOT, "workdir"))
    for d in (a.eval_dir, a.record_dir, a.sd_cache or a.record_dir):  # 출력은 ROOT/workdir 안만 (Codex r2)
        if not os.path.realpath(d).startswith(wd + os.sep):
            raise SystemExit(f"[evalcrafter_t6] 출력 자리는 {wd} 안이어야 함: {d}")
    os.makedirs(a.record_dir, exist_ok=True); os.makedirs(a.eval_dir, exist_ok=True)
    jl = os.path.join(a.record_dir, "evalcrafter_per_video.jsonl")
    shas = {v: file_sha(paths[v]) for v in vids}
    done = {v: j for v, j in read_jsonl(jl).items() if j.get("sha256") == shas.get(v)}
    code_sha = file_sha(os.path.abspath(__file__))                    # 지표별 설정 지문 = 이 code + 가중치 크기 + 설정 (Codex r1·r2)
    wsz = lambda *ps: [os.path.getsize(q) if os.path.exists(q) else None for q in ps]
    keys = {"aesthetic": hashlib.sha256(json.dumps([code_sha, wsz(os.path.join(EVC, "DOVER", "DOVER.pth"), os.path.join(EVC, "DOVER", "convnext_tiny_1k_224_ema.pth"))]).encode()).hexdigest()[:16]
            if "vqa" in mets else None, "sd_score": None}
    sd_w = wsz(os.path.join(a.clip_model, "pytorch_model.bin"), os.path.join(EVC, "stable-diffusion-xl-base-1.0", "unet", "diffusion_pytorch_model.fp16.safetensors"))

    def sd_key(v):
        return hashlib.sha256(json.dumps([caps[v], a.sd_seed, os.path.abspath(a.clip_model), sd_w, code_sha, "sdxl-base-1.0 fp16 512 20"]).encode()).hexdigest()[:16]

    def fin(x):
        return isinstance(x, (int, float)) and math.isfinite(x)

    def need(k):
        out = []
        for v in vids:
            j = done.get(v) or {}
            key = sd_key(v) if k == "sd_score" else keys[k]
            if not (fin(j.get(k)) and j.get(k + "_key") == key):
                out.append(v)
        return out
    sd_cache = a.sd_cache or os.path.join(a.record_dir, "sdxl_imgs")
    todo_vqa = need("aesthetic") if "vqa" in mets else []
    todo_sd = need("sd_score") if "sd" in mets else []
    upd = {}
    if todo_vqa:
        m, opt = vqa_model(ec, a.device)
        for k in range(0, len(todo_vqa), 1):                                  # 영상마다 바로 기록 (Codex r2)
            part = todo_vqa[k:k + 1]
            r = vqa_scores(m, opt, [paths[v] for v in part], a.device, seeds=[int(shas[v][:8], 16) for v in part])
            for v in part:
                if r[paths[v]] is not None:
                    row = dict(done.get(v) or {"video": v}, sha256=shas[v], aesthetic=r[paths[v]][0], technical=r[paths[v]][1], aesthetic_key=keys["aesthetic"])
                    done[v] = row; append_jsonl(jl, row)
        del m; torch.cuda.empty_cache()
    if todo_sd:
        for k in range(0, len(todo_sd), 1):
            part = todo_sd[k:k + 1]
            r = sd_scores([(paths[v], caps[v]) for v in part], a.device, sd_cache, a.sd_seed, a.clip_model)
            for v in part:
                if r[paths[v]] is None:
                    continue
                row = dict(done.get(v) or {"video": v}, sha256=shas[v], sd_score=r[paths[v]], sd_score_key=sd_key(v))
                done[v] = row; append_jsonl(jl, row)
    probs = []
    if "is" in mets:
        pd = os.path.join(a.record_dir, "is_probs"); os.makedirs(pd, exist_ok=True)
        todo = [v for v in vids if not os.path.exists(os.path.join(pd, f"{v}.{shas[v]}.npy"))]
        for k in range(0, len(todo), 1):
            part = todo[k:k + 1]
            r = inception_probs([paths[v] for v in part], a.device, a.record_dir)
            for v in part:
                np.save(os.path.join(pd, f"{v}.{shas[v]}.tmp.npy"), r[paths[v]])
                os.replace(os.path.join(pd, f"{v}.{shas[v]}.tmp.npy"), os.path.join(pd, f"{v}.{shas[v]}.npy"))
        probs = [np.load(os.path.join(pd, f"{v}.{shas[v]}.npy")) for v in vids]
        if any(not np.isfinite(x).all() for x in probs):
            raise SystemExit("[evalcrafter_t6] inception probs 에 NaN·inf")
    res = {"n": len(vids), "videos": {v: shas[v] for v in vids}, "metrics": mets, "official": "EvalCrafter @ 1275bda (baselines/EvalCrafter)", "sd_seed": a.sd_seed,
           "note": "IS 는 파일 이름 순서로 frame 을 이어 splits 10; SD 이미지는 seed 고정 (공식은 seed 없음)"}
    bad = []
    if "vqa" in mets:
        va = [(done.get(v) or {}).get("aesthetic") for v in vids]; vt = [(done.get(v) or {}).get("technical") for v in vids]
        bad += [v for v in need("aesthetic")]
        if not bad:
            res["VQA_A"] = float(np.mean(va)); res["VQA_T"] = float(np.mean(vt))
    if "sd" in mets:
        ss = [(done.get(v) or {}).get("sd_score") for v in vids]
        b2 = need("sd_score")
        bad += b2
        if not b2:
            res["SD_Score"] = float(np.mean(ss)) * 100
    if probs:
        from pytorch_gan_metrics.core import calculate_inception_score
        allp = torch.from_numpy(np.concatenate(probs, 0))
        if not (2 <= a.is_splits <= allp.shape[0]):
            raise SystemExit(f"[evalcrafter_t6] --is_splits 는 2–{allp.shape[0]} (frame 수)")
        isc, istd = calculate_inception_score(allp, a.is_splits, use_torch=True)[:2]   # 공식 is.py 와 같은 torch 경로
        if not (math.isfinite(float(isc)) and math.isfinite(float(istd))):
            raise SystemExit("[evalcrafter_t6] IS 가 유한하지 않음")
        res["IS"], res["IS_std"] = float(isc), float(istd)
    if all(k in res for k in ("VQA_A", "VQA_T", "IS")):
        res["Vis_Qual"] = float((np.dot(Q_W, np.array([res["VQA_A"], res["VQA_T"], res["IS"]]) / 100) + Q_B) * 100)
    if bad:
        print(f"[evalcrafter_t6] 값이 없는 영상 {len(bad)} 개 (예 {bad[:3]}) → 요약을 쓰지 않음 (같은 명령으로 다시)", flush=True)
        return 3
    p = os.path.join(a.eval_dir, "evalcrafter_t6.json")
    with open(p + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(p + ".tmp", p)
    print("[evalcrafter_t6] " + " · ".join(f"{k} {res[k]:.3f}" for k in ("VQA_A", "VQA_T", "IS", "SD_Score", "Vis_Qual") if k in res) + f" -> {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
