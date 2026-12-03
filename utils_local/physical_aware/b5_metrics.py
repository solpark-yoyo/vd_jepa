"""B5 PGML 식 video 지표 (video 하나씩 한 줄, batch·이어 하기). 생성 폴더 (gen.py 의 list.csv + videos/) 를 읽어 jsonl 로.

  python -m utils_local.physical_aware.b5_metrics --gen_dir <gen out> --out <gen out>/pgml_metrics/metrics.jsonl \
      [--max_frames 17] [--clip_model ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32] [--batch_size 4] [--device cuda]

지표 (출처는 모두 vd_pgml/ori_vd_pgml_0 — 읽기만 하고 필요한 부분만 이 폴더에 옮김):
  lpmc_trans, valid_frac, u_mag  LPMC translation loss (낮을수록 움직임이 일관), 유효 위치 비율, 평균 추정 속도 px/frame
  pgml_trans                     PGML translation loss (낮을수록)
      ← utils_local/physical_prior/a2_physics.py 의 계산 그대로 (video 하나씩, luma, no_grad). loss 함수는 b5_losses.py (losses.py 복사본).
  clip_temp                      CLIP Temporal: 이웃 frame CLIP image embedding cosine 평균 (높을수록)
  clip_text                      CLIP score: frame 마다 prompt 와의 cosine, 평균 (높을수록)
      ← utils_local/third_party/EvalCrafter/metrics/Scores_with_CLIP/Scores_with_CLIP.py 의 calculate_clip_temp_score ·
        calculate_clip_score 와 같은 계산 (2026-11-17 사용자 결정: PGML 처럼 EvalCrafter 공식 CLIP ViT-B/32 를 씀).
        (공식 code 사본 위치: vd_pgml/ori_vd_pgml_0/utils_local/third_party/EvalCrafter/metrics/Scores_with_CLIP/Scores_with_CLIP.py)
        기본 --clip_model = ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32 (EvalCrafter 의 checkpoints/clip-vit-base-patch32 와
        같은 파일: config + pytorch_model.bin + tokenizer; vd_pgml EvalCrafter-extra 에서 복사, sha256 같음). 불러오기도 같게:
        CLIPModel (config 그대로, fp32) + AutoTokenizer; .bin 은 torch.load(weights_only=True) 로 읽어 strict 로 넣음 (transformers 4.57 은
        torch<2.6 에서 from_pretrained 의 .bin 을 거부; 같은 tensor). 입력 = 정규화 없는 0–255 실수 224×224 (EvalCrafter 그대로):
          clip_temp: 원 frame (RGB float) → torchvision Resize([224,224]) (= bilinear, antialias) → 이웃 frame cosine 평균
          clip_text: 원 frame (RGB uint8) → cv2.resize(…, (224,224)) (INTER_LINEAR, antialias 없음) → float; text 는 prompt 하나씩
                     tokenizer(text, padding=True, truncation=True, max_length=77) 의 input_ids 만 → frame·text cosine 평균
        --clip_model 로 다른 모델 (HF id·폴더) 을 줄 수 있음. condition.json 에 clip_model (준 값) · clip_fp (가중치·config 지문) · clip_impl 을
        적어 다른 CLIP 의 줄과 섞이지 않음: 예전 ViT-L/14 결과 폴더 (clip_fp 없음) 에 새 기본값으로 돌리면 condition 이 달라 멈춤
        → 다른 --out 폴더에 새로 잼 (B5.sh·B9.sh 는 CLIP 마다 pgml_<이름>_h<8>/ 폴더). 옛 줄은 지우지 않고 그 폴더에 따로 남음.
        --clip_model "" 이면 CLIP 지표를 건너뜀; 불러오기에 실패하면 경고 후 건너뜀 (condition.json 의 clip_error).
출력: --out (jsonl: id, prompt_id, seed, 위 지표, n_frames, sec, peak_vram_mib), 같은 폴더 condition.json (조건이 다르면 멈춤).
이어 하기: --out 에 이미 있는 id 는 건너뜀 (끊긴 마지막 줄은 무시). batch = --batch_size video 의 frame 을 CLIP 한 번에.
  (2026-11-17 Codex r1) 건너뛰는 조건 = 요청한 지표 (physics 4 개 + --clip_model 이 있으면 CLIP 2 개) 의 key 가 모두 있고, 줄의 src
  (video 파일 지문 = 크기 + 앞·뒤 1 MiB sha, prompt sha) 가 지금 list.csv·영상과 같음, 값이 모두 유한 (Codex r2: src 없는 옛 줄은 다시 잼).
  영상이 container 의 frame 수보다 일찍 끝나면 (read_frames 의 eof_filled) 채운 frame 을 빼고 실제 decode 된 frame 만 씀 (EvalCrafter 와 같음).
  CLIP 을 못 불러와 CLIP 이 빠진 줄은 다음 실행에서 다시 잼. append 전에 끊긴 마지막 줄 (개행 없음) 을 잘라 냄."""
import argparse
import csv
import json
import os
import time

import hashlib

import torch

from utils_local.jepa_reward.wan import file_fp
from utils_local.physical_aware.b5_losses import lpmc_translation_loss, pgml_translation_loss, luma

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CLIP = "ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32"   # EvalCrafter CLIP ViT-B/32 (ROOT 기준)
CLIP_IMPL = ("EvalCrafter Scores_with_CLIP: CLIPModel fp32 + AutoTokenizer; clip_temp = torchvision Resize([224,224]) bilinear antialias on "
             "RGB float 0-255; clip_text = cv2.resize INTER_LINEAR uint8 RGB -> float 0-255, text input_ids only (one prompt at a time); "
             "no normalization")
PHYS_KEYS = ("lpmc_trans", "pgml_trans", "valid_frac", "u_mag")
CLIP_KEYS = ("clip_temp", "clip_text")


def read_done(path):
    """jsonl 의 id 집합 (끊긴 줄 무시)."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" in r:
            out[r["id"]] = r
    return out


def repair_tail(path):
    """끊긴 마지막 줄 (개행으로 안 끝남) 을 잘라 냄 → 다음 append 가 그 줄에 붙지 않게. 잘라 낸 byte 수."""
    if not os.path.exists(path):
        return 0
    with open(path, "rb+") as f:
        data = f.read()
        if not data or data.endswith(b"\n"):
            return 0
        keep = data.rfind(b"\n") + 1
        f.truncate(keep)
    return len(data) - keep


def src_of(gen_dir, r):
    return {"video_fp": file_fp(os.path.join(gen_dir, r["video"])), "prompt_sha": hashlib.sha256(r["prompt"].encode()).hexdigest()[:16]}


def row_done(old, r, src, need):
    """old (jsonl 줄) 을 그대로 써도 되는지: 요청 지표 key 가 다 있고 같은 영상·prompt."""
    import math
    if old is None or any(not (isinstance(old.get(k), (int, float)) and math.isfinite(old[k])) for k in need):
        return False
    return old.get("src") == src                       # src 없는 옛 줄 → 다시 잼


def read_video(path, max_frames=0):
    """mp4 → float [T, 3, H, W] in [0, 1] (utils_local.jepa_score.videos 의 reader, 앞 max_frames 장)."""
    from utils_local.jepa_score import videos
    n = videos.probe(path)["n_frames"]
    n = min(n, max_frames) if max_frames else n
    info = {}
    x = videos.read_frames(path, list(range(n)), info)
    k = n - int(info.get("eof_filled", 0))             # 일찍 끝난 영상: 마지막 frame 으로 채운 뒤쪽을 뺌
    if k < 1:
        raise RuntimeError(f"{path}: decode 된 frame 이 없음")
    return x[:k].float().div(255)


def physics(frames, device):
    """a2_physics.py 와 같은 계산: frames [T,3,H,W] [0,1] → LPMC·PGML translation (luma), valid_frac, u_mag."""
    x = luma(frames.permute(1, 0, 2, 3)[None].to(device))
    with torch.no_grad():
        lr = lpmc_translation_loss(x)
        pg = pgml_translation_loss(x)["per_video"].item()
    return {"lpmc_trans": lr["per_video"].item(), "pgml_trans": pg, "valid_frac": float(lr["valid_frac"]), "u_mag": float(lr["u_mag"])}


def clip_scores(feats, text_feat):
    """feats [T, D] frame embedding, text_feat [D] → (clip_temp = 이웃 frame cosine 평균, clip_text = frame·text cosine 평균)."""
    f = feats / feats.norm(dim=-1, keepdim=True)
    temp = (f[:-1] * f[1:]).sum(-1).mean().item() if len(f) > 1 else float("nan")
    t = text_feat / text_feat.norm()
    return temp, (f @ t).mean().item()


def resolve_clip(name):
    """--clip_model → 읽을 곳: 있는 폴더면 그 절대 경로 (상대 경로는 cwd, 없으면 ROOT 기준), 아니면 HF id 그대로."""
    if not name:
        return name
    for c in (name, os.path.join(ROOT, name)):
        if os.path.isdir(c):
            return os.path.abspath(c)
    return name


def clip_fingerprint(name):
    """CLIP 지문 (condition.json 용; Codex r1): 폴더 (또는 HF cache 의 snapshot) 의 config·tokenizer 파일과 가중치 (.bin·.safetensors)
    전체 내용의 sha256. 못 찾으면 'unresolved:<name>'."""
    d = resolve_clip(name)
    if not os.path.isdir(d):
        try:
            from huggingface_hub import snapshot_download
            d = snapshot_download(name, local_files_only=True)
        except Exception:
            return f"unresolved:{name}"
    use = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt")
    h = hashlib.sha256()
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if os.path.isfile(p) and (f in use or f.endswith((".bin", ".safetensors"))):
            hf = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 24), b""):
                    hf.update(b)
            h.update(f"{f}={hf.hexdigest()};".encode())
    return h.hexdigest()[:16]


def load_clip(name, device):
    """EvalCrafter 와 같은 CLIP: CLIPModel (config 그대로, fp32) + AutoTokenizer. 폴더에 safetensors 가 없고 pytorch_model.bin 만 있으면
    (EvalCrafter 원본) torch.load(weights_only=True) → strict load_state_dict (position_ids buffer 만 config 판 차이로 허용)."""
    from transformers import AutoTokenizer, CLIPConfig, CLIPModel
    d = resolve_clip(name)
    binf = os.path.join(d, "pytorch_model.bin") if os.path.isdir(d) else ""
    if binf and os.path.isfile(binf) and not any(f.endswith(".safetensors") for f in os.listdir(d)):
        m = CLIPModel(CLIPConfig.from_pretrained(d))
        sd = torch.load(binf, map_location="cpu", weights_only=True)
        own = m.state_dict()
        sd = {k: v for k, v in sd.items() if not (k.endswith("position_ids") and k not in own)}
        res = m.load_state_dict(sd, strict=False)
        missing = [k for k in res.missing_keys if not k.endswith("position_ids")]
        if missing or res.unexpected_keys:
            raise RuntimeError(f"CLIP state_dict 불일치: missing {missing[:5]} unexpected {res.unexpected_keys[:5]}")
    else:
        m = CLIPModel.from_pretrained(d, use_safetensors=True)
    return m.float().to(device).eval(), AutoTokenizer.from_pretrained(d)


def clip_inputs(v):
    """v [T,3,H,W] float [0,1] (decode 된 uint8 /255) → (temp_in, text_in) 둘 다 [T,3,224,224] float 0–255, EvalCrafter 그대로:
    temp = torchvision Resize([224,224]) (bilinear antialias) on float, text = cv2.resize INTER_LINEAR on uint8 → float."""
    import cv2
    import numpy as np
    from torchvision.transforms import Resize
    u8 = (v * 255).round().clamp(0, 255).to(torch.uint8)
    temp = Resize([224, 224])(u8.float())
    text = torch.from_numpy(np.stack([cv2.resize(np.ascontiguousarray(f.permute(1, 2, 0).numpy()), (224, 224)) for f in u8]))
    return temp, text.permute(0, 3, 1, 2).float()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_dir", required=True, help="gen.py 출력 (list.csv, videos/)"); ap.add_argument("--out", required=True)
    ap.add_argument("--max_frames", type=int, default=0, help="앞 n frame (0 = 전부)")
    ap.add_argument("--clip_model", default=DEFAULT_CLIP, help="CLIP (폴더 또는 HF id; 기본 EvalCrafter ViT-B/32, \"\" = CLIP 지표 없음)")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if a.batch_size < 1:
        raise SystemExit(f"[b5_metrics] --batch_size 는 1 이상: {a.batch_size}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(a.gen_dir, "list.csv"))))
    cut = repair_tail(a.out)
    if cut:
        print(f"[b5_metrics] {a.out}: 끊긴 마지막 줄 {cut} byte 를 잘라 냄", flush=True)
    done = read_done(a.out)
    need = PHYS_KEYS + (CLIP_KEYS if a.clip_model else ())
    srcs = {r["video"]: src_of(a.gen_dir, r) for r in rows}
    todo = [r for r in rows if not row_done(done.get(r["video"]), r, srcs[r["video"]], need)]
    cond_p = os.path.join(os.path.dirname(os.path.abspath(a.out)), "condition.json")
    cond = {"max_frames": a.max_frames, "clip_model": a.clip_model, "clip_fp": clip_fingerprint(a.clip_model) if a.clip_model else None,
            "clip_input": CLIP_IMPL if a.clip_model else None,
            "physics": "a2_physics: luma, lpmc_translation_loss / pgml_translation_loss defaults"}
    if done and not os.path.exists(cond_p):   # Codex r1: 조건 기록 없는 옛 줄은 쓰지 않음 (다른 --out 에 새로)
        raise SystemExit(f"[b5_metrics] {a.out} 에 줄이 있는데 {cond_p} 가 없음 → 조건을 알 수 없어 섞지 않음 (다른 --out 으로)")
    if os.path.exists(cond_p):
        old = json.load(open(cond_p))
        # Codex r1: 예전 실행이 CLIP 을 못 불러와 (clip_error) CLIP 값이 한 줄도 없으면, 같은 clip_model 의 지문이 바뀐 것 (가중치를 뒤에 넣음) 은 허용
        no_clip = old.get("clip_error") and not any(k in r for r in done.values() for k in CLIP_KEYS)
        cmp_keys = [k for k in cond if not (no_clip and k == "clip_fp" and old.get("clip_model") == cond["clip_model"])]
        if {k: old.get(k) for k in cmp_keys} != {k: cond[k] for k in cmp_keys}:
            raise SystemExit(f"[b5_metrics] {cond_p} 의 조건이 다름: { {k: (old.get(k), v) for k, v in cond.items() if old.get(k) != v} }")
        cond = dict(old, **cond)
    print(f"[b5_metrics] {len(rows) - len(todo)} done, {len(todo)} to do -> {a.out}", flush=True)
    if not todo:
        return 0
    clip = tok = None
    if a.clip_model:
        try:
            clip, tok = load_clip(a.clip_model, a.device)
            cond.pop("clip_error", None)
            if str(cond.get("clip_fp", "")).startswith("unresolved"):   # Codex r2: HF id 를 이번에 받았으면 받은 snapshot 의 지문으로
                cond["clip_fp"] = clip_fingerprint(a.clip_model)
        except Exception as e:   # 가중치가 없는 서버: CLIP 지표만 빠짐 (기록)
            print(f"[b5_metrics] 경고: CLIP {a.clip_model} 을 못 불러옴 → CLIP 지표 건너뜀 ({type(e).__name__}: {e})", flush=True)
            cond["clip_error"] = f"{type(e).__name__}: {e}"[:500]
    with open(cond_p + ".tmp", "w") as fc:     # tmp → rename (2026-11-19 B28 Codex r1: 끊겨도 반쯤 쓴 condition.json 이 남지 않게)
        json.dump(cond, fc, indent=1)
    os.replace(cond_p + ".tmp", cond_p)
    dev = torch.device(a.device)
    with open(a.out, "a") as fo:
        for s in range(0, len(todo), a.batch_size):
            chunk = todo[s:s + a.batch_size]
            t0 = time.time()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            vids = [read_video(os.path.join(a.gen_dir, r["video"]), a.max_frames) for r in chunk]
            res = [dict(physics(v, dev), n_frames=int(v.shape[0])) for v in vids]
            if clip is not None:
                ins = [clip_inputs(v) for v in vids]
                with torch.no_grad():
                    ft = clip.get_image_features(pixel_values=torch.cat([t for t, _ in ins]).to(dev)).float()
                    fx = clip.get_image_features(pixel_values=torch.cat([x for _, x in ins]).to(dev)).float()
                    tf = [clip.get_text_features(tok(r["prompt"], return_tensors="pt", padding=True, truncation=True,
                                                     max_length=77)["input_ids"].to(dev)).float()[0] for r in chunk]
                k = 0
                for j, v in enumerate(vids):
                    n = v.shape[0]
                    res[j]["clip_temp"] = clip_scores(ft[k:k + n], tf[j])[0]
                    res[j]["clip_text"] = clip_scores(fx[k:k + n], tf[j])[1]; k += n
            sec = (time.time() - t0) / len(chunk)
            peak = torch.cuda.max_memory_allocated(dev) / (1 << 20) if dev.type == "cuda" else 0
            for r, m in zip(chunk, res):
                fo.write(json.dumps(dict(id=r["video"], prompt_id=r["prompt_id"], seed=int(r["seed"]), **m, sec=round(sec, 2),
                                         peak_vram_mib=round(peak), src=srcs[r["video"]])) + "\n")
                print(f"[b5_metrics] {r['video']}  " + " ".join(f"{k}={m[k]:.4g}" for k in PHYS_KEYS + CLIP_KEYS if k in m)
                      + f"  {sec:.1f} s  peak {peak:.0f} MiB", flush=True)
            fo.flush()
    print(f"[Done] b5_metrics -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
