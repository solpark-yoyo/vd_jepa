"""B3c 학습 data (GPU): 실제 영상 clip (csv: path, caption) → Wan2.2 정규화 latent + prompt_embeds 를 clip 마다 .pt 로.

  python -m utils_local.jepa_reward.aux_data --ckpt <Wan2.2-TI2V-5B> --clips examples/assets/physical_aware/b3c_train_clips.csv \
      --out datasets/physical_aware/aux_latents/wan22_256x448_T=17 --H 256 --W 448 --T 17 [--limit 2]
frame: 앞 T frame (fps 변환 없음; OpenVid 는 약 24 fps), 짧은 변 resize + 가운데 crop (vd_pgml utils_local/motion_loss/precompute.py 와 같은 규약;
  그 code 는 import 하지 않고 여기 새로 씀). VAE fp32 encode → latent_dist.mode() → (z − mean)/std (WanPipeline decode 의 역).
text: WanPipeline.encode_prompt (CFG 없이, 512 token) → prompt_embeds [512, 4096] bf16.
출력 <out>/<stem>.pt = {latents [48, F, H/16, W/16] fp32, prompt_embeds, caption, stem, T, H, W}, manifest.json (이번 csv 의 stem 순서
  + model_id (Wan vae·text_encoder·tokenizer 파일의 상대 경로·크기 hash) + prep (전처리 판) + src: stem → 원 clip 지문 {path, size, mtime, caption sha}).
이어 하기: 이미 있는 <stem>.pt 중 T·H·W·caption 과 manifest 의 model_id·prep·src 가 모두 같은 것만 건너뜀 (옛 manifest·다른 model·clip·전처리는
  다시 계산). manifest 는 clip 하나 끝날 때마다 (tmp → rename). frame 이 T 보다 적은 clip 은 건너뛰고 기록.
clip 목록에 같은 stem 이 둘 이상이면 (다른 폴더의 같은 파일 이름 등) 저장 전에 멈춤 (.pt·manifest 를 덮어쓰지 않게).
GPU 여러 장 (2026-11-18): --num_shards n --shard_id i = csv 의 행 번호 % n == i 인 clip 만 만들고 manifest 는 쓰지 않음. 다 끝난 뒤 --merge_only 1 이 전체를 확인하고 manifest 를 씀
  (없는 clip 이 있으면 멈춤; frame 이 모자라 건너뛴 clip 은 빼고 수를 알림). 이어 하기 판정은 <out>/_meta/<stem>.json (clip 마다의 작은 기록) 을 먼저 봐서 .pt 를 매번 읽지 않음;
  기록이 없는 옛 .pt 는 옛 규칙으로 한 번 확인한 뒤 기록을 남김. --num_shards 1 (기본) 의 결과·manifest 는 옛 판과 같음."""
import argparse
import csv
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F


def read_clip(path, T, H, W):
    import av
    fr = []
    with av.open(path) as c:
        for f in c.decode(video=0):
            fr.append(f.to_ndarray(format="rgb24"))
            if len(fr) >= T:
                break
    if len(fr) < T:
        return None
    x = torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2).float()          # [T, 3, h, w]
    h, w = x.shape[-2:]
    s = max(H / h, W / w)
    nh, nw = max(H, round(h * s)), max(W, round(w * s))
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    t, l = (nh - H) // 2, (nw - W) // 2
    return x[..., t:t + H, l:l + W].clamp(0, 255)


PREP = "first T frames; short-side bilinear antialias resize + center crop; VAE fp32 latent_dist.mode; (z-mean)/std; T5 512 tok no CFG; v1"


def file_fp(path, chunk=1 << 20):
    """파일 내용 지문: 크기 + 앞·뒤 chunk 의 sha256."""
    n = os.path.getsize(path); h = hashlib.sha256(str(n).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if n > chunk:
            f.seek(max(chunk, n - chunk)); h.update(f.read(chunk))
    return h.hexdigest()[:16]


def model_id(ckpt, content=False):
    """Wan ckpt 중 이 data 를 만드는 부분 (vae·text_encoder·tokenizer) 의 상대 경로·크기 hash (경로·mtime 은 안 넣음: 같은 가중치의 복사본은 같음)."""
    items = []
    for sub in ("vae", "text_encoder", "tokenizer"):
        for dp, dn, fn in os.walk(os.path.join(ckpt, sub)):
            dn.sort()
            for f in sorted(fn):
                if not f.startswith("."):
                    q = os.path.join(dp, f); items.append([os.path.relpath(q, ckpt), os.path.getsize(q)] + ([file_fp(q)] if content else []))
    if not items:
        return "missing"
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]


def dup_stems(paths):
    """같은 stem (basename 에서 확장자 뺀 것) 을 쓰는 서로 다른 path → [(stem, [path, …])]. 같은 path 가 두 번이면 그것도."""
    by = {}
    for q in paths:
        by.setdefault(os.path.splitext(os.path.basename(q))[0], []).append(q)
    return sorted((k, v) for k, v in by.items() if len(v) > 1)


def clip_fp(root, r):
    p = os.path.join(root, r["path"])
    st = os.stat(p) if os.path.exists(p) else None
    return {"path": r["path"], "size": st.st_size if st else None, "mtime": int(st.st_mtime) if st else None,
            "caption_sha": hashlib.sha256(r["caption"].encode()).hexdigest()[:16]}


# ---------------------------------------------------------------- shard·이어 하기 기록 (cogvideox prep 도 씀)
def add_shard_args(ap):
    ap.add_argument("--shard_id", type=int, default=0, help="csv 행 번호 % --num_shards == 이 값인 clip 만 처리")
    ap.add_argument("--num_shards", type=int, default=1, help="> 1 이면 자기 몫의 .pt 만 만들고 manifest 를 쓰지 않음 (끝나고 --merge_only 1)")
    ap.add_argument("--merge_only", type=int, default=0, help="1 = 계산 없이 전체 clip 을 확인하고 manifest 를 씀 (없는 clip 이 있으면 멈춤)")


def check_shard_args(a, tag):
    if a.num_shards < 1 or not 0 <= a.shard_id < a.num_shards:
        raise SystemExit(f"[{tag}] --shard_id {a.shard_id} --num_shards {a.num_shards}: 0 ≤ shard_id < num_shards")
    if a.merge_only not in (0, 1):
        raise SystemExit(f"[{tag}] --merge_only 는 0|1: {a.merge_only}")


def meta_path(out, s):
    return os.path.join(out, "_meta", s + ".json")


def write_meta(out, s, d):
    """<out>/_meta/<stem>.json (tmp → rename). .pt 를 rename 한 뒤에 부름 → 기록이 있으면 .pt 는 끝난 것."""
    p = meta_path(out, s)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(d, f)
    os.replace(tmp, p)


def read_meta(out, s):
    try:
        with open(meta_path(out, s)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def has_meta(out, s):
    """이 clip 의 기록이 있는지 (기록이 없는 옛 판 .pt 와 구분)."""
    return read_meta(out, s) is not None


def meta_done(out, s, want):
    """기록이 want (T·H·W·원 clip 지문·model·전처리) 와 같고 .pt 크기도 그대로면 끝난 clip (.pt 를 읽지 않음)."""
    m = read_meta(out, s)
    p = os.path.join(out, s + ".pt")
    return bool(m) and not m.get("skip") and all(m.get(k) == v for k, v in want.items()) and os.path.exists(p) and os.path.getsize(p) == m.get("size")


def meta_skipped(out, s, want):
    """frame 이 모자라 건너뛴다고 기록된 clip (같은 입력일 때만)."""
    m = read_meta(out, s)
    return bool(m) and bool(m.get("skip")) and all(m.get(k) == v for k, v in want.items())


def make_encoder(a):
    """→ enc(x [T, 3, H, W] 0–255, caption) = (정규화 latent, prompt_embeds). 모델을 올리는 부분 (시험에서 바꿔 끼움)."""
    import diffusers
    dev = torch.device("cuda")
    vae = diffusers.AutoencoderKLWan.from_pretrained(a.ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    pipe = diffusers.WanPipeline.from_pretrained(a.ckpt, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.text_encoder.to(dev)
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)

    def enc(x, caption):
        with torch.no_grad():
            emb, _ = pipe.encode_prompt(caption, do_classifier_free_guidance=False, max_sequence_length=512, device=dev)
            pipe.text_encoder.to("cpu"); vae.to(dev)
            xx = (x / 127.5 - 1).permute(1, 0, 2, 3)[None].to(dev)          # [1, 3, T, H, W]
            z = vae.encode(xx).latent_dist.mode().cpu()
            vae.to("cpu"); pipe.text_encoder.to(dev)
        return ((z - mean) / std)[0].float(), emb[0]
    return enc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--clips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="wan", choices=["wan", "wan21"], help="wan21 = Wan2.1-1.3B diffusers 폴더 (manifest 에 backbone 을 적음; wan 은 옛 manifest 그대로)")
    ap.add_argument("--root", default=".", help="csv 의 path 가 이 폴더 기준"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--H", type=int, default=256); ap.add_argument("--W", type=int, default=448); ap.add_argument("--T", type=int, default=17)
    add_shard_args(ap)
    a = ap.parse_args(argv)
    check_shard_args(a, "aux_data")
    if a.T % 4 != 1:
        raise SystemExit(f"[aux_data] --T {a.T}: Wan2.2 VAE 는 T = 4k+1 이어야 latent ↔ frame 길이가 맞음")
    rows = list(csv.DictReader(open(a.clips)))
    if a.limit:
        rows = rows[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    stem = lambda r: os.path.splitext(os.path.basename(r["path"]))[0]
    dup = dup_stems([r["path"] for r in rows])
    if dup:                                     # <stem>.pt·manifest 가 stem 하나에 하나라 덮어쓰지 않게 저장 전에 멈춤 (Codex r2)
        raise SystemExit(f"[aux_data] 서로 다른 clip 이 같은 stem (파일 이름) 을 씀: {dup[:5]} — clip csv 에서 이름을 겹치지 않게")
    mpath = os.path.join(a.out, "manifest.json")
    old = json.load(open(mpath)) if os.path.exists(mpath) else {}
    full_id = a.backbone == "wan21" or os.environ.get("AUX_FULL_ID") == "1"     # 새 data 폴더: 파일 내용까지 · 절대 경로 (Wan2.2 의 끝난 latent 는 옛 지문 그대로)
    mid = model_id(a.ckpt, content=full_id)
    same_model = old.get("model_id") == mid and old.get("prep") == PREP
    src = dict(old.get("src") or {}) if same_model else {}
    fp = {stem(r): clip_fp(a.root, r) for r in rows}
    if full_id:                                 # 영상 root 가 바뀌면 다른 clip
        for r in rows:
            fp[stem(r)]["abs"] = os.path.abspath(os.path.join(a.root, r["path"]))

    def want(r):
        return {"T": a.T, "H": a.H, "W": a.W, "src": fp[stem(r)], "model_id": mid, "prep": PREP}

    def done(r):
        p = os.path.join(a.out, stem(r) + ".pt")
        if meta_done(a.out, stem(r), want(r)):                 # 끝난 .pt 를 매번 torch.load 하지 않음 (64,000 clip)
            src[stem(r)] = fp[stem(r)]
            return True
        if has_meta(a.out, stem(r)):                           # 기록이 있는데 조건이 다름 = 다른 조건의 결과 (옛 판 확인으로 승인하지 않음)
            return False
        if not os.path.exists(p) or src.get(stem(r)) != fp[stem(r)]:
            return False
        d = torch.load(p, map_location="cpu", weights_only=False)
        ok = (d["T"], d["H"], d["W"], d["caption"]) == (a.T, a.H, a.W, r["caption"])
        if ok:                                                 # 옛 판이 만든 .pt: 다음부터는 기록으로 판정
            write_meta(a.out, stem(r), dict(want(r), size=os.path.getsize(p)))
        return ok

    def write_manifest(order):
        m = {"stems": order, "T": a.T, "H": a.H, "W": a.W, "clips": a.clips, "model_id": mid, "prep": PREP, "src": src}
        if full_id:                             # 뒤 단계가 작업 폴더와 무관하게 같은 csv·영상을 읽도록 절대 경로로
            m.update(clips=os.path.abspath(a.clips), root=os.path.abspath(a.root))
        if a.backbone == "wan21":
            m["backbone"] = "wan21"
        tmp = f"{mpath}.tmp.{os.getpid()}"       # GPU 여러 장에서 method 를 동시에 돌려도 임시 파일이 겹치지 않게
        with open(tmp, "w") as f:
            json.dump(m, f, indent=1)
        os.replace(tmp, mpath)
    if a.merge_only:                                           # 계산 없이 전체 확인 → manifest
        ok = [r for r in rows if done(r)]
        have = {stem(r) for r in ok}
        short = {stem(r) for r in rows if stem(r) not in have and meta_skipped(a.out, stem(r), want(r))}
        miss = [stem(r) for r in rows if stem(r) not in have and stem(r) not in short]
        if miss:
            raise SystemExit(f"[aux_data] merge: 없는 clip {len(miss)} 개 → manifest 를 쓰지 않고 멈춤: {miss[:5]}")
        write_manifest([stem(r) for r in ok])
        print(f"[Done] aux_data merge: {len(ok)} clip (frame 부족으로 뺀 clip {len(short)}) -> {a.out}", flush=True)
        return 0
    shard = a.num_shards > 1
    mine = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard_id]
    todo = [r for r in mine if not done(r) and not (shard and meta_skipped(a.out, stem(r), want(r)))]
    print(f"[aux_data] {len(mine) - len(todo)} done, {len(todo)} to do -> {a.out}"
          + (f" (shard {a.shard_id}/{a.num_shards})" if shard else "")
          + ("" if same_model or not old else " (manifest 의 model_id·prep 이 다르거나 없음 → 다시 계산)"), flush=True)
    todo_s = {stem(r) for r in todo}
    kept = {stem(r) for r in mine if stem(r) not in todo_s}
    if todo:
        enc = make_encoder(a)
        for r in todo:
            x = read_clip(os.path.join(a.root, r["path"]), a.T, a.H, a.W)
            if x is None:
                write_meta(a.out, stem(r), dict(want(r), skip="frame < T"))
                print(f"[aux_data] {stem(r)}: frame < {a.T}, 건너뜀", flush=True); continue
            lat, emb0 = enc(x, r["caption"])
            p = os.path.join(a.out, stem(r) + ".pt")
            if not (torch.isfinite(lat).all() and torch.isfinite(emb0.float()).all()):
                raise SystemExit(f"[aux_data] {stem(r)}: latent·embedding 에 NaN·Inf 가 있어 저장하지 않음")
            if has_meta(a.out, stem(r)):                       # 덮어쓰는 도중 끊겨도 옛 조건의 기록으로 승인되지 않게
                os.remove(meta_path(a.out, stem(r)))
            torch.save({"latents": lat, "prompt_embeds": emb0.to(torch.bfloat16).cpu(), "caption": r["caption"], "stem": stem(r),
                        "T": a.T, "H": a.H, "W": a.W}, f"{p}.tmp.{os.getpid()}")
            os.replace(f"{p}.tmp.{os.getpid()}", p)
            write_meta(a.out, stem(r), dict(want(r), size=os.path.getsize(p)))
            kept.add(stem(r)); src[stem(r)] = fp[stem(r)]
            if not shard:
                write_manifest([stem(x) for x in rows if stem(x) in kept])
            print(f"[aux_data] {stem(r)}  latent {tuple(lat.shape)}", flush=True)
    if shard:
        print(f"[Done] aux_data shard {a.shard_id}/{a.num_shards}: {len(mine)} clip 확인 (manifest 는 --merge_only 1 이 씀) -> {a.out}", flush=True)
        return 0
    order = [stem(r) for r in rows if stem(r) in kept]
    write_manifest(order)
    print(f"[Done] aux_data: {len(order)} clip -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
