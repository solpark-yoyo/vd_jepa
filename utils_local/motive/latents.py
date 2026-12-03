"""clip → Wan2.2 정규화 latent + T5 prompt_embeds (clip 마다 <lat_dir>/<id>.pt).

  python -m utils_local.motive.latents --ckpt <Wan2.2-TI2V-5B-Diffusers> --list <csv: id,video,caption> --video_root <dir> --out <lat_dir> \
      --T 81 --fps 16 --H 480 --W 832 --batch_size B --num_gpus N [--limit n]
  python -m utils_local.motive.latents valid --ckpt <wan> --list <csv> --video_root <dir> --lat_dir <lat_dir> --out <valid csv> --T --fps --H --W
      → 지금 csv (영상·caption)·설정으로 conf_fp 를 다시 계산해, 그와 같은 latent 가 있는 clip 만 (같은 열·순서) 씀. 같은 conf_fp 의 skip 기록이
        있는 clip 은 뺌. 둘 다 아닌 clip (안 끝남·입력이 바뀜) 이 있으면 쓰지 않고 rc 3. 뒤 단계 (flow·grads·select·arm) 는 이 목록을 씀.

frame: clip_io.load_clip (flow.py 와 같은 frame). 부호화: jepa_reward.aux_data.make_encoder 를 그대로 씀
  (VAE fp32 latent_dist.mode → (z − mean)/std; WanPipeline.encode_prompt 512 token, CFG 없음).
출력 <id>.pt = {latents f32 [48, F_lat, H/16, W/16], prompt_embeds bf16 [512, 4096], caption, id, T, fps, H, W, conf_fp},
  <lat_dir>/_meta/<id>.json = {conf_fp, size, shape} (.pt 를 rename 한 뒤에 씀 → 기록이 있고 크기가 같으면 끝난 clip; .pt 를 매번 읽지 않음).
conf_fp = 전처리 (clip_io.PREP + aux_data.PREP) · model 지문 (ckpt 의 vae·text_encoder·tokenizer 파일 상대 경로 + 크기 + 전체 sha256;
  sha 는 common.content_sha 의 cache json 에 한 번만) · T·fps·H·W · caption sha · 원 영상 내용 (크기 + 전체 sha256).
frame 이 모자란 clip → 옛 .pt·_meta 를 지우고 <lat_dir>/_skipped.jsonl 에 적고 건너뜀. skip 은 지금 conf_fp 와 같은 기록만 인정하고,
  인정할 때 다른 설정의 .pt·_meta 가 남아 있으면 지움. 계산에 성공하면 그 id 의 옛 skip 기록을 무효화 (common.unskip).
--device cuda:k → torch.cuda.set_device(k) (aux_data.make_encoder 의 "cuda" 가 그 GPU).
batch_size = 한 번에 읽는 (decode thread) clip 수; 부호화는 clip 하나씩 (aux_data.make_encoder 가 clip 하나를 받음).
출력 (--out, valid 의 --out) 은 motive.outpath.check_out 으로 ROOT/workdir 아래만.
--num_gpus N > 1: multi_gpu.run_on_gpus → 목록 전부 (pt 또는 skipped) 있는지 확인 (없으면 rc 3).
"""
import argparse
import hashlib
import os
import sys
import time

import torch

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH
from utils_local.jepa_reward import aux_data as AD
from utils_local.motive import clip_io, common as C

VERSION = "motive.latents v3"


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--list", required=True)
    ap.add_argument("--video_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=81); ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--H", type=int, default=480); ap.add_argument("--W", type=int, default=832)
    ap.add_argument("--batch_size", type=int, default=1, help="한 번에 읽는 clip 수 (부호화는 하나씩)")
    ap.add_argument("--device", default="cuda", help="aux_data.make_encoder 는 cuda 고정 (worker 확인용)")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--read_workers", type=int, default=4)
    MG.add_args(ap); SH.add_shard_args(ap)
    a = ap.parse_args(argv)
    SH.check_shard(a.shard_id, a.num_shards)
    if a.T % 4 != 1 or a.H % 16 or a.W % 16:
        raise SystemExit(f"[latents] T={a.T} (4k+1), H={a.H}·W={a.W} (16 의 배수) 여야 함")
    if a.batch_size < 1:
        raise SystemExit("[latents] --batch_size 는 1 이상")
    C.check_device(a, "latents")
    return a


def conf_of(a, row, mid):
    return C.fp({"v": VERSION, "prep": clip_io.PREP, "enc": AD.PREP, "model_id": mid, "T": a.T, "fps": a.fps, "H": a.H, "W": a.W,
                 "caption_sha": hashlib.sha256(row["caption"].encode()).hexdigest()[:16], "src": C.src_fp(a.video_root, row["video"])})


def model_fp(ckpt):
    return C.dir_fp(ckpt, ["vae", "text_encoder", "tokenizer"])


def status(a, rows, mid, clean=False):
    """→ (done, skipped) — 지금 conf_fp 와 같은 것만. clean=True 면 skip 을 인정한 id 의 다른 설정 .pt·_meta 를 지움."""
    sk = C.read_skipped(a.out)
    done, skip = set(), set()
    for r in rows:
        cf = conf_of(a, r, mid)
        m = AD.read_meta(a.out, r["id"]); p = os.path.join(a.out, r["id"] + ".pt")
        if m and m.get("conf_fp") == cf and os.path.exists(p) and os.path.getsize(p) == m.get("size"):
            done.add(r["id"])
        elif sk.get(r["id"]) == cf:
            skip.add(r["id"])
            if clean:
                C.remove_quiet(p, AD.meta_path(a.out, r["id"]))
    return done, skip


def valid(argv):
    """지금 csv·설정의 conf_fp 와 같은 latent 가 있는 clip 만 (같은 열) 씀. 같은 conf_fp 의 skip 은 뺌, 나머지가 있으면 rc 3."""
    import csv
    ap = argparse.ArgumentParser(prog="latents valid")
    ap.add_argument("--ckpt", required=True); ap.add_argument("--list", required=True); ap.add_argument("--video_root", required=True)
    ap.add_argument("--lat_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=81); ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--H", type=int, default=480); ap.add_argument("--W", type=int, default=832)
    a = ap.parse_args(argv)
    from utils_local.motive.outpath import check_out
    check_out(a.out, "latents valid")
    a.out_csv, a.out = a.out, a.lat_dir
    with open(a.list, newline="", encoding="utf-8") as f:
        cols = csv.DictReader(f).fieldnames
    rows = C.read_rows(a.list, ["id", "video", "caption"])
    d, s = status(a, rows, model_fp(a.ckpt))
    keep = [r for r in rows if r["id"] in d]
    skip = [r["id"] for r in rows if r["id"] in s]
    miss = [r["id"] for r in rows if r["id"] not in d and r["id"] not in s]
    if miss:
        print(f"[latents valid] 지금 설정·입력의 latent 도 skip 기록도 없는 clip {len(miss)}/{len(rows)} (예 {miss[:3]}) → latents 를 같은 설정으로 먼저 끝까지",
              file=sys.stderr, flush=True)
        return 3
    if not keep:
        print("[latents valid] 남는 clip 이 없음", file=sys.stderr, flush=True); return 3

    def w(f):
        wr = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); wr.writeheader(); wr.writerows(keep)
    C.atomic_write(a.out_csv, w, mode="w")
    print(f"[Done] latents valid: {len(keep)}/{len(rows)} clip (frame 부족으로 뺀 {len(skip)}: {skip[:5]}) -> {a.out_csv}", flush=True)
    return 0


def main(argv=None, encoder_factory=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["valid"]:
        return valid(argv[1:])
    a = parse(argv)
    rows = C.read_rows(a.list, ["id", "video", "caption"], a.limit)
    from utils_local.motive.outpath import check_out
    check_out(a.out, "latents")                                         # 결과는 ROOT/workdir 아래만 (realpath; symlink 탈출도 잡음)
    mid = model_fp(a.ckpt)
    os.makedirs(a.out, exist_ok=True)
    if a.num_gpus > 1:
        n = len(rows)
        rc = MG.run_on_gpus("utils_local.motive.latents", argv, a.num_gpus, os.path.join(a.out, "_log"),
                            done_fn=lambda: sum(len(s) for s in status(a, rows, mid)), total=n, desc=f"[latents] ×{a.num_gpus}gpu")
        if rc:
            return rc
        d, s = status(a, rows, mid)
        miss = [r["id"] for r in rows if r["id"] not in d and r["id"] not in s]
        if miss:
            print(f"[latents] 없는 latent {len(miss)}/{n} (예 {miss[:3]}) → 같은 명령으로 다시", file=sys.stderr, flush=True); return 3
        print(f"[Done] latents: {len(d)} clip, frame 부족 {len(s)} -> {a.out}", flush=True); return 0
    mine = SH.shard_items(rows, a.shard_id, a.num_shards, block=a.batch_size)
    d, s = status(a, mine, mid, clean=True)
    todo = [r for r in mine if r["id"] not in d and r["id"] not in s]
    print(f"[latents] {len(mine) - len(todo)} done, {len(todo)} to do (shard {a.shard_id}/{a.num_shards}) -> {a.out}", flush=True)
    if not todo:
        return 0
    C.setup_device(a.device)
    enc = (encoder_factory or C.factory("MOTIVE_ENCODER_FACTORY", AD.make_encoder))(a)
    F_lat, h, w = (a.T - 1) // 4 + 1, a.H // 16, a.W // 16
    bar = SH.progress(len(mine), len(mine) - len(todo), f"[latents] s{a.shard_id}", "clip")
    for b in C.batches(todo, a.batch_size):
        t0 = time.time()
        clips = C.parallel_map(lambda r: clip_io.load_clip(os.path.join(a.video_root, r["video"]), a.T, a.fps, a.H, a.W), b, a.read_workers)
        for r, x in zip(b, clips):
            cf = conf_of(a, r, mid)
            if x is None:                                                  # 옛 결과가 남아 뒤 단계가 쓰지 않게 지움
                C.remove_quiet(os.path.join(a.out, r["id"] + ".pt"), AD.meta_path(a.out, r["id"]))
                C.add_skipped(a.out, r["id"], cf, f"frame < T={a.T} @ {a.fps} fps")
                print(f"[latents] {r['id']}: frame 부족, 건너뜀", flush=True); bar.update(1); continue
            lat, emb = enc(x.float(), r["caption"])
            lat = lat.float().cpu(); emb = emb.to(torch.bfloat16).cpu()
            if tuple(lat.shape) != (48, F_lat, h, w):
                raise SystemExit(f"[latents] {r['id']}: latent 모양 {tuple(lat.shape)} ≠ {(48, F_lat, h, w)}")
            if not (torch.isfinite(lat).all() and torch.isfinite(emb.float()).all()):
                raise SystemExit(f"[latents] {r['id']}: latent·embedding 에 NaN·Inf 가 있어 저장하지 않음")
            if AD.has_meta(a.out, r["id"]):                         # 덮어쓰다 끊겨도 옛 기록으로 승인되지 않게
                os.remove(AD.meta_path(a.out, r["id"]))
            p = os.path.join(a.out, r["id"] + ".pt")
            C.atomic_write(p, lambda f: torch.save({"latents": lat, "prompt_embeds": emb, "caption": r["caption"], "id": r["id"],
                                                     "T": a.T, "fps": a.fps, "H": a.H, "W": a.W, "conf_fp": cf}, f))
            AD.write_meta(a.out, r["id"], {"conf_fp": cf, "size": os.path.getsize(p), "shape": list(lat.shape)})
            C.unskip(a.out, r["id"])
            bar.update(1)
        bar.set_postfix_str(f"{(time.time() - t0) / len(b):.1f}s/clip")
    bar.close()
    print(f"[Done] latents shard {a.shard_id}/{a.num_shards}: {len(mine)} clip -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
