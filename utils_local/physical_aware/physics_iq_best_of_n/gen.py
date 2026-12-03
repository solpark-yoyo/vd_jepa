"""Physics-IQ best-of-N 후보 생성: Wan2.2-TI2V-5B (diffusers WanImageToVideoPipeline, expand_timesteps) I2V, 장면 × 후보 k → 5 초 mp4.

  python -m utils_local.physical_aware.physics_iq_best_of_n.gen --scenes <exp>/record/scenes_66.csv --exp <exp> --n_cand 8 [--num_gpus 2] [--batch_size 1] [--H 704 --W 1280 --T 121]

조건 (공식 README D. I2V): switch-frames/<id>_switch-frames_anyFPS_<view>_<scenario>.jpg 한 장 + descriptions_original.csv 의 글 (original workflow).
  그림은 H×W 로 그대로 늘림 (crop 없음): 채점기가 생성 영상을 실제 영상 크기/4 로 같은 방식으로 다시 늘리므로 구도가 맞음 (704×1280 은 16:9 와 약 2 % 다름).
길이: 24 fps. 121 frame 을 만들고 앞 5 초 (5·fps = 120 frame) 만 저장 = 공식 physiq/trim_videos.py 와 같은 자르기 (첫 frame = 조건 frame).
seed: 후보마다 sha256("<gen_name>|<k>") 앞 4 byte (31 bit). 장면끼리 같은 noise 를 나눠 쓰지 않음 (k 를 seed 로 쓰면 모든 글이 같은 noise: 알려진 혼동 요인). k = 0 = Baseline.
batch: 한 장면의 연속한 후보 k 를 묶음 (같은 그림·글). 기본 1; bf16 이라 batch > 1 은 batch 1 과 수치가 다르므로 (noise 는 같음) batch 크기를 gen_conf 에 넣어 한 폴더에 섞지 않음.
  batch 묶음은 shard·이어 하기와 무관 (묶음 하나라도 빠지면 통째로 다시 돌리고 빠진 것만 저장).
이어 하기: 생성 조건 (gen_conf.json) 과 장면마다 조건 그림·글·seed 규칙의 지문 (inputs.json) 이 같아야 함; 다르거나 지문 없이 영상이 있으면 멈춤 (worker 도 확인).
출력: <exp>/results/cand/k<kk>/<공식 이름>.mp4 (tmp → rename), record/gen/{gen_conf.json, inputs.json, gen_log.jsonl (sec, peak VRAM), log/}, record/cand_list.csv (video, gen_name, k, seed)
"""
import argparse
import hashlib
import json
import os
import sys
import time

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH
from utils_local.physical_aware.physics_iq_best_of_n import scenes as SC

CKPT = os.path.join(SC.ROOT, "ckpt", "original_ckpt", "ours", "Wan2.2-TI2V-5B-Diffusers")


def cand_seed(gen_name, k):
    return int.from_bytes(hashlib.sha256(f"{gen_name}|{k}".encode()).digest()[:4], "big") & 0x7FFFFFFF


def cand_video(gen_name, k):
    return f"k{k:02d}/{gen_name}"


def cand_rows(scenes, n_cand):
    return [{"video": cand_video(s["gen_name"], k), "gen_name": s["gen_name"], "k": k, "seed": cand_seed(s["gen_name"], k)} for s in scenes for k in range(n_cand)]


def input_fp(s, image_path):
    with open(image_path, "rb") as f:
        return hashlib.sha256((hashlib.sha256(f.read()).hexdigest() + "|" + s["caption"]).encode()).hexdigest()


def chunks(scenes, n_cand, batch):
    """[(scene, [k…])]: 한 장면의 연속한 k 를 batch 개씩 (장면을 넘지 않음). n_cand 를 늘려도 앞 묶음은 n_cand 가 batch 의 배수면 그대로."""
    return [(s, list(range(n_cand))[i:i + batch]) for s in scenes for i in range(0, n_cand, batch)]


def load_pipeline(ckpt, cpu_offload=True, vae_tiling=False):
    """utils_local.jepa_reward.wan.load_pipeline 과 같은 정밀도 (VAE fp32, 나머지 bf16), class 만 I2V. 이 ckpt 의 model_index 는 WanPipeline 이지만 부품이 같고 expand_timesteps=true."""
    import diffusers
    import torch
    vae = diffusers.AutoencoderKLWan.from_pretrained(ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    pipe = diffusers.WanImageToVideoPipeline.from_pretrained(ckpt, vae=vae, image_encoder=None, image_processor=None, torch_dtype=torch.bfloat16, local_files_only=True)
    if not pipe.config.expand_timesteps:
        raise SystemExit("[gen] expand_timesteps 가 꺼진 ckpt: Wan2.2-TI2V-5B 가 아님")
    if vae_tiling:
        pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload() if cpu_offload else pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def conf_of(a):
    import diffusers
    import torch
    from utils_local.jepa_reward import wan
    return {"ckpt_fp": wan.ckpt_fp(a.ckpt, ["transformer", "vae", "text_encoder", "tokenizer", "scheduler"]), "H": a.H, "W": a.W, "T": a.T, "fps": a.fps, "nfe": a.nfe,
            "guidance": a.guidance, "neg": wan.NEG, "vae_tiling": a.vae_tiling, "batch_size": a.batch_size, "torch": torch.__version__, "diffusers": diffusers.__version__,
            "seed_rule": "sha256(gen_name|k)[:4] & 0x7fffffff", "cond": "switch-frame, stretch to HxW"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True); ap.add_argument("--exp", required=True); ap.add_argument("--data_root", default=os.path.join(SC.ROOT, "datasets", "PhysicsIQ"))
    ap.add_argument("--ckpt", default=CKPT); ap.add_argument("--n_cand", type=int, default=16); ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--H", type=int, default=704); ap.add_argument("--W", type=int, default=1280); ap.add_argument("--T", type=int, default=121); ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--nfe", type=int, default=50); ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--cpu_offload", type=int, default=1); ap.add_argument("--vae_tiling", type=int, default=0)
    MG.add_args(ap); SH.add_shard_args(ap)
    SC.add_out_args(ap)
    a = ap.parse_args(argv); SC.check_out(a, a.exp); argv = list(sys.argv[1:] if argv is None else argv)
    if a.T % 4 != 1 or a.T < 5 * a.fps or a.H % 32 or a.W % 32 or a.n_cand < 1 or a.batch_size < 1:
        raise SystemExit("[gen] T = 4k+1 이고 T ≥ 5·fps, H·W 는 32 의 배수, n_cand·batch_size ≥ 1")
    if a.num_gpus > 1 and a.num_shards > 1:
        raise SystemExit("[gen] --num_gpus 와 --num_shards 는 함께 쓰지 않음")
    sc = SC.read_csv(a.scenes); rows = cand_rows(sc, a.n_cand); vids = [r["video"] for r in rows]
    cand = os.path.join(a.exp, "results", "cand"); rec = os.path.join(a.exp, "record", "gen"); log = os.path.join(rec, "gen_log.jsonl")
    img = lambda s: os.path.join(a.data_root, "switch-frames", s["cond_image"])
    miss = [s["cond_image"] for s in sc if not os.path.isfile(img(s))]
    if miss:
        print(f"[gen] switch frame 없음 {len(miss)}/{len(sc)} (예 {miss[:2]}) → data 다운로드가 끝난 뒤 다시", file=sys.stderr, flush=True); return 3
    done = lambda v: os.path.isfile(os.path.join(cand, v))
    os.makedirs(rec, exist_ok=True); cp, ip = os.path.join(rec, "gen_conf.json"), os.path.join(rec, "inputs.json")
    conf, inp = conf_of(a), {s["gen_name"]: input_fp(s, img(s)) for s in sc}
    old, old_inp = (json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None for p in (cp, ip))
    if old is not None and old != conf:
        raise SystemExit(f"[gen] 생성 조건이 다름: { {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} } → 다른 결과 폴더로")
    stale = [r["gen_name"] for r in rows if done(r["video"]) and (old is None or (old_inp or {}).get(r["gen_name"]) != inp[r["gen_name"]])]
    if stale:
        raise SystemExit(f"[gen] 조건 그림·글이 바뀌었거나 지문이 없는 장면의 영상이 있음 (예 {stale[0]}) → 그 영상을 옮긴 뒤 다시")
    if a.num_shards == 1:                                     # 조건·목록은 부모만 씀 (worker 는 위에서 확인만)
        for p, x in ((ip, {**(old_inp or {}), **inp}), (cp, conf)):
            json.dump(x, open(f"{p}.tmp", "w", encoding="utf-8"), indent=1, ensure_ascii=False); os.replace(f"{p}.tmp", p)
        SC.atomic_csv(os.path.join(a.exp, "record", "cand_list.csv"), ("video", "gen_name", "k", "seed"), rows)
    elif old is None or any((old_inp or {}).get(g) != v for g, v in inp.items()):
        raise SystemExit("[gen] gen_conf.json·inputs.json 이 없거나 다름 → --num_gpus 로 부모를 거쳐 실행")

    def finish():
        left = [v for v in vids if not done(v)]
        if left:
            print(f"[gen] 끝나지 않은 영상 {len(left)} 개 (예 {left[:2]}) → 같은 명령으로 이어서", flush=True); return 1
        bad = SH.merge_jsonl(log, 1, vids, need=("sec", "peak_alloc_mib"), remove_parts=True)
        print(f"[Done] gen {len(vids)} 영상 → {cand}" + (f" (log 없는 영상 {len(bad)})" if bad else ""), flush=True)
        return 0
    if a.num_gpus > 1:
        rc = MG.run_on_gpus("utils_local.physical_aware.physics_iq_best_of_n.gen", argv, a.num_gpus, os.path.join(rec, "log"),
                            done_fn=lambda: sum(done(v) for v in vids), total=len(vids), desc=f"gen ×{a.num_gpus}gpu")
        return rc or finish()

    mine = SH.shard_items(chunks(sc, a.n_cand, a.batch_size), a.shard_id, a.num_shards)
    vid = lambda s, k: cand_video(s["gen_name"], k)
    todo = [c for c in mine if not all(done(vid(c[0], k)) for k in c[1])]
    n_all, n_left = sum(len(c[1]) for c in mine), sum(not done(vid(s, k)) for s, ks in todo for k in ks)
    print(f"[gen] shard {a.shard_id}/{a.num_shards}: {n_all - n_left} 끝남, {n_left} 남음", flush=True)
    bad = []
    if todo:
        import numpy as np
        import torch
        from PIL import Image
        from utils_local.jepa_reward import wan
        pipe = load_pipeline(a.ckpt, bool(a.cpu_offload), bool(a.vae_tiling))
        with SH.progress(n_all, n_all - n_left, "gen", "video") as bar, open(SH.part_path(log, a.shard_id, a.num_shards), "a", encoding="utf-8") as fl:
            for s, ks in todo:
                image = Image.open(img(s)).convert("RGB")
                torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                frames = pipe(image=image, prompt=[s["caption"]] * len(ks), negative_prompt=[wan.NEG] * len(ks), height=a.H, width=a.W, num_frames=a.T,
                              num_inference_steps=a.nfe, guidance_scale=a.guidance, max_sequence_length=512, output_type="np",
                              generator=[torch.Generator("cpu").manual_seed(cand_seed(s["gen_name"], k)) for k in ks]).frames
                sec, peak = (time.time() - t0) / len(ks), torch.cuda.max_memory_allocated() / 2 ** 20
                for j, k in enumerate(ks):
                    v = vid(s, k)
                    if done(v):
                        continue
                    if not np.isfinite(frames[j]).all():
                        bad.append(v); print(f"[gen] {v}: 유한하지 않은 frame → 저장 안 함", flush=True); continue
                    p = os.path.join(cand, v); os.makedirs(os.path.dirname(p), exist_ok=True)
                    # log 를 먼저 (mp4 가 있으면 log 줄도 있음)
                    fl.write("\n" + json.dumps({"id": v, "gen_name": s["gen_name"], "k": k, "seed": cand_seed(s["gen_name"], k), "sec": round(sec, 2), "peak_alloc_mib": round(peak),
                                                "batch": len(ks), "gpu": torch.cuda.get_device_name(0)}) + "\n"); fl.flush()
                    wan.write_mp4(p, frames[j][: 5 * a.fps], a.fps); bar.update(1)
    if bad:
        print(f"[gen] 실패 {len(bad)} 개: {bad[:3]}", flush=True); return 1
    return finish() if a.num_shards == 1 else 0


if __name__ == "__main__":
    raise SystemExit(main())
