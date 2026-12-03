"""B15: VideoREPA 공식 inference (inference/generate.py) 와 같은 설정으로 CogVideoX-5B (± VideoREPA_5B LoRA) VideoPhy 영상 생성. batch·이어 하기.

공식 code (고치지 않음, import 만): utils_local/third_party/VideoREPA/inference/{generate.py, models/cogvideox_align.py,
  scripts/infer_videorepa_5b_lora.sh} (github aHapBean/VideoREPA @ 8d581dc, Apache-2.0). 공식 값 (generate.py 줄):
  해상도 480×720 (RESOLUTION_MAP "cogvideox-5b", 26–32·52–57), num_frames 49 (40), steps 50 (45), guidance 6.0 (46), use_dynamic_cfg=True (83),
  seed 42 (49·113; torch.manual_seed + torch.Generator().manual_seed, 60·84), fps 8 (50·100), bf16 (140),
  pipeline = CogVideoXPipelineAlign + CogVideoXTransformer3DModelAlign(align_layer 18, align_dims [768], projector_dim 2048) (151–157),
  LoRA: load_lora_weights(weight_name "pytorch_lora_weights.safetensors") → fuse_lora(lora_scale = lora_alpha/lora_rank = 64/128) (116–117·163–170),
  scheduler CogVideoXDPMScheduler(timestep_spacing "trailing") (173), vae slicing·tiling (176–177),
  prompt = videophy_detailed.txt 의 같은 줄 (--upsampled; 137–138·231–241), 파일 이름 = '_'.join(caption.rstrip('.').split(' ')) (222).
  평가 caption = generate_csv.py 13 줄: line.strip().split('.')[0].
우리가 바꾼 것 (수치는 같게): pipe.to("cuda") 대신 --offload model (enable_model_cpu_offload; 24 GB 에 맞춤), transformer 를 bf16 으로 바로 읽음
  (공식은 fp32 로 읽고 .to(bf16); 저장 가중치가 bf16 이라 값 같음), checkpoint 에 없는 정렬 head (projectors·downsampler; 출력에 안 쓰임) 를
  diffusers 0.35 가 meta 로 남겨 CPU 에 기본 초기화, 파일 이름 = v<sha256(생성 prompt 글) 앞 12>_s<seed> (results/<prompt_name>/ 을 prompt 수가 다른 실행이 함께 씀; common/video_out.py), mp4 는 tmp → rename.
  mp4 인코딩: 이 env 에 imageio 가 없어 diffusers export_to_video 는 cv2 (mp4v) 로 씀 → 기본 --encoder ffmpeg 로 작가 공개 영상과 같은
  libx264 crf 23 yuv420p (공개 mp4 의 x264 SEI 에서 확인) 로 씀 (--ffmpeg 실행 파일 경로).
  끝난 mp4 는 cv2 로 frame 수·크기를 확인 (다르면 멈춤). 같은 영상을 다른 생성 조건으로 만든 실행 (옆 record 폴더의 gen_conf.json) 이 있으면 섞지 않고 멈춤.

  python -m utils_local.physbench.vrepa_gen gen --model_path ckpt/original_ckpt/ours/CogVideoX-5b [--lora_path <dir>] \
      --prompts prompts.txt --out_videos <results/<arm>> --record_dir <record/<arm>> [--batch_size 1] [--limit 0]
  python -m utils_local.physbench.vrepa_gen captions --prompts prompts.txt --suffix "" --out <csv>   (작가 공개 영상 이름용: 공식 파일 이름 <stem><suffix>.mp4)
출력: <out_videos>/v<hash>_s<seed>.mp4, <record_dir>/{gen_conf.json, timing.csv (video, sec, peak_vram_mib, batch, finished_utc), captions.csv (video, caption),
  prompts_used.csv (video, stem, caption, prompt = 실제로 넣은 긴 prompt)}.
이어 하기: mp4 가 있으면 건너뜀 (tmp → rename 이라 있으면 끝난 것). gen_conf.json 이 이번 설정과 다르면 섞지 않고 멈춤 (exit 2). Ctrl-C·kill = 중단 (exit 130).
"""
import argparse
import csv
import hashlib
import json
import os
import signal
import sys
from utils_local.common.baselines import baseline_dir, wrapper_compat
import time

from utils_local.common import video_out as VO

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OFFICIAL = baseline_dir("VideoREPA", "inference")   # BASELINES_ROOT > ROOT/baselines > ROOT/../baselines > utils_local/third_party (common/baselines.py)
LORA_NAME = "pytorch_lora_weights.safetensors"          # generate.py:164


def official_stem(caption):
    """generate.py:222 의 파일 이름 (확장자 없이)."""
    return "_".join(caption.rstrip(".").split(" "))


def eval_caption(line):
    """evaluation/videophy/generate_csv.py:13 의 caption."""
    return line.strip().split(".")[0]


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]          # generate.py:136·138


def load_prompts(prompts, videophy_txt, detailed_txt, limit=0):
    """prompts 파일의 각 줄 (VideoPhy 짧은 caption) → (stem, eval caption, 긴 prompt). 긴 prompt = videophy_detailed.txt 의 같은 줄 번호."""
    short, long_ = read_lines(videophy_txt), read_lines(detailed_txt)
    if len(short) != len(long_):                            # generate.py:220
        raise SystemExit(f"[vrepa_gen] {videophy_txt} ({len(short)}) 와 {detailed_txt} ({len(long_)}) 의 줄 수가 다름")
    idx = {}
    for i, s in enumerate(short):
        idx.setdefault(s, i)
    want = read_lines(prompts)
    miss = [p for p in want if p not in idx]
    if miss:
        raise SystemExit(f"[vrepa_gen] VideoPhy prompt 목록 ({videophy_txt}) 에 없는 줄 {len(miss)} 개 (예 {miss[:2]})")
    if limit:
        want = want[:limit]
    out, seen = [], set()
    for p in want:
        st = official_stem(p)
        if st in seen:
            raise SystemExit(f"[vrepa_gen] 같은 파일 이름이 두 번: {st}")
        seen.add(st)
        out.append((st, eval_caption(p), long_[idx[p]]))
    if not out:
        raise SystemExit(f"[vrepa_gen] prompt 가 없음 ({prompts})")
    return out


def sha_file(path, bs=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def hf_etag(d, rel):
    """snapshot_download 기록 (.cache/huggingface/download/<rel>.metadata: commit, etag (LFS 면 sha256), 시각) 의 commit·etag."""
    m = os.path.join(d, ".cache", "huggingface", "download", rel + ".metadata")
    if not os.path.exists(m):
        return "-"
    ls = open(m).read().split("\n")
    return f"{ls[0][:12]}/{ls[1] if len(ls) > 1 else ''}"


def ckpt_fp(d):
    """모델 폴더 지문: 파일마다 상대 경로·크기·mtime_ns·HF commit/etag (수십 GB 내용 hash 대신; 파일을 바꾸면 mtime 이 바뀜)."""
    items = []
    for r, _, fs in os.walk(d):
        if ".cache" in r.split(os.sep):
            continue
        for f in sorted(fs):
            if f.endswith(".lock"):
                continue
            p = os.path.join(r, f); st = os.stat(p); rel = os.path.relpath(p, d)
            items.append(f"{rel}:{st.st_size}:{st.st_mtime_ns}:{hf_etag(d, rel)}")
    return hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()[:16]


def gen_conf(a):
    lora = os.path.join(a.lora_path, LORA_NAME) if a.lora_path else None
    code = "".join(sha_file(os.path.join(OFFICIAL, f))[:16] for f in ("generate.py", os.path.join("models", "cogvideox_align.py")))
    return {"model_path": os.path.abspath(a.model_path), "model_fp": ckpt_fp(a.model_path),
            "lora_sha256": sha_file(lora) if lora else None, "lora_scale": (a.lora_alpha / a.lora_rank) if lora else None,
            "height": a.height, "width": a.width, "num_frames": a.num_frames, "steps": a.steps, "guidance": a.guidance,
            "use_dynamic_cfg": True, "seed": a.seed, "fps": a.fps, "upsampled": a.upsampled, "dtype": "bfloat16",
            "scheduler": "CogVideoXDPMScheduler(trailing)", "official_code": code,
            "prompt_src": [sha_file(a.videophy_txt)[:16], sha_file(a.detailed_txt)[:16]],
            "encoder": "ffmpeg libx264 crf 23 yuv420p" if a.encoder == "ffmpeg" else "cv2 (diffusers export_to_video)",
            "ffmpeg": ffmpeg_version(a.ffmpeg) if a.encoder == "ffmpeg" else None,
            "wrapper_sha": sha_file(os.path.abspath(__file__))[:16], "versions": lib_versions()}


def lib_versions():
    from importlib.metadata import version
    return {k: version(k) for k in ("torch", "diffusers", "transformers", "peft", "accelerate", "opencv-python")
            if _has(k)}


def _has(k):
    from importlib.metadata import PackageNotFoundError, version
    try:
        version(k); return True
    except PackageNotFoundError:
        return False


def ffmpeg_version(ff):
    import subprocess
    try:
        return subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    except OSError:
        return None


def migrate_wrapper_sha(record_dir, conf):
    """이 record 폴더와 같은 영상 폴더를 쓰는 다른 실행 (VO.peer_records) 의 gen_conf.json 이 wrapper_sha 만 다르고 그 값이
    검증된 (바로 전 판, 이번 판) 짝 (common/baselines.py WRAPPER_COMPAT; 차이 = 공식 repo 경로 줄) 이면 이번 판 값으로 갈아씀."""
    for d in [record_dir] + VO.peer_records(record_dir):
        p = os.path.join(d, "gen_conf.json")
        if not os.path.isfile(p):
            continue
        old = json.load(open(p))
        diff = {k for k in set(old) | set(conf) if old.get(k) != conf.get(k)}
        if diff == {"wrapper_sha"} and wrapper_compat("vrepa_gen.py", old.get("wrapper_sha"), conf["wrapper_sha"]):
            print(f"[vrepa_gen] {p}: wrapper_sha {old['wrapper_sha']} = 경로 줄만 다른 바로 전 판 → {conf['wrapper_sha']}", flush=True)
            tmp = p + ".tmp"
            json.dump({**old, "wrapper_sha": conf["wrapper_sha"]}, open(tmp, "w"), indent=1)
            os.replace(tmp, p)


def check_conf(path, conf):
    if os.path.exists(path):
        old = json.load(open(path))
        diff = {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v}
        if diff:
            print(f"[vrepa_gen] {path} 이 이번 설정과 다름 (섞지 않음): {diff}", flush=True)
            raise SystemExit(2)
    else:
        tmp = path + ".tmp"
        json.dump(conf, open(tmp, "w"), indent=1)
        os.replace(tmp, path)


def write_csv(path, header, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    os.replace(tmp, path)


def video_ok(path, n, w, h):
    """mp4 를 cv2 로 열어 frame 수·크기가 맞는지 (중간에 끊긴 파일·다른 설정의 파일을 거름)."""
    import cv2
    c = cv2.VideoCapture(path)
    try:
        if not c.isOpened():
            return False
        k = 0
        while True:
            ok, fr = c.read()
            if not ok:
                break
            if fr.shape[:2] != (h, w):
                return False
            k += 1
        return k == n
    finally:
        c.release()


def write_ffmpeg(ffmpeg, frames, out, fps):
    import subprocess
    hh, ww = frames[0].shape[:2]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ww}x{hh}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-f", "mp4", out]
    p = subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames))
    if p.returncode:
        raise SystemExit(f"[vrepa_gen] ffmpeg 실패 ({p.returncode}): {out}")


def video_name(stem, suffix):
    """공식 파일 이름 (작가 공개 영상의 captions 용). 우리가 생성한 영상은 video_file."""
    return f"{stem}{suffix}.mp4"


def gen_prompt(item, upsampled=1):
    """load_prompts 의 한 항목 → 실제로 pipeline 에 넣는 글 (generate.py:231–251)."""
    return item[2] if upsampled else item[1]


def video_file(item, seed, upsampled=1):
    """생성 영상 파일 이름: 생성 prompt 글의 hash + seed (목록이 달라도 같은 글·seed 면 같은 파일)."""
    return VO.video_id(gen_prompt(item, upsampled), seed) + ".mp4"


def build_pipe(a):
    import torch
    sys.path.insert(0, OFFICIAL)
    from models.cogvideox_align import CogVideoXPipelineAlign, CogVideoXTransformer3DModelAlign   # generate.py:151
    from diffusers import CogVideoXDPMScheduler
    dtype = torch.bfloat16                                                                       # generate.py:140
    tr = CogVideoXTransformer3DModelAlign.from_pretrained(a.model_path, subfolder="transformer", align_layer=18, align_dims=[768],
                                                          projector_dim=2048, torch_dtype=dtype).to(dtype)   # generate.py:157
    if not isinstance(tr, CogVideoXTransformer3DModelAlign):
        raise SystemExit("[vrepa_gen] transformer 가 CogVideoXTransformer3DModelAlign 이 아님")
    # diffusers 0.35 는 checkpoint 에 없는 VideoREPA 정렬 head (projectors·downsampler_cogvideo_output; 학습 때만 쓰고 영상 출력에는 안 쓰임)
    # 를 meta 로 남김 → CPU 에 실제 tensor 로 만들고 기본 초기화 (공식 env 에서는 새로 초기화된 값; 출력 noise_pred 에 영향 없음).
    for mod in (tr.projectors, tr.downsampler_cogvideo_output):
        if any(p.device.type == "meta" for p in mod.parameters()):
            mod.to_empty(device="cpu")
            for m in mod.modules():
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
            mod.to(dtype)
    bad = [n for n, p in tr.named_parameters() if p.device.type == "meta"]
    if bad:
        raise SystemExit(f"[vrepa_gen] meta 로 남은 가중치 {len(bad)} 개 (예 {bad[:3]})")
    pipe = CogVideoXPipelineAlign.from_pretrained(a.model_path, transformer=tr, torch_dtype=dtype)
    if a.lora_path:                                                                              # generate.py:163–171
        pipe.load_lora_weights(a.lora_path, weight_name=LORA_NAME, adapter_name="test_1")
        pipe.fuse_lora(components=["transformer"], lora_scale=a.lora_alpha / a.lora_rank)
        pipe.transformer.to(dtype)
        print("[vrepa_gen] lora loaded + fused (scale %.4f)" % (a.lora_alpha / a.lora_rank), flush=True)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")   # generate.py:173
    if a.offload == "model":
        pipe.enable_model_cpu_offload()
    elif a.offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to("cuda")                                                                          # generate.py:175
    pipe.vae.enable_slicing()                                                                    # generate.py:176–177
    pipe.vae.enable_tiling()
    return pipe


def cmd_gen(a):
    items = load_prompts(a.prompts, a.videophy_txt, a.detailed_txt, a.limit)
    os.makedirs(a.out_videos, exist_ok=True); os.makedirs(a.record_dir, exist_ok=True)
    cf = os.path.join(a.record_dir, "gen_conf.json")
    if a.encoder == "ffmpeg" and not (a.ffmpeg and os.access(a.ffmpeg, os.X_OK)):
        raise SystemExit(f"[vrepa_gen] ffmpeg 실행 파일 없음: {a.ffmpeg!r} (--encoder cv2 로 바꾸면 gen_conf 가 달라짐)")
    name = lambda it: video_file(it, a.seed, a.upsampled)
    names = [name(it) for it in items]
    if len(set(names)) != len(names):
        raise SystemExit(f"[vrepa_gen] 목록에 같은 생성 prompt 가 둘 이상 있음 (영상 이름이 겹침): {a.prompts}")
    conf = gen_conf(a)
    migrate_wrapper_sha(a.record_dir, conf)   # 경로 줄만 다른 바로 전 판의 기록 (자기·같은 영상 폴더의 다른 실행)
    VO.check_shared(a.record_dir, a.out_videos, [n[:-4] for n in names], conf, "vrepa_gen", flat=True)   # 다른 prompt 수의 실행과 같은 폴더: 조건이 같으면 이어 쓰고, 다르면 섞지 않고 멈춤
    check_conf(cf, conf)
    write_csv(os.path.join(a.record_dir, "captions.csv"), ["video", "caption"], [(name(it), it[1]) for it in items])
    write_csv(os.path.join(a.record_dir, "prompts_used.csv"), ["video", "stem", "caption", "prompt"], [(name(it), it[0], it[1], gen_prompt(it, a.upsampled)) for it in items])
    todo = []
    for it in items:
        f = os.path.join(a.out_videos, name(it))
        if not os.path.exists(f):
            todo.append(it)
        elif not video_ok(f, a.num_frames, a.width, a.height):
            raise SystemExit(f"[vrepa_gen] 끝난 것으로 보이는 {f} 가 {a.num_frames} frame {a.width}×{a.height} 로 읽히지 않음 (옮긴 뒤 다시)")
    print(f"[vrepa_gen] {len(items)} prompt, 남은 {len(todo)} (batch {a.batch_size}) → {a.out_videos}", flush=True)
    if not todo:
        return 0
    import torch
    from diffusers.utils import export_to_video
    import numpy as np
    pipe = build_pipe(a)
    bad = []   # VAE decoder 출력 (clamp 전) 이 유한한지 — tiling 이면 tile 마다 불림 (Codex r2 MAJOR: np 후처리가 ±inf 를 clamp 함)
    pipe.vae.decoder.register_forward_hook(lambda m, i, o: bad.append(not bool(torch.isfinite(o if torch.is_tensor(o) else o[0]).all())))
    tcsv = os.path.join(a.record_dir, "timing.csv")
    if not os.path.exists(tcsv):
        write_csv(tcsv, ["video", "sec", "peak_vram_mib", "batch", "finished_utc"], [])
    for i in range(0, len(todo), a.batch_size):
        chunk = todo[i:i + a.batch_size]
        prompts = [gen_prompt(it, a.upsampled) for it in chunk]                  # generate.py:231–251
        torch.cuda.reset_peak_memory_stats(); t0 = time.time(); bad.clear()
        torch.manual_seed(a.seed)                                                # generate.py:60
        if len(chunk) == 1:
            gens, prm = torch.Generator().manual_seed(a.seed), prompts[0]        # generate.py:84
        else:   # 각 sample 이 자기 generator (seed 같음) → 한 장씩 만들 때와 같은 초기 noise
            gens, prm = [torch.Generator().manual_seed(a.seed) for _ in chunk], prompts
        frames = pipe(height=a.height, width=a.width, prompt=prm, num_videos_per_prompt=1, num_inference_steps=a.steps,
                      num_frames=a.num_frames, use_dynamic_cfg=True, guidance_scale=a.guidance, generator=gens,
                      output_type="np").frames                                   # 실수 [0,1] 로 받아 NaN·inf 검사 (Codex r1 MAJOR)
        sec = (time.time() - t0) / len(chunk); peak = torch.cuda.max_memory_allocated() / 2**20
        if not bad or any(bad):
            raise SystemExit(f"[vrepa_gen] {[name(it) for it in chunk]}: VAE decode 출력에 NaN/inf (또는 decode 확인 불가) → 저장하지 않음")
        for it, fr in zip(chunk, frames):
            out = os.path.join(a.out_videos, name(it)); tmp = out[:-4] + ".tmp.mp4"
            fr = np.asarray(fr, dtype=np.float32)
            if not np.isfinite(fr).all():
                raise SystemExit(f"[vrepa_gen] {name(it)}: 생성 결과에 NaN/inf → 저장하지 않음")
            u8 = (np.clip(fr, 0, 1) * 255).round().astype(np.uint8)            # diffusers numpy_to_pil 과 같은 변환 (×255 반올림)
            if a.encoder == "ffmpeg":   # 작가 공개 영상과 같은 인코딩 (libx264 crf 23 yuv420p; 공개 mp4 의 x264 SEI 에서 확인)
                write_ffmpeg(a.ffmpeg, list(u8), tmp, a.fps)
            else:
                export_to_video(list(u8), tmp, fps=a.fps)                        # generate.py:100
            if not video_ok(tmp, a.num_frames, a.width, a.height):
                raise SystemExit(f"[vrepa_gen] 저장한 {tmp} 를 다시 읽을 수 없음")
            os.replace(tmp, out)
            with open(tcsv, "a", newline="") as f:
                csv.writer(f).writerow([os.path.basename(out), f"{sec:.1f}", f"{peak:.0f}", len(chunk), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
            print(f"[vrepa_gen] {os.path.basename(out)} {sec:.1f}s/video peak {peak:.0f} MiB", flush=True)
    return 0


def cmd_captions(a):
    items = load_prompts(a.prompts, a.videophy_txt, a.detailed_txt, a.limit)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_csv(a.out, ["video", "caption"], [(video_name(s, a.suffix), c) for s, c, _ in items])
    print(f"[vrepa_gen] captions {len(items)} → {a.out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "captions"):
        p = sp.add_parser(name)
        p.add_argument("--prompts", required=True, help="한 줄에 VideoPhy caption 하나 (videophy.txt 의 줄과 같아야 함)")
        p.add_argument("--videophy_txt", default=os.path.join(OFFICIAL, "videophy.txt"))
        p.add_argument("--detailed_txt", default=os.path.join(OFFICIAL, "videophy_detailed.txt"))
        p.add_argument("--limit", type=int, default=0)
    g = sp.choices["gen"]
    g.add_argument("--model_path", required=True); g.add_argument("--lora_path", default="", help="pytorch_lora_weights.safetensors 가 있는 폴더 (빈 값 = LoRA 없음)")
    g.add_argument("--lora_alpha", type=int, default=64); g.add_argument("--lora_rank", type=int, default=128)   # generate.py:116–117
    g.add_argument("--out_videos", required=True); g.add_argument("--record_dir", required=True)
    g.add_argument("--height", type=int, default=480); g.add_argument("--width", type=int, default=720)
    g.add_argument("--num_frames", type=int, default=49); g.add_argument("--steps", type=int, default=50)
    g.add_argument("--guidance", type=float, default=6.0); g.add_argument("--seed", type=int, default=42); g.add_argument("--fps", type=int, default=8)
    g.add_argument("--upsampled", type=int, default=1, help="1 = videophy_detailed.txt 의 긴 prompt (공식 script 의 --upsampled)")
    g.add_argument("--encoder", default="ffmpeg", choices=["ffmpeg", "cv2"]); g.add_argument("--ffmpeg", default="")
    g.add_argument("--batch_size", type=int, default=1); g.add_argument("--offload", default="model", choices=["model", "sequential", "none"])
    c = sp.choices["captions"]
    c.add_argument("--out", required=True); c.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    if a.cmd == "gen" and a.batch_size < 1:
        raise SystemExit("[vrepa_gen] --batch_size ≥ 1")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return cmd_gen(a) if a.cmd == "gen" else cmd_captions(a)
    except KeyboardInterrupt:
        print("[vrepa_gen] 중단 (신호; 같은 명령으로 이어서)", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
