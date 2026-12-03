"""PhysVid (CVPR 2026) 공개 ckpt 로 영상 생성 — 공식 code (utils_local/third_party/PhysVid; flash-attn 이 없을 때의 SDPA 대체만 attention.py 에 더함) 를 그대로 부르는 wrapper. conda env physvid 에서 돈다.

  ① prompts: python -m utils_local.physical_aware.physvid_gen prompts --prompts <txt|csv> --vlm <VideoLLaMA3-7B> --out <gen 폴더> [--seed 42]
     caption → 7 구간 물리 설명 (긍정) · 구간별 물리 위반 설명 (부정) = 공식 LocalConditioningInferencePipeline.call_physicist 와 같은 절차. <gen>/local_prompts.jsonl
  ② gen:     python -m utils_local.physical_aware.physvid_gen gen --prompts <txt|csv> --ckpt physvid.pt --wan_root <Wan2.1-T2V-1.3B 의 부모> --out <gen 폴더> [--seed 42] [--batch_size 1]
     공식 설정 = 480×832×81, 50 step, CFG 6, flow shift 8, 16 fps, 7 구간 (configs/generate_config.yaml, tests/test_inference_single.py). <gen>/videos/<pid>_s<seed>.mp4, list.csv, gen_conf.json
     --H --W --nfe 로 작게 돌릴 수 있음 (online·SMOKE). frame 81 은 구조 (7 구간 × latent 3 = 21) 라 고정.
     --videos_dir <results/<prompt_name>> 이면 mp4 를 거기에 v<sha256(caption) 앞 12>_s<seed>.mp4 로 바로 씀 (list.csv·gen_conf 는 <gen>; 다른 prompt 수의 실행과 함께 쓰는 폴더, common/video_out.py).
  ③ finish:  python -m utils_local.physical_aware.physvid_gen finish --out <gen 폴더> --videos_dir <results 폴더> --captions <captions.csv>   (list.csv 의 영상만 확인·평가 caption 목록)
     --results <폴더> = 옛 방식 (<gen>/videos 의 영상을 복사).
①·② 를 나눈 이유: VLM 과 생성 모델을 GPU 에 같이 올리지 않기 위함. VLM 은 공식 generate 가 한 caption 씩이라 ① 은 batch 가 없고, ② 는 --batch_size.
이어 하기: ① prompt 마다 jsonl 에 바로 기록, ② video 마다 tmp → rename. 끝난 prompt·video 는 건너뜀. 조건 (conf) 이 다르면 섞지 않고 멈춤. SIGTERM·Ctrl-C = "중단" (exit 130)."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile

from utils_local.common import video_out as VO
from utils_local.common.baselines import baseline_dir

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OFFICIAL = baseline_dir("PhysVid")   # common/baselines.py
H, W, T, NFE, CFG, FPS, NUM_BLOCKS, FRAMES_PER_BLOCK = 480, 832, 81, 50, 6.0, 16, 7, 3
LATENT_T, LATENT_C = 21, 16
WAN_NAME = "Wan2.1-T2V-1.3B"
MAX_TRIES = 8
VLM_ATTN = "sdpa"       # 공식은 flash_attention_2 이지만 flash-attn 공개 wheel 이 이 서버의 glibc 2.31 에서 안 읽힘. 같은 attention 식의 다른 구현


def read_prompts(path):
    """jepa_reward.gen.read_prompts 와 같은 번호 규칙 (env physvid 에 그 module 의존성을 들이지 않으려고 따로 둠)."""
    if path.endswith(".csv"):
        with open(path, newline="", encoding="utf-8") as f:
            out = [(r.get("id") or f"p{i:02d}", r["prompt"]) for i, r in enumerate(csv.DictReader(f))]
    else:
        with open(path, encoding="utf-8") as f:
            lines = [x.strip() for x in f if x.strip() and not x.strip().startswith("#")]
        out = [(f"p{i:02d}", x) for i, x in enumerate(lines)]
    bad = [p for p, _ in out if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", p) or ".." in p]
    if bad:
        raise SystemExit(f"[physvid_gen] prompt id 는 파일 이름 하나여야 함: {bad[:3]}")
    if len({p for p, _ in out}) != len(out):
        raise SystemExit(f"[physvid_gen] prompt id 가 겹침: {path}")
    return out


def sha_file(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n]


def official_negative(official=OFFICIAL):
    """공식 configs/generate_config.yaml 의 negative_prompt."""
    with open(os.path.join(official, "configs", "generate_config.yaml"), encoding="utf-8") as f:
        m = re.search(r"^negative_prompt:\s*'(.*)'\s*$", f.read(), re.M)
    if not m:
        raise SystemExit("[physvid_gen] 공식 generate_config.yaml 에 negative_prompt 가 없음")
    return m.group(1)


def file_id(path, chunk=1 << 20):
    """파일 내용 지문: 크기 + 앞·뒤 chunk 의 sha256."""
    n = os.path.getsize(path); h = hashlib.sha256(str(n).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if n > chunk:
            f.seek(max(chunk, n - chunk)); h.update(f.read(chunk))
    return h.hexdigest()[:16]


def write_json(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def check_conf(path, conf):
    """같은 폴더에 다른 조건의 결과를 섞지 않음."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        if old != conf:
            raise SystemExit(f"[physvid_gen] {path} 의 조건이 다름: { {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} } → 다른 폴더로")
    write_json(path, conf)


def read_jsonl(path):
    """끝난 줄만 읽음 (쓰다 끊긴 마지막 줄은 버림). → {id: row}"""
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                done[r["id"]] = r
    return done


def trim_partial(path):
    """쓰다 끊긴 마지막 줄을 지움 (뒤에 이어 쓸 줄과 붙지 않게)."""
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        data = f.read()
    keep = data[:data.rfind(b"\n") + 1]
    if len(keep) != len(data):
        with open(path + ".tmp", "wb") as f:
            f.write(keep)
        os.replace(path + ".tmp", path)


def negative_of(response, negative):
    """공식 call_physicist: 부정 문장에서 긍정 문장과 겹치는 문장을 뺌."""
    pos = set(response.strip(".").split(". "))
    s = ". ".join(dict.fromkeys(x for x in negative.strip(".").split(". ") if x not in pos))      # 공식은 set (순서 무작위) → 원문 순서로 고정
    return s + "." if s.strip() else ""


def physicist(provider, caption, tries=MAX_TRIES):
    """caption → (긍정 7 구간, 부정 7 구간, 시도 횟수). VLM 답이 JSON 이 아니면 (공식은 None) 다시 시도."""
    if not caption.strip():
        return [""] * NUM_BLOCKS, [""] * NUM_BLOCKS, 0
    for k in range(1, tries + 1):
        pos = provider.create_local_prompts(caption)
        if not isinstance(pos, list) or len(pos) != NUM_BLOCKS:
            continue
        neg = []
        for r in pos:
            n = "" if not r.strip() else provider.create_local_prompts(r, negative=True)
            if not isinstance(n, str):
                neg = None
                break
            neg.append(negative_of(r, n) if r.strip() else "")
        if neg is not None:
            return pos, neg, k
    raise SystemExit(f"[physvid_gen] VLM 이 {tries} 번 모두 올바른 답을 내지 못함: {caption!r}")


def workspace(wan_root=None, official=OFFICIAL):
    """공식 code 는 cwd 기준 상대 경로 (physvid/models/*.txt, wan_models/<이름>/) 를 읽음 → 임시 폴더에 연결만 만들어 cwd 로 씀 (결과 폴더 밖)."""
    ws = tempfile.mkdtemp(prefix="physvid_ws_", dir=os.environ.get("TMPDIR") or None)
    os.symlink(os.path.join(official, "physvid"), os.path.join(ws, "physvid"))
    if wan_root:
        os.makedirs(os.path.join(ws, "wan_models"))
        os.symlink(os.path.join(os.path.abspath(wan_root), WAN_NAME), os.path.join(ws, "wan_models", WAN_NAME))
    return ws


def cmd_prompts(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    prompts = read_prompts(a.prompts)
    os.makedirs(a.out, exist_ok=True)
    jl = os.path.join(a.out, "local_prompts.jsonl")
    files = {n: sha_file(os.path.join(OFFICIAL, "physvid", "models", n)) for n in ("prompt_novideo.txt", "negative_prompt_v2.txt")}
    check_conf(os.path.join(a.out, "local_prompts_conf.json"), {"vlm": json.load(open(os.path.join(a.vlm, "SOURCE.json"))).get("revision"), "instructions": files, "seed": a.seed,
                                                                "max_tries": MAX_TRIES, "code": sha_file(os.path.join(OFFICIAL, "physvid", "models", "physics_observer.py"))})
    trim_partial(jl)
    done = read_jsonl(jl)
    todo = [(i, p, c) for i, (p, c) in enumerate(prompts) if p not in done or done[p]["caption"] != c]
    print(f"[physvid_gen] prompts: {len(prompts) - len(todo)} done, {len(todo)} to do -> {jl}", flush=True)
    if not todo:
        return 0
    ws = workspace()
    os.chdir(ws)
    sys.path.insert(0, OFFICIAL)
    from physvid.models.physics_observer import LocalPromptGeneratorFromGlobalCaption as Provider
    model = AutoModelForCausalLM.from_pretrained(a.vlm, trust_remote_code=True, device_map=None, torch_dtype=torch.bfloat16, attn_implementation=VLM_ATTN, local_files_only=True)
    processor = AutoProcessor.from_pretrained(a.vlm, trust_remote_code=True, local_files_only=True)
    provider = Provider(model=model, processor=processor)
    with open(jl, "a", encoding="utf-8") as f:
        for i, pid, caption in todo:
            torch.manual_seed(a.seed + int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16))   # VLM 은 do_sample (공식 temperature 0.3): prompt id 마다 seed 고정 (목록 순서와 무관)
            pos, neg, k = physicist(provider, caption)
            f.write(json.dumps({"id": pid, "caption": caption, "pos": pos, "neg": neg, "tries": k}, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
            print(f"[physvid_gen] prompts {pid} 끝 (시도 {k})", flush=True)
    shutil.rmtree(ws, ignore_errors=True)
    return 0


def batches(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def latent_shape(h, w):
    if h % 16 or w % 16:
        raise SystemExit(f"[physvid_gen] H·W 는 16 의 배수 (지금 {h}, {w})")
    return LATENT_T, LATENT_C, h // 8, w // 8


def gen_conf(a, negative, prompts, cache):
    wan_dir = os.path.join(a.wan_root, WAN_NAME)
    wan_fp = {f: file_id(os.path.join(wan_dir, f)) for f in ("diffusion_pytorch_model.safetensors", "Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth")}
    plan = hashlib.sha256(json.dumps([[p, c, cache[p]["pos"], cache[p]["neg"]] for p, c in prompts], ensure_ascii=False).encode()).hexdigest()[:16]    # prompt·구간 prompt 가 바뀌면 옛 영상을 쓰지 않음
    return {"official_method": "physvid", "ckpt_fp": file_id(a.ckpt), "wan_fp": wan_fp, "prompts_fp": plan, "lora_sha": None, "rank": None, "H": a.H, "W": a.W, "T": T, "nfe": a.nfe, "guidance": CFG, "fps": FPS,
            "flow_shift": 8.0, "num_blocks": NUM_BLOCKS, "seed": a.seed, "negative_sha": hashlib.sha256(negative.encode()).hexdigest()[:16], "max_sequence_length": 512}


def cmd_gen(a):
    import torch
    prompts = read_prompts(a.prompts)
    negative = official_negative()
    latent = latent_shape(a.H, a.W)
    os.makedirs(a.videos_dir or os.path.join(a.out, "videos"), exist_ok=True); os.makedirs(a.out, exist_ok=True)
    cache = read_jsonl(os.path.join(a.out, "local_prompts.jsonl"))
    miss = [p for p, c in prompts if p not in cache or cache[p]["caption"] != c]
    if miss:
        raise SystemExit(f"[physvid_gen] 구간 prompt 가 없음 (prompts 를 먼저): {miss[:5]}")
    conf = gen_conf(a, negative, prompts, cache)
    names = {p: VO.video_id(c, a.seed) if a.videos_dir else f"{p}_s{a.seed}" for p, c in prompts}
    if len(set(names.values())) != len(names):
        raise SystemExit(f"[physvid_gen] 목록에 같은 prompt 글이 둘 이상 있음 (영상 이름이 겹침): {a.prompts}")
    vid = names.__getitem__
    mp4 = lambda p: VO.video_path(a.out, a.videos_dir, vid(p))
    VO.check_shared(a.out, a.videos_dir, names.values(), conf, "physvid_gen")
    check_conf(os.path.join(a.out, "gen_conf.json"), conf)
    lp = os.path.join(a.out, "list.csv")
    with open(lp + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"])
        for p, c in prompts:
            w.writerow([VO.list_entry(a.out, a.videos_dir, vid(p)), p, a.seed, c])
    os.replace(lp + ".tmp", lp)
    todo = [(p, c) for p, c in prompts if not os.path.exists(mp4(p))]
    print(f"[physvid_gen] gen: {len(prompts) - len(todo)} done, {len(todo)} to do -> {a.out}", flush=True)
    if not todo:
        return 0
    ws = workspace(a.wan_root)
    os.chdir(ws)
    sys.path.insert(0, OFFICIAL)
    import numpy as np
    import physvid.inference as I
    from diffusers.utils import export_to_video
    I.LocalPromptGeneratorFromGlobalCaption = lambda *x, **k: None      # 구간 prompt 는 ① 의 기록을 씀 (VLM 을 GPU 에 올리지 않음)

    class Pipe(I.LocalConditioningInferencePipeline):
        queue = []                                      # 이번 batch 의 prompt 순서 (같은 caption 이 다른 id 로 있어도 자기 구간 prompt 를 씀)

        def call_physicist(self, caption):
            r = self.queue.pop(0)
            if r["caption"] != caption:
                raise SystemExit(f"[physvid_gen] 구간 prompt 순서가 어긋남: {caption!r}")
            return r["pos"], r["neg"]

    class Cfg:
        model_name = "local_conditioning_wan"; num_frame_per_block = FRAMES_PER_BLOCK; num_blocks = NUM_BLOCKS; num_inference_steps = a.nfe
        guidance_scale = CFG; negative_prompt = negative
    dev = torch.device("cuda", torch.cuda.current_device())
    pipe = Pipe(Cfg, device=dev, dtype=torch.bfloat16)
    pipe.generator.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["generator"], strict=True)      # 공식 generate_paired_samples.py 와 같음
    pipe = pipe.to(device=dev, dtype=torch.bfloat16)
    pipe.generator.seq_len = latent[0] * (latent[2] // 2) * (latent[3] // 2)      # 공식 값 32760 = 480×832; 작은 해상도에서 빈 token 을 채우지 않게
    for chunk in batches(todo, a.batch_size):
        pipe.queue = [cache[p] for p, _ in chunk]
        pipe.unconditional_dict = None                  # 공식 code 는 첫 batch 크기로 고정해 두므로 batch 마다 다시 만듦
        noise = torch.cat([torch.randn((1,) + latent, generator=torch.Generator(dev).manual_seed(a.seed), dtype=torch.bfloat16, device=dev) for _ in chunk])
        with torch.no_grad():
            out = pipe.inference(noise=noise, text_prompts=[c for _, c in chunk]).permute(0, 1, 3, 4, 2).cpu().float().numpy()
        for (p, _), video in zip(chunk, out):
            if not np.isfinite(video).all():
                raise SystemExit(f"[physvid_gen] {p}: 영상에 NaN·Inf 가 있어 저장하지 않음")
            final = mp4(p)
            export_to_video(video, final + ".tmp.mp4", fps=FPS)
            os.replace(final + ".tmp.mp4", final)
            print(f"[physvid_gen] gen {vid(p)} 끝", flush=True)
    shutil.rmtree(ws, ignore_errors=True)
    return 0


def cmd_finish(a):
    """list.csv 의 영상이 모두 있는지 보고 평가용 captions.csv (video, caption) 를 씀 (이번 prompt 목록만; 폴더에 다른 영상이 더 있어도 보지 않음).
    --videos_dir = 영상이 이미 그 폴더에 있음 (복사 없음), --results = 옛 방식 (<gen>/videos → results 복사)."""
    if not a.videos_dir and not a.results:
        raise SystemExit("[physvid_gen] finish: --videos_dir 또는 --results 가 필요함")
    with open(os.path.join(a.out, "list.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    src = lambda r: os.path.join(a.videos_dir, os.path.basename(r["video"])) if a.videos_dir else os.path.join(a.out, r["video"])
    miss = [r["video"] for r in rows if not os.path.isfile(src(r))]
    if miss:
        raise SystemExit(f"[physvid_gen] 영상이 없음: {miss[:5]}")
    if a.results and a.results != a.videos_dir:
        os.makedirs(a.results, exist_ok=True)
        for r in rows:
            dst = os.path.join(a.results, os.path.basename(r["video"]))
            shutil.copy2(src(r), dst + ".tmp"); os.replace(dst + ".tmp", dst)
    os.makedirs(os.path.dirname(a.captions), exist_ok=True)
    cap = {r["prompt_id"]: r["prompt"] for r in rows}
    if a.eval_captions:                                 # 생성 글과 평가 caption 이 다를 때 (CogVideoX 의 VideoPhy-2 = 긴 prompt 로 생성, 공식 caption 으로 평가)
        with open(a.eval_captions, newline="", encoding="utf-8") as f:
            cap = {r["id"]: r["caption"] for r in csv.DictReader(f)}
    with open(a.captions + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["video", "caption"])
        for r in rows:
            c = cap[r["prompt_id"]]; w.writerow([os.path.basename(r["video"]), c.rstrip(".") + "." if a.caption_period else c])
    os.replace(a.captions + ".tmp", a.captions)
    print(f"[physvid_gen] finish: 영상 {len(rows)} 개 → {a.videos_dir or a.results}", flush=True)
    return 0


def parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts"); p.add_argument("--prompts", required=True); p.add_argument("--vlm", required=True); p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=42)
    g = sub.add_parser("gen"); g.add_argument("--prompts", required=True); g.add_argument("--ckpt", required=True); g.add_argument("--wan_root", required=True); g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=42); g.add_argument("--batch_size", type=int, default=1)
    g.add_argument("--videos_dir", default="", help="mp4 를 여기에 바로 씀 (이름 = prompt 글의 hash; 없으면 <out>/videos). list·conf 는 --out")
    g.add_argument("--H", type=int, default=H); g.add_argument("--W", type=int, default=W); g.add_argument("--nfe", type=int, default=NFE)
    f = sub.add_parser("finish"); f.add_argument("--out", required=True); f.add_argument("--captions", required=True)
    f.add_argument("--videos_dir", default="", help="영상이 있는 폴더 (gen --videos_dir 과 같은 값; 복사 없음)"); f.add_argument("--results", default="", help="옛 방식: <out>/videos 의 영상을 이 폴더로 복사")
    f.add_argument("--eval_captions", default="", help="id,caption csv (없으면 생성 글을 그대로 평가 caption 으로)")
    f.add_argument("--caption_period", type=int, default=0, help="1 = 평가 caption 끝 마침표 하나 (공식 VIDEOPHY2/generate_csv.py)")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    for k in ("prompts", "vlm", "ckpt", "wan_root", "out", "results", "captions", "videos_dir"):
        if getattr(a, k, None):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return {"prompts": cmd_prompts, "gen": cmd_gen, "finish": cmd_finish}[a.cmd](a)
    except KeyboardInterrupt:
        print("[physvid_gen] 중단 (같은 명령으로 이어서)", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
