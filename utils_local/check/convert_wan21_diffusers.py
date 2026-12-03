"""Wan2.1-T2V-1.3B 원본 가중치 → diffusers 폴더 (다운로드 없음, CPU). 기존 Wan code (from_pretrained subfolder) 를 그대로 쓰기 위함.

  python -m utils_local.check.convert_wan21_diffusers --src ckpt/original_ckpt/ours/Wan2.1-T2V-1.3B \
      --te_src ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers --out ckpt/original_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers [--dry_run]
부품: transformer · vae (원본 변환, 값 확인) · text_encoder · tokenizer (Wan2.2-5B 판과 값이 모두 같을 때만 복사, 다르면 멈춤) · scheduler (UniPC, flow shift 8) · model_index.json.
flow shift 8 = 원본 README 의 t2v-1.3B 명령 (--sample_shift 8) · PhysVid 공식 scheduler 와 같음.
이어 하기: 부품마다 <out>/.tmp_<부품> 에 만든 뒤 rename → 끝난 부품은 건너뜀, 끊기면 같은 명령으로 이어 감. 끊김은 "중단" (exit 130)."""
import argparse
import hashlib
import json
import os
import shutil
import signal

TRANSFORMER = dict(patch_size=(1, 2, 2), num_attention_heads=12, attention_head_dim=128, in_channels=16, out_channels=16, text_dim=4096, freq_dim=256,
                   ffn_dim=8960, num_layers=30, cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024)
MODEL_INDEX = {"_class_name": "WanPipeline", "_diffusers_version": "0.35.2", "boundary_ratio": None, "expand_timesteps": False,
               "scheduler": ["diffusers", "UniPCMultistepScheduler"], "text_encoder": ["transformers", "UMT5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"],
               "transformer": ["diffusers", "WanTransformer3DModel"], "transformer_2": [None, None], "vae": ["diffusers", "AutoencoderKLWan"]}
FLOW_SHIFT = 8.0
PARTS = ("transformer", "vae", "text_encoder", "tokenizer", "scheduler")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


T5_BLOCK = {"norm1.weight": "layer.0.layer_norm.weight", "attn.q.weight": "layer.0.SelfAttention.q.weight", "attn.k.weight": "layer.0.SelfAttention.k.weight",
            "attn.v.weight": "layer.0.SelfAttention.v.weight", "attn.o.weight": "layer.0.SelfAttention.o.weight", "norm2.weight": "layer.1.layer_norm.weight",
            "ffn.gate.0.weight": "layer.1.DenseReluDense.wi_0.weight", "ffn.fc1.weight": "layer.1.DenseReluDense.wi_1.weight", "ffn.fc2.weight": "layer.1.DenseReluDense.wo.weight",
            "pos_embedding.embedding.weight": "layer.0.SelfAttention.relative_attention_bias.weight"}


def t5_key(k):
    """Wan2.1 원본 T5 의 key → diffusers (transformers UMT5) 의 key."""
    if k == "token_embedding.weight":
        return "shared.weight"
    if k == "norm.weight":
        return "encoder.final_layer_norm.weight"
    _, n, rest = k.split(".", 2)
    return f"encoder.block.{n}.{T5_BLOCK[rest]}"


def same_t5(src, dst):
    """key 하나하나 대응시켜 값이 같은지 → 다른 key 목록 (빈 목록 = 같음)."""
    import torch
    mapped = {t5_key(k): v for k, v in src.items()}
    bad = sorted(set(mapped) ^ set(dst))
    return bad + [k for k in sorted(set(mapped) & set(dst)) if mapped[k].shape != dst[k].shape or not torch.equal(mapped[k].float(), dst[k].float())]


def file_id(path, chunk=1 << 20):
    """파일 지문: 크기 + 앞·뒤 chunk 의 sha256."""
    n = os.path.getsize(path); h = hashlib.sha256(str(n).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if n > chunk:
            f.seek(max(chunk, n - chunk)); h.update(f.read(chunk))
    return h.hexdigest()[:16]


def part_inputs(a, name):
    """부품을 만드는 입력 파일 → 지문."""
    te = lambda sub: sorted(os.path.join(a.te_src, sub, f) for f in os.listdir(os.path.join(a.te_src, sub)) if not f.startswith("."))
    files = {"transformer": [os.path.join(a.src, "diffusion_pytorch_model.safetensors")], "vae": [os.path.join(a.src, "Wan2.1_VAE.pth")],
             "text_encoder": [os.path.join(a.src, "models_t5_umt5-xxl-enc-bf16.pth")] + te("text_encoder"),
             "tokenizer": [os.path.join(a.src, "google", "umt5-xxl", "spiece.model")] + te("tokenizer"), "scheduler": te("scheduler")}[name]
    conf = {"transformer": TRANSFORMER, "scheduler": {"flow_shift": FLOW_SHIFT}}.get(name, {})
    key = lambda f: ("src/" + os.path.relpath(f, a.src)) if f.startswith(os.path.abspath(a.src) + os.sep) or f.startswith(a.src + os.sep) else ("ref/" + os.path.relpath(f, a.te_src))
    return {"files": {key(f): file_id(f) for f in files}, "conf": json.loads(json.dumps(conf))}


def check_loaded(result, what):
    if result.missing_keys or result.unexpected_keys:
        raise SystemExit(f"[convert] {what}: 빠진 key {result.missing_keys[:3]} · 남는 key {result.unexpected_keys[:3]}")


def make_transformer(a, tmp):
    import torch
    from diffusers import WanTransformer3DModel
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
    from safetensors.torch import load_file
    sd = convert_wan_transformer_to_diffusers(load_file(os.path.join(a.src, "diffusion_pytorch_model.safetensors")))
    with torch.device("meta"):
        m = WanTransformer3DModel(**TRANSFORMER)
    check_loaded(m.load_state_dict(sd, strict=False, assign=True), "transformer")
    m.save_pretrained(tmp, safe_serialization=True, max_shard_size="10GB")
    back = WanTransformer3DModel.from_pretrained(tmp, local_files_only=True).state_dict()
    if set(back) != set(sd) or any(not torch.equal(back[k], sd[k]) for k in sd):
        raise SystemExit("[convert] transformer: 저장한 값이 원본과 다름")


def make_vae(a, tmp):
    import torch
    from diffusers import AutoencoderKLWan
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
    sd = convert_wan_vae_to_diffusers(torch.load(os.path.join(a.src, "Wan2.1_VAE.pth"), map_location="cpu", weights_only=True))
    m = AutoencoderKLWan()
    check_loaded(m.load_state_dict(sd, strict=False), "vae")
    m.save_pretrained(tmp, safe_serialization=True)
    back = AutoencoderKLWan.from_pretrained(tmp, local_files_only=True).state_dict()
    if set(back) != set(sd) or any(not torch.equal(back[k], sd[k].to(back[k].dtype)) for k in sd):
        raise SystemExit("[convert] vae: 저장한 값이 원본과 다름")


def make_text_encoder(a, tmp):
    import glob
    import torch
    from safetensors.torch import load_file
    src = torch.load(os.path.join(a.src, "models_t5_umt5-xxl-enc-bf16.pth"), map_location="cpu", weights_only=True, mmap=True)
    dst = {}
    for f in sorted(glob.glob(os.path.join(a.te_src, "text_encoder", "*.safetensors"))):
        dst.update(load_file(f))
    dst = {k: v for k, v in dst.items() if k != "encoder.embed_tokens.weight"}      # shared.weight 와 같은 tensor (있으면 하나만 셈)
    bad = same_t5(src, dst)
    if bad:
        raise SystemExit(f"[convert] text_encoder: Wan2.1 원본 T5 와 Wan2.2-5B text_encoder 가 다름 ({len(bad)} key, 예 {bad[:3]}) → 복사하지 않고 멈춤")
    shutil.copytree(os.path.join(a.te_src, "text_encoder"), tmp)


def make_tokenizer(a, tmp):
    p, q = os.path.join(a.src, "google", "umt5-xxl", "spiece.model"), os.path.join(a.te_src, "tokenizer", "spiece.model")
    if sha_file(p) != sha_file(q):
        raise SystemExit("[convert] tokenizer: spiece.model 이 다름 → 복사하지 않고 멈춤")
    shutil.copytree(os.path.join(a.te_src, "tokenizer"), tmp)


def make_scheduler(a, tmp):
    with open(os.path.join(a.te_src, "scheduler", "scheduler_config.json")) as f:
        c = json.load(f)
    c["flow_shift"] = FLOW_SHIFT
    os.makedirs(tmp)
    with open(os.path.join(tmp, "scheduler_config.json"), "w") as f:
        json.dump(c, f, indent=2)


MAKE = {"transformer": make_transformer, "vae": make_vae, "text_encoder": make_text_encoder, "tokenizer": make_tokenizer, "scheduler": make_scheduler}


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def convert(a, make=MAKE, inputs=part_inputs):
    os.makedirs(a.out, exist_ok=True)
    for name in PARTS:
        final, tmp = os.path.join(a.out, name), os.path.join(a.out, ".tmp_" + name)
        want = inputs(a, name); mark = os.path.join(final, ".part.json")
        if os.path.isdir(final):
            old = json.load(open(mark)) if os.path.isfile(mark) else None
            if old != want:
                raise SystemExit(f"[convert] {name}: 이미 있는 부품의 입력 지문이 지금과 다름 → 섞지 않고 멈춤 ({final} 을 옮긴 뒤 다시)")
            print(f"[convert] {name}: 끝남, 건너뜀", flush=True)
            continue
        if os.path.isdir(tmp):
            shutil.rmtree(tmp)                  # 끊긴 실행이 남긴 임시 폴더 (이 script 가 만든 자리만)
        print(f"[convert] {name}: 만드는 중", flush=True)
        make[name](a, tmp)
        write_json(os.path.join(tmp, ".part.json"), want)
        os.rename(tmp, final)
    write_json(os.path.join(a.out, "model_index.json"), MODEL_INDEX)
    write_json(os.path.join(a.out, "SOURCE.json"), {"made_by": "utils_local/check/convert_wan21_diffusers.py", "src": os.path.basename(a.src), "text_encoder_tokenizer": os.path.basename(a.te_src),
                                                    "flow_shift": FLOW_SHIFT, "transformer_config": TRANSFORMER})
    print(f"[Done] convert_wan21_diffusers -> {a.out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--te_src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)
    need = [os.path.join(a.src, f) for f in ("diffusion_pytorch_model.safetensors", "Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/spiece.model")]
    need += [os.path.join(a.te_src, f) for f in ("text_encoder", "tokenizer/spiece.model", "scheduler/scheduler_config.json")]
    miss = [p for p in need if not os.path.exists(p)]
    if miss:
        raise SystemExit(f"[convert] 입력 없음: {miss}")
    if a.dry_run:
        for n in PARTS:
            print(f"[convert] {n}: " + ("끝남" if os.path.isdir(os.path.join(a.out, n)) else "만들 예정"))
        return 0
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return convert(a)
    except KeyboardInterrupt:
        print("[convert] 중단 (같은 명령으로 이어서)", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
