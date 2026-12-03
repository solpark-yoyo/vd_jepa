"""[motive] full FT transformer 로 생성: utils_local.jepa_reward.gen 을 그대로 부르되 pipeline 의 transformer 만 바꿔 끼움 (gen.py 는 고치지 않음).

  python -m utils_local.motive.gen_ft --transformer <finetune --mode full 의 <out>/transformer> --ckpt <Wan2.2-TI2V-5B-Diffusers> \
      --prompts <txt|csv> --out <dir> [gen.py 의 다른 인자 전부 그대로: --videos_dir --H --W --T --nfe --fps --n_seeds --seed0 --batch_size --num_gpus …]

하는 것 (gen.main 안의 이름을 이 process 안에서만 바꿈):
  - wan.load_pipeline: 원래 함수를 그대로 부르되, 그 안의 diffusers.WanPipeline.from_pretrained 에 transformer=<--transformer 에서 읽은
    WanTransformer3DModel (bf16, local_files_only)> 를 넣음 → VAE·T5·scheduler 는 --ckpt, transformer 만 FT 판. LoRA·offload·to(device) 는
    원래 함수가 그 뒤에 함 (= 바꿔 끼운 transformer 에 적용).
  - gen.gen_conf: 원래 조건 + "ft_transformer_fp" (= full_fp(--transformer): 폴더 안 파일마다 상대 경로·크기·**전체 sha256** 의 hash;
    Codex r2 — 앞뒤 일부만 보는 wan.ckpt_fp 대신. 수 GB 를 실행마다 다시 읽지 않게 workdir/_cache/gen_ft_sha/<realpath hash>.json 에
    (realpath, 크기, mtime_ns) → sha 를 기억; Codex r3 — 입력 폴더에는 쓰지 않음) → 다른 FT ckpt 로 만든 옛 영상·latent 를
    이어 하기로 쓰지 않음 (gen 이 gen_conf.json 이 다르면 멈춤). --transformer 없이 gen.py 로 만든 폴더도 조건이 달라 멈춤.
  - --num_gpus N (> 1): gen 은 worker 를 `python -m utils_local.jepa_reward.gen` 으로 다시 부름 (multi_gpu.run_on_gpus) → 그대로면 worker 가
    바꿔 끼우기를 잃음. 그래서 이 process 의 MG.run_on_gpus 를 감싸 module 을 utils_local.motive.gen_ft 로, 인자에 --transformer 를 다시 붙임
    (worker 도 이 파일을 거쳐 같은 transformer·같은 gen_conf).
  - --adopt_legacy 는 금지 (gen_conf 없는 옛 폴더를 FT 출처 확인 없이 채택하게 되므로; Codex r1).
"""
import argparse
import contextlib
import os
import sys

GEN_MODULE = "utils_local.jepa_reward.gen"
SELF_MODULE = "utils_local.motive.gen_ft"
FP_KEY = "ft_transformer_fp"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def cache_path(tdir):
    """sha cache 자리 = workdir/_cache/gen_ft_sha/<sha256(realpath) 앞 16>.json (입력 ckpt 폴더에는 쓰지 않음). env GEN_FT_SHA_CACHE 로 바꿈 (시험)."""
    import hashlib
    base = os.environ.get("GEN_FT_SHA_CACHE") or os.path.join(ROOT, "workdir", "_cache", "gen_ft_sha")
    from utils_local.motive.outpath import check_out
    check_out(base, "gen_ft")                                           # cache 도 ROOT/workdir 아래만 (Codex r4)
    return os.path.join(base, hashlib.sha256(os.path.realpath(tdir).encode()).hexdigest()[:16] + ".json")


def split_argv(argv):
    """--transformer <dir> (또는 --transformer=<dir>) 를 떼어 냄 → (dir, gen 에 넘길 나머지)."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--transformer", required=True, help="WanTransformer3DModel save_pretrained 폴더 (config.json + 가중치)")
    ap.add_argument("--adopt_legacy", default="0")
    a, rest = ap.parse_known_args(argv)
    if a.adopt_legacy != "0":                                         # gen_conf 없는 옛 폴더는 FT 출처를 알 수 없음 (Codex r1)
        raise SystemExit("[gen_ft] --adopt_legacy 는 쓰지 않음 (옛 영상의 FT transformer 를 확인할 수 없음)")
    return os.path.abspath(a.transformer), rest


def full_fp(tdir):
    """transformer 폴더 지문 = sha256(json[[상대 경로, 크기, 전체 sha256] …]) 앞 16 자. 숨김 파일 (점) 은 뺌.
    전체 sha 는 (realpath, 크기, mtime_ns) 가 같으면 cache_path(tdir) 의 값을 다시 씀 (process 안은 common.content_sha 의 기억)."""
    import hashlib
    import json
    from utils_local.motive.common import content_sha
    cp = cache_path(tdir)
    try:
        cache = json.load(open(cp))
    except (OSError, ValueError):
        cache = {}
    items, changed = [], False
    for dp, dn, fn in os.walk(tdir):
        dn[:] = sorted(d for d in dn if not d.startswith("."))
        for f in sorted(fn):
            if f.startswith("."):
                continue
            q = os.path.join(dp, f); rel = os.path.relpath(q, tdir); st = os.stat(q)
            key = [os.path.realpath(q), st.st_size, st.st_mtime_ns]
            c = cache.get(rel)
            if not (isinstance(c, dict) and c.get("key") == key and isinstance(c.get("sha256"), str)):
                c = {"key": key, "sha256": content_sha(q)}; cache[rel] = c; changed = True
            items.append([rel, st.st_size, c["sha256"]])
    if not items:
        raise SystemExit(f"[gen_ft] transformer 폴더가 비었음: {tdir}")
    for rel in [r for r in cache if r not in {x[0] for x in items}]:
        del cache[rel]; changed = True
    if changed:
        try:
            os.makedirs(os.path.dirname(cp), exist_ok=True)
            tmp = f"{cp}.tmp.{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(cache, f, indent=1)
            os.replace(tmp, cp)
        except OSError:
            pass                                                       # cache 를 못 써도 지문은 맞음 (다음에 다시 읽을 뿐)
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]


def load_ft_transformer(path):
    """FT transformer (bf16, CPU 에 읽음; 자리 옮기기는 load_pipeline 의 offload/to 가 함)."""
    import diffusers
    import torch
    return diffusers.WanTransformer3DModel.from_pretrained(path, torch_dtype=torch.bfloat16, local_files_only=True)


@contextlib.contextmanager
def patched(transformer_dir, loader=None):
    """gen.main 이 보는 wan.load_pipeline·gen.gen_conf·MG.run_on_gpus 를 바꾸고, 끝나면 되돌림. loader = 시험용 (transformer 읽기)."""
    from utils_local.common import multi_gpu as MG
    from utils_local.jepa_reward import gen as G
    from utils_local.jepa_reward import wan as WAN
    loader = loader or load_ft_transformer
    fp = full_fp(transformer_dir)
    orig = {"load_pipeline": WAN.load_pipeline, "gen_conf": G.gen_conf, "run_on_gpus": MG.run_on_gpus}

    def gen_conf(a):
        if getattr(a, "backbone", "wan") != "wan":
            raise SystemExit(f"[gen_ft] --transformer 는 Wan2.2 (--backbone wan) 만: {a.backbone}")
        return dict(orig["gen_conf"](a), **{FP_KEY: fp})

    def load_pipeline(ckpt, *args, **kw):
        import diffusers
        tr = loader(transformer_dir)
        cls = diffusers.WanPipeline
        own = "from_pretrained" in cls.__dict__; saved = cls.__dict__.get("from_pretrained")   # 부모 class 의 것이면 되돌릴 때 지움
        bound = cls.from_pretrained

        def from_pretrained(c, *fa, **fk):
            if "transformer" in fk:
                raise SystemExit("[gen_ft] wan.load_pipeline 이 이미 transformer 를 넘김 (gen_ft 를 고쳐야 함)")
            fk["transformer"] = tr
            return bound(*fa, **fk)
        cls.from_pretrained = classmethod(from_pretrained)
        try:
            pipe = orig["load_pipeline"](ckpt, *args, **kw)
        finally:
            if own:
                cls.from_pretrained = saved
            else:
                del cls.from_pretrained
        if pipe.transformer is not tr:
            raise SystemExit("[gen_ft] pipeline 의 transformer 가 바꿔 끼운 것이 아님")
        print(f"[gen_ft] transformer = {transformer_dir} (fp {fp})", flush=True)
        return pipe

    def run_on_gpus(module, argv, *args, **kw):
        if module == GEN_MODULE:
            module, argv = SELF_MODULE, list(argv) + ["--transformer", transformer_dir]
        return orig["run_on_gpus"](module, argv, *args, **kw)

    WAN.load_pipeline, G.gen_conf, MG.run_on_gpus = load_pipeline, gen_conf, run_on_gpus
    try:
        yield fp
    finally:
        WAN.load_pipeline, G.gen_conf, MG.run_on_gpus = orig["load_pipeline"], orig["gen_conf"], orig["run_on_gpus"]


def main(argv=None, loader=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    tdir, rest = split_argv(argv)
    if not os.path.isfile(os.path.join(tdir, "config.json")):
        raise SystemExit(f"[gen_ft] --transformer 에 config.json 이 없음 (save_pretrained 폴더): {tdir}")
    from utils_local.jepa_reward import gen as G
    with patched(tdir, loader):
        return G.main(rest)                                            # argv 를 넘김 (gen 이 sys.argv 를 worker 에 넘기지 않게)


def _cli():
    """직접 실행: SIGTERM·Ctrl-C = 중단 (exit 130; gen._cli 와 같음)."""
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return main()
    except KeyboardInterrupt:
        print("[gen_ft] 중단 (신호; 같은 명령으로 이어서)", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(_cli())
