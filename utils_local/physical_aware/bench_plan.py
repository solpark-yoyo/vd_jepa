"""벤치마크별 평가 준비 (CPU). 벤치마크마다 자기 prompt 로 영상을 따로 만들기 위한 prompt 목록과, 평가할 method 목록.

  python -m utils_local.physical_aware.bench_plan prompts --asset <examples/assets/physical_aware/<bench>/{online10,full}.csv> --n N --out <record/<prompt_name>/<N>>
      → <out>/prompts.csv (열 id, prompt = 벤치마크 공식 caption; jepa_reward.gen · physvid_gen 입력). 앞 N 개, 내용이 다르면 섞지 않고 멈춤.
  python -m utils_local.physical_aware.bench_plan rows --root ROOT --ckpt <ckpt 폴더 이름> --setting <VideoPhy setting> [--only "a b"]
      → method<TAB>method 폴더<TAB>LoRA 파일 (학습 없는 method 는 빈 값). VideoPhy 평가까지 끝난 method 만."""
import argparse
import csv
import os
import sys


def read_asset(path, n):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if n < 1 or n > len(rows):
        raise SystemExit(f"[bench_plan] --n {n}: {path} 에는 prompt {len(rows)} 개")
    return rows[:n]


def render(rows):
    import io
    buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(["id", "prompt"]); w.writerows(rows)
    return buf.getvalue()


def write_prompts(asset, n, out, gen_col="caption"):
    """prompts.csv = 생성에 넣는 글 (gen_col), eval_captions.csv = 평가 caption (공식 caption 그대로). 옛 prompt 와 다르면 아무것도 쓰지 않고 멈춤."""
    os.makedirs(out, exist_ok=True)
    rows = read_asset(asset, n)
    p, text = os.path.join(out, "prompts.csv"), render([(r["prompt_id"], " ".join(r[gen_col].split())) for r in rows])
    caps, ctext = os.path.join(out, "eval_captions.csv"), render([(r["prompt_id"], r["caption"].strip()) for r in rows]).replace("id,prompt", "id,caption", 1)
    for q, t in ((p, text), (caps, ctext)):
        if os.path.exists(q):
            with open(q, newline="", encoding="utf-8") as f:
                if f.read() != t:
                    raise SystemExit(f"[bench_plan] {q} 의 내용이 지금과 다름 (섞지 않음)")
    for q, t in ((caps, ctext), (p, text)):
        with open(q + ".tmp", "w", newline="", encoding="utf-8") as f:
            f.write(t)
        os.replace(q + ".tmp", q)
    return p


def lora_of(mdir):
    """학습한 method 의 LoRA 파일 (record/train/train_settings.txt 의 lora_dir)."""
    p = os.path.join(mdir, "record", "train", "train_settings.txt")
    if not os.path.isfile(p):
        raise SystemExit(f"[bench_plan] 학습 기록이 없음: {p}")
    with open(p, encoding="utf-8") as f:
        dirs = [x.strip().split("=", 1)[1] for x in f if x.startswith("lora_dir=")]
    for name in ("lora.safetensors", "pytorch_lora_weights.safetensors"):       # Wan · CogVideoX
        if dirs and os.path.isfile(os.path.join(dirs[-1], name)):
            return os.path.join(dirs[-1], name)
    raise SystemExit(f"[bench_plan] LoRA 파일이 없음: {p}")


def plan_rows(root, ckpt, setting, only=""):
    from utils_local.common import wd_layout as W
    from utils_local.physical_aware.b14_report import discover
    sel = set(only.split())
    return [(m, d, "" if m in W.NO_TRAIN else lora_of(d)) for m, _, d in discover(root, ckpt, setting) if not sel or m in sel]


def main(argv=None):
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("prompts"); a.add_argument("--asset", required=True); a.add_argument("--n", type=int, required=True); a.add_argument("--out", required=True); a.add_argument("--gen_col", default="caption")
    b = sp.add_parser("rows"); b.add_argument("--root", required=True); b.add_argument("--ckpt", required=True); b.add_argument("--setting", required=True); b.add_argument("--only", default="")
    x = ap.parse_args(argv)
    if x.cmd == "prompts":
        print(write_prompts(x.asset, x.n, x.out, x.gen_col))
    else:
        for r in plan_rows(x.root, x.ckpt, x.setting, x.only):
            print("\t".join(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
