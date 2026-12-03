"""평가기 가중치 pytorch_model*.bin → model*.safetensors 한 번 변환 (사용자 결정 2026-11-16 23:54 KST: transformers 의 torch<2.6 .bin 검사는 끄지 않고 형식을 바꿈).

  python -m utils_local.check.bin_to_safetensors <모델 폴더> [--shard_gb 5] [--verify]
- .bin 을 torch.load(weights_only=True, mmap=True) 로 읽고 같은 폴더에 model.safetensors (또는 model-0000i-of-0000n.safetensors + model.safetensors.index.json) 를 씀.
  .bin 은 지우지 않음. 공유 tensor 는 복사해 따로 저장 (safetensors 는 공유 storage 를 못 씀).
- 대조: 모든 tensor 의 이름·shape·dtype·값 (torch.equal) 을 .bin 과 비교, 결과·sha256 를 <폴더>/safetensors_convert.json 에 기록.
- 이어 하기: shard 하나씩 tmp → rename. 이미 있는 shard 는 tensor 이름 목록 (header 만 읽음) 이 이번 배치와 같을 때만 다시 쓰지 않음
  (다른 --shard_gb 로 쓴 옛 shard 면 다시 씀). 대조 때 실제 shard 마다 들어 있는 tensor 가 index 의 weight_map 과 같은지도 봄.
  전체 건너뜀은 convert.json 이 verified 이고, 기록한 원본 .bin 과 출력 (shard·index) 이 모두 있고 크기가 같을 때만.
  크기만 보므로 같은 크기로 바뀐 파일은 못 잡음: --verify 를 주면 건너뛰기 전에 출력의 sha256 을 다시 계산해 기록과 대조
  (수 GB 라 기본은 하지 않음; 원본 .bin 내용 hash 는 하지 않음).
- 충돌: shard 로 쓰는데 단일 model.safetensors 가 있거나 (transformers 가 그것을 먼저 읽음), 단일로 쓰는데 shard index 가 있으면 멈춤 (지우지 않음).
  건너뛰기 전에도 같은 충돌 검사를 함 (변환 뒤에 다른 꼴의 파일이 생긴 경우).
"""
import argparse
import hashlib
import json
import os

import torch
from safetensors.torch import load_file, save_file


def bin_files(d):
    idx = os.path.join(d, "pytorch_model.bin.index.json")
    if os.path.exists(idx):
        return sorted(set(json.load(open(idx))["weight_map"].values()))
    return ["pytorch_model.bin"]


def load_bins(d):
    sd = {}
    for f in bin_files(d):
        sd.update(torch.load(os.path.join(d, f), map_location="cpu", weights_only=True, mmap=True))
    return sd


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def sizes(d, names):
    return {n: os.path.getsize(os.path.join(d, n)) if os.path.exists(os.path.join(d, n)) else None for n in names}


def can_skip(d, rec):
    """verified 기록이 지금 폴더와 맞는가 (원본 .bin·출력·index 의 존재와 크기). 옛 기록 (크기 없음) 은 False → 다시 대조."""
    if not rec.get("verified") or "out_size" not in rec or "src_size" not in rec:
        return False
    outs = list(rec["out"]) + (["model.safetensors.index.json"] if len(rec["out"]) > 1 else [])
    return sizes(d, outs) == rec["out_size"] and sizes(d, bin_files(d)) == rec["src_size"] and bin_files(d) == rec.get("src")


def outputs_sha_ok(d, rec):
    """--verify: 출력 파일의 sha256 이 기록과 같은가."""
    want = rec.get("sha256") or {}
    return bool(want) and all(sha256(os.path.join(d, fn)) == h for fn, h in want.items()) and set(want) == set(rec["out"])


def shard_keys(path):
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        return set(f.keys())


def conflict(d, k):
    """다른 꼴의 출력이 이미 있으면 그 이름 (transformers 가 잘못 고를 수 있음)."""
    if k > 1 and os.path.exists(os.path.join(d, "model.safetensors")):
        return "model.safetensors (단일) — shard 로 바꾸면 transformers 가 이 옛 단일 파일을 먼저 읽음"
    if k == 1 and os.path.exists(os.path.join(d, "model.safetensors.index.json")):
        return "model.safetensors.index.json (shard) — 단일로 바꾸면 두 꼴이 같이 남음"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("--shard_gb", type=float, default=5.0)
    ap.add_argument("--verify", action="store_true", help="건너뛰기 전에 출력 sha256 을 기록과 대조 (수 GB 를 읽음)")
    a = ap.parse_args(argv)
    d = os.path.abspath(a.model_dir)
    rec = os.path.join(d, "safetensors_convert.json")
    if os.path.exists(rec):
        r0 = json.load(open(rec))
        if can_skip(d, r0):
            c = conflict(d, len(r0["out"]))                 # 건너뛰기 전에도 충돌 검사
            if c:
                raise SystemExit(f"[bin2st] {d}: 충돌하는 출력이 있음: {c}. 손으로 옆으로 옮긴 뒤 다시 실행")
            if not a.verify:
                print(f"[bin2st] {d}: 이미 변환·대조됨 (원본·출력 크기 같음; 내용 대조는 --verify), 건너뜀"); return 0
            if outputs_sha_ok(d, r0):
                print(f"[bin2st] {d}: 이미 변환·대조됨 (--verify: 출력 sha256 같음), 건너뜀"); return 0
            print(f"[bin2st] {d}: --verify: 출력 sha256 이 기록과 다름 → 다시 대조", flush=True)
    sd = load_bins(d)
    names = list(sd.keys())
    limit = int(a.shard_gb * (1 << 30))
    shards, cur, size = [], [], 0
    for n in names:
        b = sd[n].numel() * sd[n].element_size()
        if cur and size + b > limit:
            shards.append(cur); cur, size = [], 0
        cur.append(n); size += b
    shards.append(cur)
    k = len(shards)
    fnames = ["model.safetensors"] if k == 1 else [f"model-{i + 1:05d}-of-{k:05d}.safetensors" for i in range(k)]
    c = conflict(d, k)
    if c:
        raise SystemExit(f"[bin2st] {d}: 충돌하는 출력이 있음: {c}. 손으로 옆으로 옮긴 뒤 다시 실행")
    for fn, ns in zip(fnames, shards):
        out = os.path.join(d, fn)
        if os.path.exists(out):
            if shard_keys(out) == set(ns):
                print(f"[bin2st] {fn} 있음 (tensor 목록 같음), 건너뜀"); continue
            print(f"[bin2st] {fn} 있음 but tensor 목록이 이번 배치와 다름 (다른 --shard_gb?) → 다시 씀", flush=True)
        tmp = out + ".tmp"
        save_file({n: sd[n].contiguous().clone() for n in ns}, tmp, metadata={"format": "pt"})
        os.replace(tmp, out)
        print(f"[bin2st] {fn}: tensor {len(ns)} 개", flush=True)
    if k > 1:
        wm = {n: fn for fn, ns in zip(fnames, shards) for n in ns}
        total = sum(sd[n].numel() * sd[n].element_size() for n in names)
        tmp = os.path.join(d, "model.safetensors.index.json.tmp")
        json.dump({"metadata": {"total_size": total}, "weight_map": wm}, open(tmp, "w"), indent=1)
        os.replace(tmp, os.path.join(d, "model.safetensors.index.json"))
    # 대조: 전부
    bad, n_ok = [], 0
    seen, where = set(), {}
    for fn in fnames:
        st = load_file(os.path.join(d, fn))
        for n, t in st.items():
            if n in where:
                bad.append(f"{n} (shard {where[n]} 와 {fn} 둘 다에 있음)")
            where[n] = fn
            if n not in sd:
                bad.append(f"{n} (원본 .bin 에 없음)"); continue
            seen.add(n); o = sd[n]
            if t.shape != o.shape or t.dtype != o.dtype or not torch.equal(t, o):
                bad.append(n)
            else:
                n_ok += 1
        del st
    missing = sorted(set(names) - seen)
    if k > 1:                                              # index 가 이번 shard 와 같은지
        wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        if set(wm.values()) != set(fnames) or set(wm) != set(names):
            bad.append("model.safetensors.index.json (weight_map 이 이번 shard 와 다름)")
        wrong = sorted(n for n, fn in where.items() if wm.get(n) != fn)  # 실제 shard 안 위치 = weight_map
        if wrong:
            bad.append(f"weight_map 과 실제 shard 위치가 다른 tensor {len(wrong)} 개 (예 {wrong[:3]})")
    outs = fnames + (["model.safetensors.index.json"] if k > 1 else [])
    res = {"model_dir": d, "src": bin_files(d), "src_size": sizes(d, bin_files(d)), "out": fnames, "out_size": sizes(d, outs),
           "tensors": len(names), "equal": n_ok, "mismatch": bad[:20],
           "missing": missing[:20], "verified": not bad and not missing,
           "sha256": {fn: sha256(os.path.join(d, fn)) for fn in fnames},
           "note": "torch.load(weights_only=True) 로 한 번 읽어 변환. .bin 은 그대로 둠. transformers 는 safetensors 가 있으면 그것을 먼저 읽음."}
    with open(rec + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(rec + ".tmp", rec)
    print(f"[bin2st] {d}: tensor {len(names)}, 같음 {n_ok}, 다름 {len(bad)}, 빠짐 {len(missing)} → verified {res['verified']}")
    return 0 if res["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
