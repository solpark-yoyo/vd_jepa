"""CPU 가짜 GPU worker (시험용, 2026-11-27): leading sgv 의 GPU 단계 (jepa_score.measure · physbench.videophy_eval) 와 같은 multi-GPU 계약을
utils_local.common.multi_gpu.run_on_gpus · common.shard 로 그대로 흉내 냄 — "N 장 결과 = N = 1 결과", "다른 N 으로 이어 하기", "N > 보이는 GPU → exit 2".

  python -m utils_local.check.fake_gpu_worker --list <list.csv> --out <scores.jsonl> [--num_gpus N] [--batch_size B] [--stop_after K]
항목 = list.csv 의 video, 값 = sha256(video) 앞 8 자리의 정수 (항목에만 달림 → N 과 무관). 끝난 항목 = out 또는 어떤 N 의 조각에 있는 줄.
--stop_after K: 이 process 가 K 개 쓰고 rc 1 로 멈춤 (끊김 흉내). batch 마다 기록·진행 표시 (부모 막대는 run_on_gpus).
"""
import argparse
import csv
import hashlib
import json
import os
import sys

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH
from utils_local.common.progress import pbar


def value(v):
    return int(hashlib.sha256(v.encode()).hexdigest()[:8], 16)


def done_ids(out):
    d = set()
    for p in [out] + SH.part_paths(out):
        for r in SH.read_jsonl(p):
            if "id" in r and SH.all_finite(r) and SH.finite_keys(r, ("value",)):
                d.add(r["id"])
    return d


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=2); ap.add_argument("--stop_after", type=int, default=0)
    SH.add_shard_args(ap); MG.add_args(ap)
    a = ap.parse_args(argv)
    if a.batch_size < 1:
        print("[fake] --batch_size 는 1 이상", file=sys.stderr); return 2
    if a.num_shards == 1:   # 단일 GPU 경로도 보이는 GPU 수 검사 (Codex batch r17)
        MG.check_num_gpus(1)
    ids = [r["video"] for r in csv.DictReader(open(a.list, newline="", encoding="utf-8"))]
    if a.num_gpus > 1:
        MG.check_num_gpus(a.num_gpus)
        rc = MG.run_on_gpus("utils_local.check.fake_gpu_worker", argv, a.num_gpus, os.path.join(os.path.dirname(a.out) or ".", "log"),
                            done_fn=lambda: len(done_ids(a.out) & set(ids)), total=len(ids), desc="fake ×gpu")
        if rc:
            return rc
        miss = SH.merge_jsonl(a.out, a.num_gpus, ids, need=("value",), remove_parts=True)
        return 3 if miss else 0
    SH.check_shard(a.shard_id, a.num_shards)
    mine = SH.shard_items(ids, a.shard_id, a.num_shards)
    have = done_ids(a.out)
    todo = [v for v in mine if v not in have]
    out = SH.part_path(a.out, a.shard_id, a.num_shards)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    n = 0
    if os.path.exists(out) and os.path.getsize(out) > 0:   # 끊긴 마지막 줄 (개행 없음) 뒤에 붙지 않게
        with open(out, "rb+") as g:
            g.seek(-1, os.SEEK_END)
            if g.read(1) != b"\n":
                g.write(b"\n")
    with open(out, "a", encoding="utf-8") as f:
        bar = pbar(total=len(todo), desc=f"fake s{a.shard_id}/{a.num_shards}", unit="영상")
        for i in range(0, len(todo), max(1, a.batch_size)):
            for v in todo[i: i + a.batch_size]:
                f.write(json.dumps({"id": v, "value": value(v)}) + "\n"); n += 1
                if a.stop_after and n >= a.stop_after:
                    f.flush(); os.fsync(f.fileno()); return 1
            f.flush(); os.fsync(f.fileno()); bar.update(min(a.batch_size, len(todo) - i))
        bar.close()
    if a.num_shards == 1:   # N = 1 으로 돌린 것 = 다른 N 의 조각까지 합쳐 하나로 (이어 하기), 줄 순서는 목록 순서 (N = 1 끝까지와 같게)
        if SH.merge_jsonl(a.out, 1, ids, need=("value",), remove_parts=True):
            return 3
        allr = [r for r in SH.read_jsonl(a.out) if "id" in r]
        rows = {r["id"]: r for r in allr}; idset = set(ids)
        tmp = f"{a.out}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            for v in dict.fromkeys(ids):
                f.write(json.dumps(rows[v]) + "\n")
            for r in allr:   # 목록 밖의 기존 줄은 그대로 (뒤에)
                if r["id"] not in idset:
                    f.write(json.dumps(r) + "\n")
        os.replace(tmp, a.out)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
