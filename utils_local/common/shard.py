"""여러 GPU 로 나눠 돌리기 (shard) 와 진행 표시 — python 쪽 한 곳 (2026-11-27). shell 쪽 = shells/offline/common/multi_gpu.sh 의 run_sharded.

  shard 나누기: 항목 목록의 자리 k 를 shard (k // block) % n 이 맡음 (block = batch 크기: batch 가 통째로 한 shard 에 → batch 구성이 N = 1 과 같음;
  원래 순서 유지, 목록이 같으면 언제 다시 돌려도 같은 나눔).
  --shard_id/--num_shards 기본값 = env SHARD_ID/NUM_SHARDS (run_sharded·b24_par 가 export), 없으면 0/1 (= 나누지 않음).
  shard 가 같은 파일에 함께 쓰지 않게: part_path(out, i, n) = <out 이름>.s<i>of<n><확장자> (n = 1 이면 out 그대로).
  merge_jsonl: out 과 shard 조각을 읽어 id 마다 마지막 성한 줄 (숫자 값 모두 유한, need key 있음; 도구마다 ok() 로 입력 지문도 확인) 하나로 (원래 목록 순서) tmp → rename. 목록의 id 가 하나라도 없으면 실패 (rc 3).
  progress: common/progress.py 의 pbar (stderr; tty 가 아니면 10 초마다 한 줄 → record/log/shard_<i>.log 에서 읽힘),
            total = 이 shard 의 항목 수, initial = 이어 하기로 건너뛴 수.

CLI:
  python -m utils_local.common.shard merge_jsonl --out <x.jsonl> --num_shards 4 --list <list.csv> [--col video] [--key id] [--need k1,k2]
  python -m utils_local.common.shard check_files --list <list.csv> [--col video] --root <폴더>      # 목록의 파일이 모두 있는지 (생성 merge 확인)
"""
import argparse
import csv
import json
import math
import os
import sys


def env_int(name, default):
    v = os.environ.get(name, "")
    if v == "":
        return default
    try:
        return int(v)
    except ValueError:
        raise SystemExit(f"[shard] env {name}={v!r} 는 정수여야 함")


def add_shard_args(ap):
    ap.add_argument("--shard_id", type=int, default=env_int("SHARD_ID", 0), help="이 process 의 shard (기본 env SHARD_ID 또는 0)")
    ap.add_argument("--num_shards", type=int, default=env_int("NUM_SHARDS", 1), help="shard 수 (기본 env NUM_SHARDS 또는 1; 항목 k → shard k %% n)")
    return ap


def check_shard(shard_id, num_shards):
    if num_shards < 1 or not 0 <= shard_id < num_shards:
        raise SystemExit(f"[shard] shard_id {shard_id} / num_shards {num_shards}: 0 ≤ shard_id < num_shards 여야 함")


def shard_items(items, shard_id, num_shards, block=1):
    """자리 k 의 항목 → shard (k // block) % num_shards. block = 도구의 batch 크기면 batch 가 통째로 한 shard 에 가서,
    batch 안 구성 (수치가 batch 모양에 따라 조금 다른 모델: VideoPhy·bf16 생성) 이 N = 1 과 같음. block = 1 이면 k % n."""
    check_shard(shard_id, num_shards)
    if block < 1:
        raise SystemExit(f"[shard] block 은 1 이상: {block}")
    return [x for k, x in enumerate(items) if (k // block) % num_shards == shard_id]


def part_path(out, shard_id, num_shards):
    check_shard(shard_id, num_shards)
    if num_shards == 1:
        return out
    root, ext = os.path.splitext(out)
    return f"{root}.s{shard_id}of{num_shards}{ext}"


def part_paths(out, num_shards=None):
    """shard 조각 경로. num_shards 를 주면 그 n 의 조각들, None 이면 지금 있는 모든 n 의 조각 (다른 N 으로 이어 할 때)."""
    if num_shards is not None:
        return [part_path(out, i, num_shards) for i in range(num_shards)] if num_shards > 1 else []
    import glob
    import re
    root, ext = os.path.splitext(out)
    rx = re.compile(re.escape(root) + r"\.s\d+of\d+" + re.escape(ext) + "$")
    return sorted(p for p in glob.glob(glob.escape(root) + ".s*of*" + glob.escape(ext)) if rx.match(p))


def read_jsonl(path):
    """성한 줄만 (끊긴 마지막 줄·깨진 줄은 건너뜀)."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                continue
            try:
                r = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(r, dict):
                rows.append(r)
    return rows


def all_finite(x):
    """값 안의 실수가 모두 유한한지 (dict·list 안까지; NaN·Infinity 가 든 줄은 완료로 치지 않음)."""
    if isinstance(x, float):
        return math.isfinite(x)
    if isinstance(x, dict):
        return all(all_finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(all_finite(v) for v in x)
    return True


def finite_keys(row, need):
    for k in need:
        v = row.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
    return True


def merge_jsonl(out, num_shards, ids, key="id", need=(), ok=None, remove_parts=False):
    """out + shard 조각 (모든 N) → out. N = 1 으로 돈 것과 같은 꼴: out 의 기존 줄은 그 순서대로 두고, out 에 완료 줄이 없는 ids 는
    조각의 마지막 완료 줄을 ids 순서로 덧붙임. 완료 줄 = 숫자 값 모두 유한 + need key 있음 + ok(row). 반환 = 빠진 id (비었을 때만 씀).
    remove_parts=True 면 다 합친 뒤 조각 파일을 지움 (N = 1 과 같은 파일 이름만 남게)."""
    check_shard(0, max(1, num_shards))
    good = lambda r: key in r and all_finite(r) and finite_keys(r, need) and (ok is None or ok(r))
    base = read_jsonl(out)
    have = {r[key] for r in base if good(r)}
    parts = part_paths(out)
    best = {}
    for p in parts:
        for r in read_jsonl(p):
            if good(r):
                best[r[key]] = r
    missing = [i for i in ids if i not in have and i not in best]
    if missing:
        return missing
    add = [best[i] for i in dict.fromkeys(ids) if i not in have]
    idset = set(ids)
    last = {r[key]: k for k, r in enumerate(base) if key in r and r[key] in idset and good(r)}
    keep = [r for k, r in enumerate(base) if r.get(key) not in idset or last.get(r.get(key)) == k]   # 목록 id 는 마지막 완료 줄 하나, 목록 밖 줄은 그대로
    seen = {r.get(key) for r in keep}
    extra = {}                                                          # 조각에만 있는 목록 밖 id (예전의 더 큰 목록) 도 잃지 않게
    for p in parts:
        for r in read_jsonl(p):
            if key in r and r[key] not in idset and r[key] not in seen and all_finite(r):
                extra[r[key]] = r
    add += list(extra.values())
    tmp = f"{out}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in keep + add:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    if remove_parts:
        for p in parts:
            os.unlink(p)
    return []


def progress(total, initial=0, desc="", unit="item"):
    """진행 막대 = utils_local/common/progress.py 의 pbar (tty 가 아니면 log 에 10 초마다 한 줄). total = shard 항목 수, initial = 건너뛴 수."""
    from utils_local.common.progress import pbar
    return pbar(total=total, initial=initial, desc=desc, unit=unit, mininterval=None if sys.stderr.isatty() else 10)


def read_list(path, col):
    """목록 csv 의 col 열 (header 필수, 빈 목록·빈 값은 오류: 0 개를 '다 끝남' 으로 보지 않게)."""
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if not rd.fieldnames or col not in rd.fieldnames:
            raise SystemExit(f"[shard] {path} 의 header 에 '{col}' 열이 없음 ({rd.fieldnames})")
        vals = [r[col] for r in rd]
    if not vals or any(not v for v in vals):
        raise SystemExit(f"[shard] {path}: '{col}' 목록이 비었거나 빈 값이 있음")
    return vals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge_jsonl"); m.add_argument("--out", required=True); m.add_argument("--num_shards", type=int, required=True)
    m.add_argument("--list", required=True); m.add_argument("--col", default="video"); m.add_argument("--key", default="id"); m.add_argument("--need", required=True, help="완료로 칠 숫자 key (쉼표; 유한해야 함)")
    c = sub.add_parser("check_files"); c.add_argument("--list", required=True); c.add_argument("--col", default="video"); c.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    ids = list(dict.fromkeys(read_list(a.list, a.col)))
    if a.cmd == "merge_jsonl":
        miss = merge_jsonl(a.out, a.num_shards, ids, a.key, tuple(k for k in a.need.split(",") if k))
        if miss:
            print(f"[shard] {a.out}: 끝나지 않은 id {len(miss)}/{len(ids)} (예 {miss[:3]}) → 같은 명령 (shard) 으로 이어서 다시", file=sys.stderr); return 3
        print(f"[shard] {a.out}: {len(ids)} 개 merge 끝 (shard {a.num_shards})"); return 0
    miss = [i for i in ids if not os.path.isfile(os.path.join(a.root, i))]
    if miss:
        print(f"[shard] {a.root}: 없는 파일 {len(miss)}/{len(ids)} (예 {miss[:3]})", file=sys.stderr); return 3
    print(f"[shard] {a.root}: {len(ids)} 개 모두 있음"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
