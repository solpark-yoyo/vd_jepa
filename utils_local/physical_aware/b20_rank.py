"""B20: 생성 영상 VJS 측정·상하위 선별 (실험 구축). 같은 prompt 를 여러 seed 로 만든 영상 (jepa_reward/gen.py) 의 정확 VJS
(jepa_score/measure.py) 로 prompt 안 순위를 매기고 상위·하위 k 개 목록을 만든다. CPU 만, 매번 입력에서 다시 계산 (같은 명령 → 같은 결과).

  python -m utils_local.physical_aware.b20_rank fp   --list <record>/gen/list.csv --vjs <record>/vjs        (measure 전에: 영상 지문 기록·확인)
  python -m utils_local.physical_aware.b20_rank rank --list <record>/gen/list.csv --vjs <record>/vjs --out_dir <eval>/vjs/<N> --k 2 [--vjs_sign 1]

영상 지문 (<vjs>/video_sha256.json, 파일 전체 sha256): measure.py 는 이름으로만 이어 하므로, VJS 를 잰 뒤 영상이 바뀌면 옛 VJS 를 쓰지 않게
  fp 가 measure 전에 기록·대조하고 rank 가 다시 대조한다. VJS 점수가 있는데 지문 기록이 없거나, 지문이 다르면 exit 2 (vjs 폴더를 옮긴 뒤 다시).
설정 (<out_dir>/b20_rank_conf.json: k·vjs_sign·list sha): 이미 있고 다르면 덮어쓰지 않고 exit 2.

정의 (미리 정함, run_B20.sh 머리말과 같음)
  순위: prompt 마다 sign·VJS 내림차순 (sign 1 = 클수록 물리적으로 타당, 가설의 방향). 같은 값이면 seed 오름차순 (결정적).
  상위 k = 순위 1..k, 하위 k = 순위 n−k+1..n (n = 그 prompt 의 영상 수). 2k > n 이면 멈춤 (상위·하위가 겹침).
  모든 영상에 유한한 VJS 가 있어야 함: 빠진 것이 있으면 목록을 쓰지 않고 exit 3 (measure 를 같은 명령으로 이어서).
출력 (<out_dir>, 모두 tmp → rename):
  b20_ranks.csv    prompt_id, seed, video (stem), prompt, vjs, rank, n, group (top|bottom|mid)
  b20_top.csv · b20_bottom.csv   위 표의 상위·하위 행만
  b20_summary.json prompt 별 VJS 평균·표준편차·최소·최대, 상위−하위 VJS 평균 차, 정의·입력 경로
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys

from utils_local.physical_aware.b11_pairs import _atomic_csv, _atomic_json, read_list, read_vjs, stem

COLS = ["prompt_id", "seed", "video", "prompt", "vjs", "rank", "n", "group"]
DEFINITION = ("prompt 마다 sign·VJS 내림차순 순위 (같은 값은 seed 오름차순); 상위 k = 순위 1..k, 하위 k = 순위 n−k+1..n; "
              "2k > n 이면 멈춤; VJS 가 빠진 영상이 있으면 목록을 쓰지 않음 (exit 3)")


def rank_rows(items, vjs, k, sign=1):
    """items [(stem, pid, seed, prompt)], vjs {stem: score} → (행 목록, 빠진 stem 목록). 행은 prompt_id·rank 순."""
    missing = [s for s, _, _, _ in items if s not in vjs or not math.isfinite(vjs[s])]
    if missing:
        return [], missing
    by = {}
    for s, pid, seed, p in items:
        by.setdefault(pid, []).append((s, seed, p))
    if len({s for s, _, _, _ in items}) != len(items):
        raise SystemExit("[b20] list.csv 에 같은 video 가 두 번 있음")
    rows = []
    for pid in sorted(by):
        vs = sorted(by[pid], key=lambda t: (-sign * vjs[t[0]], t[1]))
        n = len(vs)
        if 2 * k > n:
            raise SystemExit(f"[b20] prompt {pid}: 영상 {n} 개로 상위·하위 {k} 개씩을 겹치지 않게 고를 수 없음 (--k 줄이기)")
        for i, (s, seed, p) in enumerate(vs, 1):
            g = "top" if i <= k else ("bottom" if i > n - k else "mid")
            rows.append({"prompt_id": pid, "seed": seed, "video": s, "prompt": p, "vjs": vjs[s], "rank": i, "n": n, "group": g})
    return rows, missing


def summarize(rows):
    out = {}
    for pid in sorted({r["prompt_id"] for r in rows}):
        xs = [r["vjs"] for r in rows if r["prompt_id"] == pid]
        top = [r["vjs"] for r in rows if r["prompt_id"] == pid and r["group"] == "top"]
        bot = [r["vjs"] for r in rows if r["prompt_id"] == pid and r["group"] == "bottom"]
        out[pid] = {"n": len(xs), "mean": statistics.fmean(xs), "std": statistics.pstdev(xs), "min": min(xs), "max": max(xs),
                    "top_minus_bottom": statistics.fmean(top) - statistics.fmean(bot)}
    return out


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def video_paths(list_path):
    base = os.path.dirname(os.path.abspath(list_path))
    return {stem(r["video"]): os.path.join(base, r["video"]) for r in csv.DictReader(open(list_path, newline=""))}


def check_fp(list_path, vjs_dir, write):
    """영상 지문 대조. 반환 (rc, 메시지). write = 없는 항목을 기록."""
    paths = video_paths(list_path)
    fp_path = os.path.join(vjs_dir, "video_sha256.json")
    old = json.load(open(fp_path)) if os.path.exists(fp_path) else {}
    measured = set(read_vjs(vjs_dir))
    cur, diff, nofp = {}, [], []
    for k, p in paths.items():
        if not os.path.isfile(p):
            return 3, f"영상 없음: {p}"
        cur[k] = sha256_file(p)
        if k in old and old[k] != cur[k]:
            diff.append(k)
        elif k not in old and k in measured:
            nofp.append(k)
    if diff or nofp:
        return 2, f"VJS 를 잰 뒤 바뀐 영상 {diff[:3]} ({len(diff)}) · 지문 없이 잰 영상 {nofp[:3]} ({len(nofp)}) → {vjs_dir} 를 옮긴 뒤 다시"
    if write:
        old.update(cur)
        os.makedirs(vjs_dir, exist_ok=True)
        _atomic_json(fp_path, old)
    return 0, f"지문 {len(cur)} 개 확인"


def cmd_fp(a):
    rc, msg = check_fp(a.list, a.vjs, write=not a.check_only)
    if rc == 0 and a.check_only:                  # B21·B28: 모든 영상에 지문과 유한 VJS 가 있어야 (Codex r4)
        fp = json.load(open(os.path.join(a.vjs, "video_sha256.json"))) if os.path.exists(os.path.join(a.vjs, "video_sha256.json")) else {}
        vj = read_vjs(a.vjs); ids = list(video_paths(a.list))
        miss = [k for k in ids if k not in fp or k not in vj]
        if miss:
            rc, msg = 3, f"지문·VJS 가 없는 영상 {len(miss)} 개 (예 {miss[:3]}) → B20 을 같은 명령으로 끝낸 뒤"
    print(f"[b20] fp: {msg}", flush=True)
    return rc


def cmd_rank(a):
    items = read_list(a.list)
    if not items:
        raise SystemExit(f"[b20] {a.list} 가 비었음")
    rc, msg = check_fp(a.list, a.vjs, write=False)
    if rc:
        print(f"[b20] {msg}", flush=True); return rc
    jf = lambda f: sha256_file(os.path.join(a.vjs, f))[:16] if os.path.exists(os.path.join(a.vjs, f)) else None
    conf = {"k": a.k, "vjs_sign": a.vjs_sign, "list_sha": sha256_file(a.list)[:16], "vjs_dir": os.path.abspath(a.vjs),
            "vjs_condition_sha": jf("condition.json"), "vjs_source_sha": jf("source.json"), "video_fp_sha": jf("video_sha256.json")}
    cp = os.path.join(a.out_dir, "b20_rank_conf.json")
    if os.path.exists(cp) and json.load(open(cp)) != conf:
        print(f"[b20] {cp} 의 설정이 지금과 다름 ({json.load(open(cp))} vs {conf}) → 덮어쓰지 않음", flush=True); return 2
    rows, missing = rank_rows(items, read_vjs(a.vjs), a.k, a.vjs_sign)
    if missing:
        print(f"[b20] VJS 가 없는 영상 {len(missing)} 개 (예 {missing[:3]}) → 목록을 쓰지 않음 (measure 를 같은 명령으로 이어서)", flush=True)
        return 3
    os.makedirs(a.out_dir, exist_ok=True)
    _atomic_json(cp, conf)
    tab = lambda rs: [[r[c] for c in COLS] for r in rs]
    _atomic_csv(os.path.join(a.out_dir, "b20_ranks.csv"), COLS, tab(rows))
    _atomic_csv(os.path.join(a.out_dir, "b20_top.csv"), COLS, tab([r for r in rows if r["group"] == "top"]))
    _atomic_csv(os.path.join(a.out_dir, "b20_bottom.csv"), COLS, tab([r for r in rows if r["group"] == "bottom"]))
    summ = {"definition": DEFINITION, "k": a.k, "vjs_sign": a.vjs_sign, "n_prompts": len({r["prompt_id"] for r in rows}),
            "n_videos": len(rows), "per_prompt": summarize(rows), "list": a.list, "vjs": a.vjs}
    _atomic_json(os.path.join(a.out_dir, "b20_summary.json"), summ)
    print(f"[b20] prompt {summ['n_prompts']} × 영상 {len(rows)} 순위 → {a.out_dir}/b20_{{ranks,top,bottom}}.csv", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("rank")
    s.add_argument("--list", required=True); s.add_argument("--vjs", required=True); s.add_argument("--out_dir", required=True)
    s.add_argument("--k", type=int, required=True); s.add_argument("--vjs_sign", type=int, default=1, choices=[1, -1])
    s = sub.add_parser("fp"); s.add_argument("--list", required=True); s.add_argument("--vjs", required=True)
    s.add_argument("--check_only", type=int, default=0, choices=[0, 1], help="1 = 대조만 (B21·B28: 평가 전에 영상이 B20 때와 같은지)")
    a = ap.parse_args(argv)
    if a.cmd == "fp":
        return cmd_fp(a)
    if a.k < 1:
        raise SystemExit("[b20] --k 는 1 이상")
    return cmd_rank(a)


if __name__ == "__main__":
    sys.exit(main())
