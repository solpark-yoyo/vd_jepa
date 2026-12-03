"""[motive] 실행 중 출처 확인 (CPU, 파일을 쓰지 않음) — motive_body.sh 가 lists 뒤 단계 앞에서 부름 (Codex r1: lists 를 건너뛰고 옛 목록을 쓰지 않게).

  python -m utils_local.motive.run_check valid --lists_dir <record/lists> --n_pool N --frac 0.1 [--allow_query_loss 0]
      (latents valid 뒤 수량: pool_valid 가 N 보다 적으면 [warn] + 기록, query 유형별 수가 queries.csv 보다 줄면 멈춤 — select 와 같은 규칙;
       기록 = <lists_dir>/valid_check.json {n_pool_want, n_pool_valid, K (= max(1, floor(frac·N_valid + 0.5)), select 와 같은 식), query_lost})
  python -m utils_local.motive.run_check gen_ready --captions <record/<setting>/captions.csv> --videos <results/<setting>>   (0 = 생성 끝남; EVAL_FOLLOW)
  python -m utils_local.motive.run_check lists --lists_dir <record/lists> --csv <OpenVid csv> --video_root <dir> --n_pool N --n_per_type K \
      --types a,b --min_seconds 5.0625 [--seed 0]
lists.json (utils_local.motive.lists 가 마지막에 쓰는 완료 표시) 에서 확인하는 것 (Codex r1·r2):
  args (n_pool·n_per_type·types (입력 순서)·min_seconds·seed·video_root·allow_short·query_fixed 경로) = 지금 설정,
  csv_sha256 = 지금 OpenVid csv, query_fixed 를 쓰면 그 파일 sha 가 lists 의 fingerprint 에 든 것과 같은지 (lists.query_fixed_sha256 가 있을 때),
  keywords = 지금 lists.KEYWORDS (keyword 정의가 바뀌면 옛 목록을 쓰지 않음),
  산출물 sha: lists.json 의 queries.csv·pool.csv 전체 sha256 (part C 가 넣는 값; 키 이름 outputs/files_sha256/queries_sha256·pool_sha256 중 하나) =
  지금 파일 → 손으로 고쳤거나 다른 실행의 목록이면 멈춤. 산출물 sha 가 lists.json 에 없으면 (옛 판) 멈추고 lists 를 다시 만들라고 알림.
적격 집합 (Codex r3): lists.read_rows (lists 와 같은 함수) 로 지금 video_root 의 대상 행을 다시 골라 lists.py 와 같은 식으로 fingerprint 를
  다시 계산 → lists.json 의 fingerprint 와 비교 (video_root 의 파일이 늘거나 줄었으면 다름). lists.json 에 eligible_sha256 (새 key) 가 있으면
  그것과 다르면 멈춤, 없으면 (지금 도는 실행의 옛 lists.json 과 호환) [warn] 만 찍고 이어 감.
  남은 문제 (Codex r4): lists.py 는 아직 eligible_sha256 을 기록하지 않음 → 그때까지는 적격 집합이 바뀌어도 경고만 (part C 에 기록 요청).
--query_fixed 를 주면 lists.json 의 query_fixed_sha256 이 있어야 하고 지금 파일과 같아야 함 (없거나 다르면 멈춤).
다르면 어떤 값이 다른지 찍고 exit 2.
"""
import argparse
import hashlib
import json
import os
import sys


def file_sha(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def output_shas(d):
    """lists.json 의 산출물 sha → {queries.csv, pool.csv} (없으면 None). part C 의 키 이름을 몇 가지 받아 줌 (앞부분 hex 도 허용)."""
    for k in ("outputs", "files_sha256", "outputs_sha256", "files"):
        x = d.get(k)
        if isinstance(x, dict):
            g = {f: (x.get(f) if isinstance(x.get(f), str) else (x.get(f) or {}).get("sha256")) for f in ("queries.csv", "pool.csv")}
            if all(isinstance(v, str) and v for v in g.values()):
                return g
    if isinstance(d.get("queries_sha256"), str) and isinstance(d.get("pool_sha256"), str):
        return {"queries.csv": d["queries_sha256"], "pool.csv": d["pool_sha256"]}
    return None


def eligible_fp(a, old):
    """lists.py main 과 같은 식 → (eligible sha256, fingerprint 16 자)."""
    from utils_local.motive.lists import KEYWORDS, read_rows
    rows = read_rows(a.csv, a.video_root, a.min_seconds)
    elig = hashlib.sha256("\n".join(sorted(r["video"] for r in rows)).encode()).hexdigest()
    args = {"n_pool": a.n_pool, "n_per_type": a.n_per_type, "types": [t.strip() for t in a.types.split(",") if t.strip()],
            "min_seconds": a.min_seconds, "seed": a.seed, "allow_short": a.allow_short}
    fp = hashlib.sha256(json.dumps({"args": args, "csv_sha256": file_sha(a.csv), "eligible": elig, "keywords": KEYWORDS,
                                    "query_fixed": file_sha(a.query_fixed) if a.query_fixed else ""}, sort_keys=True).encode()).hexdigest()[:16]
    return elig, fp


def check_lists(a):
    jp = os.path.join(a.lists_dir, "lists.json")
    if not os.path.isfile(jp):
        print(f"[run_check] lists.json 없음 (lists 단계를 먼저): {jp}", file=sys.stderr); return 2
    old = json.load(open(jp, encoding="utf-8"))
    args = old.get("args", {})
    want = {"n_pool": a.n_pool, "n_per_type": a.n_per_type, "types": [t.strip() for t in a.types.split(",") if t.strip()],
            "min_seconds": a.min_seconds, "seed": a.seed, "video_root": os.path.abspath(a.video_root), "allow_short": a.allow_short,
            "query_fixed": os.path.abspath(a.query_fixed) if a.query_fixed else ""}
    bad = {k: (args.get(k), v) for k, v in want.items() if args.get(k, "" if k == "query_fixed" else None) != v}
    if old.get("csv_sha256") != file_sha(a.csv):
        bad["csv_sha256"] = (old.get("csv_sha256"), "(지금 csv)")
    if a.query_fixed and old.get("query_fixed_sha256") != file_sha(a.query_fixed):
        bad["query_fixed_sha256"] = (old.get("query_fixed_sha256"), "(지금 검수 목록; 없으면 옛 판)")
    from utils_local.motive.lists import KEYWORDS
    if json.dumps(old.get("keywords"), sort_keys=True) != json.dumps(KEYWORDS, sort_keys=True):
        bad["keywords"] = ("(lists.json)", "(지금 lists.KEYWORDS 와 다름)")
    miss = [f for f in ("queries.csv", "pool.csv") if not os.path.isfile(os.path.join(a.lists_dir, f))]
    outs = output_shas(old)
    if outs is None:
        bad["outputs"] = ("lists.json 에 queries.csv·pool.csv sha 없음 (옛 판)", "lists 를 새 판으로 다시 만들기")
    elif not miss:
        for f in ("queries.csv", "pool.csv"):
            cur = file_sha(os.path.join(a.lists_dir, f))
            if outs[f] not in (cur, cur[:len(outs[f])] if outs[f] else None):
                bad[f"{f} sha"] = (outs[f], cur)
    if not bad and not a.skip_eligible:
        elig, fp = eligible_fp(a, old)
        if old.get("eligible_sha256") is not None:
            if old["eligible_sha256"] != elig:
                bad["eligible_sha256"] = (old["eligible_sha256"], elig)
        elif old.get("fingerprint") != fp:
            print(f"[warn] [run_check] {jp}: 지금 video_root 로 다시 계산한 적격 집합 fingerprint {fp} ≠ lists.json {old.get('fingerprint')} "
                  "(lists.json 에 eligible_sha256 이 없는 옛 판이라 멈추지 않음; video_root 의 파일이 바뀌었는지 확인)", file=sys.stderr)
    if bad or miss:
        print(f"[run_check] {jp}: 지금 설정과 다름 {bad} · 없는 파일 {miss} → lists 를 같은 설정으로 다시 만들거나 다른 data key", file=sys.stderr)
        return 2
    print(f"[run_check] lists 확인: {a.lists_dir} (pool {old.get('counts', {}).get('pool')}, query {old.get('counts', {}).get('queries')})")
    return 0


def valid_check(a):
    import csv
    import math
    from utils_local.motive.outpath import check_out
    d = a.lists_dir
    paths = {k: os.path.join(d, f) for k, f in (("pool", "pool.csv"), ("pool_valid", "pool_valid.csv"), ("queries", "queries.csv"), ("queries_valid", "queries_valid.csv"))}
    miss = [p for p in paths.values() if not os.path.isfile(p)]
    if miss:
        print(f"[run_check] valid: 목록 없음 {miss} (lists·latents valid 를 먼저)", file=sys.stderr); return 2
    rows = {k: list(csv.DictReader(open(p, newline="", encoding="utf-8"))) for k, p in paths.items()}
    n_valid = len(rows["pool_valid"])
    K = max(1, min(n_valid, int(math.floor(a.frac * n_valid + 0.5)))) if n_valid else 0
    cnt = lambda rs: {t: sum(r["motion_type"] == t for r in rs) for t in sorted({r["motion_type"] for r in rs})}
    want, got = cnt(rows["queries"]), cnt(rows["queries_valid"])
    lost = {t: want[t] - got.get(t, 0) for t in want if got.get(t, 0) != want[t]}
    rec = {"n_pool_want": a.n_pool, "n_pool_lists": len(rows["pool"]), "n_pool_valid": n_valid, "frac": a.frac, "K": K,
           "K_rule": "max(1, floor(frac*N_valid+0.5)) (select.n_select 와 같음)", "queries_per_type": want, "queries_valid_per_type": got, "query_lost": lost}
    out = check_out(os.path.join(d, "valid_check.json"), "run_check")
    tmp = f"{out}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    os.replace(tmp, out)
    if n_valid < a.n_pool:
        print(f"[warn] [run_check] valid: pool {n_valid} < POOL_N {a.n_pool} (frame 부족 clip 을 뺌) → K = {K} (valid 기준), 기록 {out}", file=sys.stderr)
    if lost:
        msg = f"[run_check] valid: valid 단계에서 빠진 query (유형 → 수) {lost} (queries.csv {want})"
        if not a.allow_query_loss:
            print(msg + " → 멈춤 (select 와 같은 규칙; 그래도 쓰려면 ALLOW_QUERY_LOSS=1)", file=sys.stderr); return 2
        print("[warn] " + msg + " (ALLOW_QUERY_LOSS=1: 경고만)", file=sys.stderr)
    print(f"[run_check] valid 확인: pool {n_valid}/{a.n_pool}, K {K}, query {sum(got.values())}/{sum(want.values())}")
    return 0


def sel_seed(a):
    """random arm 의 selection.json 의 seed 가 --seed 와 같으면 0, 없거나 다르면 2."""
    if not os.path.isfile(a.selection):
        print(f"[run_check] selection.json 없음 (select 를 먼저): {a.selection}", file=sys.stderr); return 2
    d = json.load(open(a.selection, encoding="utf-8"))
    if d.get("rule") != "random" or d.get("seed") != a.seed:
        print(f"[run_check] {a.selection}: rule {d.get('rule')} seed {d.get('seed')} ≠ 지금 random 선택 seed {a.seed} (SEL_SEED 확인)", file=sys.stderr); return 2
    print(f"[run_check] random 선택 seed {a.seed} 확인: {a.selection}"); return 0


def gen_ready(a):
    """생성이 끝난 arm 인지: captions.csv (gen 단계가 영상을 다 만든 뒤 씀) 가 있고 그 안의 영상이 모두 --videos 에 있으면 0, 아니면 1."""
    import csv
    if not os.path.isfile(a.captions):
        return 1
    vids = [os.path.basename(r["video"]) for r in csv.DictReader(open(a.captions, newline=""))]
    miss = [v for v in vids if not os.path.isfile(os.path.join(a.videos, v))]
    return 0 if vids and not miss else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("lists")
    l.add_argument("--lists_dir", required=True); l.add_argument("--csv", required=True); l.add_argument("--video_root", required=True)
    l.add_argument("--n_pool", type=int, required=True); l.add_argument("--n_per_type", type=int, required=True); l.add_argument("--types", required=True)
    l.add_argument("--min_seconds", type=float, required=True); l.add_argument("--seed", type=int, default=0)
    l.add_argument("--allow_short", type=int, default=0); l.add_argument("--query_fixed", default="")
    l.add_argument("--skip_eligible", type=int, default=0, help="1 = 적격 집합 다시 계산을 건너뜀 (시험용)")
    g = sub.add_parser("gen_ready"); g.add_argument("--captions", required=True); g.add_argument("--videos", required=True)
    k = sub.add_parser("sel_seed"); k.add_argument("--selection", required=True); k.add_argument("--seed", type=int, required=True)
    v = sub.add_parser("valid"); v.add_argument("--lists_dir", required=True); v.add_argument("--n_pool", type=int, required=True)
    v.add_argument("--frac", type=float, required=True); v.add_argument("--allow_query_loss", type=int, default=0)
    a = ap.parse_args(argv)
    return {"lists": check_lists, "gen_ready": gen_ready, "valid": valid_check, "sel_seed": sel_seed}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
