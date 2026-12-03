"""MOTIVE query·pool 목록 (part C, 2026-11-29). OpenVid csv → queries.csv (id, video, caption, motion_type, keyword), pool.csv (id, video, caption), lists.json.

  python -m utils_local.motive.lists --csv datasets/openvid/OpenVid-1M.csv --video_root datasets/openvid/train_64k \
      --n_pool 1000 --n_per_type 5 --types compress,bounce,roll,explode,float,free_fall,slide,spin,stretch,swing \
      --min_seconds 5.0625 --out_dir <record/lists> [--seed 0] [--allow_short 0] [--query_fixed <검수한 query csv>]

논문의 query 는 Veo-3 로 생성한 motion 영상 (10 유형 × 5, 공개 안 됨) → 이 구현은 그것을 OpenVid 실제 clip 으로 **대체** 한다 (논문과 다른 실험; 결과
  해석 때 명시). 기본은 caption keyword 로 자동 선택 (아래, 내 해석). 정적 장면·다른 뜻의 낱말이 섞일 수 있으므로 (Codex r1) 사람이 영상을 보고 고른
  목록을 --query_fixed <csv> (열: id·video·motion_type 필수, caption·keyword 선택) 로 주면 keyword 선택 대신 그것을 씀 (pool 에서 뺌; video 는
  video_root 에 있어야 하고, 유형마다 n_per_type 개 (모자라면 --allow_short 규칙), 유형은 --types 안). 검수용으로 queries_review.md (유형별 id·
  caption (keyword 맞은 부분 **굵게**)·keyword) 를 늘 씀 → 그것을 보고 고친 queries.csv 를 --query_fixed 로 다시 돌리는 흐름.

대상 행: video_root/<video> 파일이 있고 seconds ≥ min_seconds (81 frame @ 16 fps = 5.0625 s). 같은 video 가 여러 줄이면 첫 줄만.
순서: sha256(video) 오름차순 (csv 순서·파일 시스템과 무관하게 같음). --seed 는 sha256(f"{seed}:{video}") 로 순서를 바꿈 (seed 0 = sha256(video) 그대로).
query: --types 순서대로 motion type 마다, 그 순서에서 caption 이 keyword 정규식에 맞고 아직 다른 type 에 안 쓰인 clip 을 앞에서 K 개.
  (clip 하나는 type 하나에만.) K 개가 안 되면 오류 (--allow_short 1 이면 경고하고 lists.json 에 기록).
pool: query 를 뺀 나머지의 앞 n_pool 개 (--n_pool 0 = 전부). 모자라면 오류 (--allow_short 1 이면 경고).
id = video stem (파일 이름에서 확장자 뺀 것); 겹치면 오류.

keyword 정규식 (내 해석): 논문 query 는 Veo-3 로 만든 영상 (공개 안 됨) → OpenVid caption 에서 그 motion 을 말하는 낱말로 실제 clip 을 고름.
  대소문자 무시, 낱말 경계 (\\b). 흔한 오탐을 줄이려고: roll 은 전치사가 붙은 것만 ("rolling hills" 제외), spin 은 spinach 제외,
  free_fall 의 fall 은 down/from/off/into/onto 가 붙은 것만 ("fall season" 제외). KEYWORDS 를 바꾸면 lists.json 의 fingerprint 가 바뀜.
출력은 tmp → os.replace, lists.json 이 마지막 (완료 표시; 산출물 3 개의 sha256 을 "outputs" 에 기록). 같은 입력으로 다시 돌리면 아무것도 안 함
  (산출물의 실제 sha256 이 기록과 다르면 = 편집·손상 → 멈춤), 입력이 다르면 멈춤 (덮어쓰지 않음).
lists.json 의 query_source = "keyword (논문 Veo-3 query 대체, 미검수)" | "fixed (사람 검수, …)" (select motive 가 selection.json 에 옮겨 적음).
남은 문제 (Codex r1·r2 MAJOR, 2026-11-29 결정: 지금은 사람 검수를 못 함 → 그대로 둠): 기본 keyword query 는 caption 낱말만으로 고르므로 정적 장면·
  다른 뜻의 clip 이 섞일 수 있음 (논문 §F.2 는 생성 영상을 사람이 검수). queries_review.md 를 보고 고친 목록을 --query_fixed 로 주면 해소.
  결과 표·글에는 "query = keyword 로 고른 OpenVid 실제 clip (논문 Veo-3 query 대체, 미검수)" 를 명시할 것.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys

KEYWORDS = {
    "compress": [r"\bcompress(es|ed|ing|ion)?\b", r"\bsquash(es|ed|ing)?\b", r"\bsquish(es|ed|ing|y)?\b", r"\bsqueez(e|es|ed|ing)\b",
                 r"\bcrush(es|ed|ing)?\b", r"\bflatten(s|ed|ing)?\b"],
    "bounce": [r"\bbounc(e|es|ed|ing|y)\b", r"\brebound(s|ed|ing)?\b"],
    "roll": [r"\broll(s|ed|ing)? (down|across|along|over|around|toward|towards|into|off|onto|on|through)\b", r"\btumbl(e|es|ed|ing)\b"],
    "explode": [r"\bexplo(de|des|ded|ding|sion|sions|sive)\b", r"\bburst(s|ing)?\b", r"\bblast(s|ed|ing)?\b", r"\bshatter(s|ed|ing)?\b",
                r"\bfireworks?\b"],
    "float": [r"\bfloat(s|ed|ing)?\b", r"\bdrift(s|ed|ing)?\b", r"\bhover(s|ed|ing)?\b"],
    "free_fall": [r"\bfall(s|ing)? (down|from|off|into|onto)\b", r"\bfell (down|from|off|into|onto)\b", r"\bdrop(s|ped|ping)\b",
                  r"\bfree[- ]?fall(s|ing)?\b", r"\bplummet(s|ed|ing)?\b"],
    "slide": [r"\bslid(e|es|ing)\b", r"\bglid(e|es|ed|ing)\b", r"\bskid(s|ded|ding)?\b"],
    "spin": [r"\bspin(s|ning)?\b", r"\bspun\b", r"\brotat(e|es|ed|ing|ion|ions)\b", r"\btwirl(s|ed|ing)?\b", r"\bwhirl(s|ed|ing)?\b"],
    "stretch": [r"\bstretch(es|ed|ing)?\b", r"\belastic\b", r"\bdeform(s|ed|ing|ation)?\b"],
    "swing": [r"\bswing(s|ing)?\b", r"\bswung\b", r"\bsway(s|ed|ing)?\b", r"\bpendulum\b", r"\boscillat(e|es|ed|ing|ion)\b"],
}
OUTPUTS = ("queries.csv", "pool.csv", "queries_review.md")
QSRC = {"keyword": "keyword (논문 Veo-3 query 대체, 미검수)", "fixed": "fixed (사람 검수, 논문 Veo-3 query 대체)"}
_RX = {t: [re.compile(p, re.IGNORECASE) for p in ps] for t, ps in KEYWORDS.items()}


def match(caption, mtype):
    """caption 이 mtype 의 keyword 에 맞으면 처음 맞은 부분 (소문자), 아니면 None."""
    best = None
    for rx in _RX[mtype]:
        m = rx.search(caption or "")
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), m.group(0).lower())
    return None if best is None else best[1]


def file_sha(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def order_key(video, seed):
    return hashlib.sha256((video if seed == 0 else f"{seed}:{video}").encode()).hexdigest()


def stem(video):
    return os.path.splitext(os.path.basename(video))[0]


def iter_rows(csv_path, video_root, min_seconds, on_row=None):
    """OpenVid csv 의 대상 행 (원 행 dict 그대로) 을 차례로: video 파일이 있고 seconds ≥ min_seconds 인 행, 같은 video 는 **조건을 통과한 첫 행** 만.
    lists (목록 만들기) 와 db_compare (점수 찾기) 가 같은 행을 고르도록 이 함수 하나를 씀 (Codex r3). on_row(k) = 읽은 행마다 (진행 표시용)."""
    have = set(os.listdir(video_root)) if os.path.isdir(video_root) else set()
    csv.field_size_limit(sys.maxsize)
    seen = set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for c in ("video", "caption", "seconds"):
            if c not in (rd.fieldnames or []):
                raise SystemExit(f"[motive.lists] {csv_path} header 에 '{c}' 열이 없음 ({rd.fieldnames})")
        for k, r in enumerate(rd):
            if on_row is not None:
                on_row(k)
            v = r["video"]
            if not v or v in seen:
                continue
            ok = (v in have) if "/" not in v else os.path.isfile(os.path.join(video_root, v))
            if not ok:
                continue
            try:
                sec = float(r["seconds"])
            except (TypeError, ValueError):
                continue
            if not sec >= min_seconds:
                continue
            seen.add(v)
            yield r


def read_rows(csv_path, video_root, min_seconds):
    """대상 행 (파일 있음 + seconds ≥ min_seconds), 같은 video 는 조건을 통과한 첫 줄만 → {video, caption}."""
    return [{"video": r["video"], "caption": r["caption"] or ""} for r in iter_rows(csv_path, video_root, min_seconds)]


def read_fixed(path, video_root, types, rows):
    """사람이 검수한 query csv → queries (dict 목록, --types 순서 → csv 순서)."""
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        miss = [c for c in ("id", "video", "motion_type") if c not in (rd.fieldnames or [])]
        if miss:
            raise SystemExit(f"[motive.lists] --query_fixed {path}: header 에 {miss} 열이 없음 ({rd.fieldnames})")
        fx = list(rd)
    cap = {r["video"]: r["caption"] for r in rows}
    out = []
    for r in fx:
        t, v = r["motion_type"], r["video"]
        if t not in types:
            raise SystemExit(f"[motive.lists] --query_fixed: 유형 {t!r} 이 --types 에 없음 ({types})")
        if not os.path.isfile(os.path.join(video_root, v)):
            raise SystemExit(f"[motive.lists] --query_fixed: 영상이 없음 {os.path.join(video_root, v)}")
        if r["id"] != stem(v):
            raise SystemExit(f"[motive.lists] --query_fixed: id {r['id']!r} ≠ video stem {stem(v)!r}")
        c = r.get("caption") or cap.get(v, "")
        out.append({"id": r["id"], "video": v, "caption": c, "motion_type": t, "keyword": r.get("keyword") or match(c, t) or "fixed"})
    vids = [q["video"] for q in out]
    if len(set(vids)) != len(vids):
        raise SystemExit("[motive.lists] --query_fixed: 같은 video 가 둘 이상")
    return sorted(out, key=lambda q: types.index(q["motion_type"]))      # 안정 정렬: 유형 안은 csv 순서


def build(rows, types, k, n_pool, seed, allow_short, fixed=None):
    """→ queries (dict 목록), pool (dict 목록), short (type → 모자란 수, pool 포함). fixed = 검수한 query (있으면 keyword 대신)."""
    rows = sorted(rows, key=lambda r: (order_key(r["video"], seed), r["video"]))
    used, queries, short = set(), [], {}
    if fixed is not None:
        queries = list(fixed); used = {q["video"] for q in fixed}
        for t in types:
            n = sum(q["motion_type"] == t for q in fixed)
            if n < k:
                short[t] = k - n
            elif n > k:
                raise SystemExit(f"[motive.lists] --query_fixed: 유형 {t} 가 {n} 개 > --n_per_type {k}")
    for t in (types if fixed is None else []):
        got = 0
        for r in rows:
            if got == k:
                break
            if r["video"] in used:
                continue
            kw = match(r["caption"], t)
            if kw is None:
                continue
            used.add(r["video"]); got += 1
            queries.append({"id": stem(r["video"]), "video": r["video"], "caption": r["caption"], "motion_type": t, "keyword": kw})
        if got < k:
            short[t] = k - got
    rest = [r for r in rows if r["video"] not in used]
    pool_rows = rest if n_pool == 0 else rest[:n_pool]
    if n_pool and len(pool_rows) < n_pool:
        short["pool"] = n_pool - len(pool_rows)
    pool = [{"id": stem(r["video"]), "video": r["video"], "caption": r["caption"]} for r in pool_rows]
    if short:
        msg = f"[motive.lists] 모자람 (type → 부족 수): {short}"
        if not allow_short:
            raise SystemExit(msg + " → --allow_short 1 이면 경고만 하고 계속")
        print(msg + " (--allow_short 1: 기록하고 계속)", file=sys.stderr, flush=True)
    ids = [q["id"] for q in queries] + [p["id"] for p in pool]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})[:5]
        raise SystemExit(f"[motive.lists] id (video stem) 가 겹침: {dup}")
    return queries, pool, short


def review_md(queries, types, fixed):
    """검수용 markdown: 유형마다 id·keyword·caption (맞은 부분 굵게)."""
    L = ["# MOTIVE query 검수 목록", "",
         "논문 query (Veo-3 생성, 비공개) 를 OpenVid 실제 clip 으로 대체. " +
         ("사람이 검수한 --query_fixed 목록." if fixed else "caption keyword 자동 선택 (lists.KEYWORDS) — 영상을 보고 맞지 않는 줄을 고쳐 --query_fixed 로 다시."), ""]
    for t in types:
        qs = [q for q in queries if q["motion_type"] == t]
        L += [f"## {t} ({len(qs)})", "", "| id | keyword | caption |", "|---|---|---|"]
        for q in qs:
            c = q["caption"].replace("|", "/").replace("\n", " ")
            for rx in _RX[t]:
                c = rx.sub(lambda m: f"**{m.group(0)}**", c)
            L.append(f"| {q['id']} | {q['keyword']} | {c} |")
        L.append("")
    return "\n".join(L)


def _write_csv(path, cols, rows):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})
    os.replace(tmp, path)


def _write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True); ap.add_argument("--video_root", required=True)
    ap.add_argument("--n_pool", type=int, required=True, help="pool clip 수 (0 = query 를 뺀 전부)")
    ap.add_argument("--n_per_type", type=int, required=True)
    ap.add_argument("--types", default="compress,bounce,roll,explode,float,free_fall,slide,spin,stretch,swing")
    ap.add_argument("--min_seconds", type=float, default=5.0625, help="81 frame @ 16 fps")
    ap.add_argument("--out_dir", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow_short", type=int, default=0)
    ap.add_argument("--query_fixed", default="", help="사람이 검수한 query csv (id, video, motion_type[, caption, keyword]); 있으면 keyword 선택 대신")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    from utils_local.motive.outpath import check_out
    check_out(a.out_dir, "motive.lists")                     # 출력은 ROOT/workdir 아래만 (Codex r3·r4)
    types = [t.strip() for t in a.types.split(",") if t.strip()]
    bad = [t for t in types if t not in KEYWORDS]
    if bad or not types or len(set(types)) != len(types):
        raise SystemExit(f"[motive.lists] --types 가 이상함 {types} (모르는 것 {bad}; 쓸 수 있는 것 {list(KEYWORDS)})")
    if a.n_per_type < 1 or a.n_pool < 0:
        raise SystemExit("[motive.lists] --n_per_type ≥ 1, --n_pool ≥ 0")
    rows = read_rows(a.csv, a.video_root, a.min_seconds)
    fixed = read_fixed(a.query_fixed, a.video_root, types, rows) if a.query_fixed else None
    queries, pool, short = build(rows, types, a.n_per_type, a.n_pool, a.seed, a.allow_short, fixed)
    args = {"query_fixed": os.path.abspath(a.query_fixed) if a.query_fixed else "", "csv": os.path.abspath(a.csv), "video_root": os.path.abspath(a.video_root), "n_pool": a.n_pool, "n_per_type": a.n_per_type,
            "types": types, "min_seconds": a.min_seconds, "seed": a.seed, "allow_short": a.allow_short}
    content = hashlib.sha256(json.dumps([queries, pool], ensure_ascii=False).encode()).hexdigest()[:16]
    fp = hashlib.sha256(json.dumps({"args": {k: v for k, v in args.items() if k not in ("csv", "video_root", "query_fixed")}, "csv_sha256": file_sha(a.csv),
                                    "eligible": hashlib.sha256("\n".join(sorted(r["video"] for r in rows)).encode()).hexdigest(),
                                    "keywords": KEYWORDS,
                                    "query_fixed": file_sha(a.query_fixed) if a.query_fixed else ""}, sort_keys=True).encode()).hexdigest()[:16]
    os.makedirs(a.out_dir, exist_ok=True)
    jp = os.path.join(a.out_dir, "lists.json")
    if os.path.exists(jp):
        old = json.load(open(jp, encoding="utf-8"))
        if old.get("fingerprint") == fp and old.get("content") == content:
            rec = old.get("outputs") or {}
            bad = [f for f in OUTPUTS if not os.path.isfile(os.path.join(a.out_dir, f)) or rec.get(f) != file_sha(os.path.join(a.out_dir, f))]
            if bad:                                                   # 편집·손상된 목록을 완료로 치지 않음 (Codex r2)
                raise SystemExit(f"[motive.lists] {a.out_dir} 의 {bad} 가 lists.json 의 sha256 과 다르거나 없음 (편집·손상?) → 옛 폴더를 옮기고 다시")
            print(f"[motive.lists] 이미 끝남 (같은 입력): {a.out_dir}"); return 0
        raise SystemExit(f"[motive.lists] {jp} 가 다른 입력으로 만들어짐 (fingerprint {old.get('fingerprint')} ≠ {fp}) → 다른 --out_dir 을 쓰거나 옛 것을 옮기기")
    _write_csv(os.path.join(a.out_dir, "queries.csv"), ["id", "video", "caption", "motion_type", "keyword"], queries)
    _write_csv(os.path.join(a.out_dir, "pool.csv"), ["id", "video", "caption"], pool)
    t = os.path.join(a.out_dir, f"queries_review.md.tmp.{os.getpid()}")
    with open(t, "w", encoding="utf-8") as f:
        f.write(review_md(queries, types, bool(a.query_fixed)))
    os.replace(t, os.path.join(a.out_dir, "queries_review.md"))
    counts = {"eligible": len(rows), "queries": len(queries), "pool": len(pool),
              "per_type": {t: sum(q["motion_type"] == t for q in queries) for t in types},
              "matches_per_type": {t: sum(match(r["caption"], t) is not None for r in rows) for t in types}}
    _write_json(jp, {"args": args, "counts": counts, "short": short, "csv_sha256": file_sha(a.csv), "keywords": KEYWORDS,
                     "order": "sha256(video) asc" if a.seed == 0 else f"sha256('{a.seed}:'+video) asc", "query_source": QSRC["fixed" if a.query_fixed else "keyword"],
                     "query_note": "paper queries = Veo-3 generated, unreleased -> replaced by real OpenVid clips", "fingerprint": fp, "content": content,
                     "query_fixed_sha256": file_sha(a.query_fixed) if a.query_fixed else None,
                     "outputs": {f: file_sha(os.path.join(a.out_dir, f)) for f in OUTPUTS}})
    print(f"[Done] motive.lists: query {len(queries)} ({counts['per_type']}) pool {len(pool)} / 대상 {len(rows)} → {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
