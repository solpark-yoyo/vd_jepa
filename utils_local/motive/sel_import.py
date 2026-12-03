"""[motive] 다른 data key 에서 이미 만든 선택을 읽기 전용으로 가져옴 (CPU; motive_body.sh 의 SEL_FROM, 2026-12-02). 원본 폴더에는 쓰지 않음.

  python -m utils_local.motive.sel_import copy --arm <arm> --src <원본 arm 폴더>/record/selection --pool_list <원본 lists/pool_valid.csv> --out_dir <새 arm 폴더>/record/selection \
      --video_root <OpenVid 원본 폴더> --ref_meta <원본 _data/…/record/ftwin_clips/_meta>
  python -m utils_local.motive.sel_import union --sel <새 selection 폴더> [--sel …] --pool_list <원본 pool_valid.csv> --out <union.csv>
copy: selection.json·selected.csv 를 byte 그대로 복사 + sel_import.json {arm, src, selection·selected sha256, pool_list sha256, fingerprint, res_dependent}.
  확인: rule·name·window 가 arm 과 맞음, outputs 의 selected.csv sha256 = 지금 파일, inputs.pool_list = 지금 pool_valid.csv, id 가 pool 안·중복 없음·K 개.
  영상 내용 (Codex r1 official): pool 전부 (고른 clip 포함) 의 지금 원본 파일 sha256 = --ref_meta/<id>.json 의 src.sha256 (ft_window 가 기록).
    기록이 없거나 하나라도 다르면 멈춤 (확인하지 못한 선택은 가져오지 않음). 이 기록은 ft_window 를 돌린 때 (2026-12-02) 의 것이라 그 전의 변경은 못 봄;
    pool 1000 개는 wmreward (2026-11-30) 의 video_sha 와 모두 같음을 따로 확인함 (SHELLS.md).
  설치: 옆 임시 폴더 (<out_dir>.sel_import.tmp) 에 세 파일을 쓴 뒤 폴더째 rename → 끊겨도 부분 복사가 남지 않고 같은 명령으로 다시 됨.
  res_dependent = 원본 해상도의 latent·flow 로 고른 선택 (motive·motive_wo_motion_mask·motion_magnitude) → 표 아래에 "선택 재사용" 으로 적힘.
  이어 하기: sel_import.json 과 두 파일이 같으면 아무것도 안 함, 다르면 (또는 sel_import.json 없는 selection.json 이 있으면) 멈춤.
union: 고른 clip 의 합집합을 pool 순서·pool 의 열 그대로 씀 (latents --list; 선택한 clip 만 latent 를 만듦). 가져온 폴더 (sel_import.json 있음) 만 받음.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

RULES = {"random": ("random", "random"), "motion_magnitude": ("motion_mag", "motion_mag"), "motive": ("motive", "motive"),
         "motive_wo_motion_mask": ("motive", "motive_wo_motion_mask"), "voe_surprise": ("voe", "voe_surprise"), "wmreward": ("wmreward", "wmreward"),
         "vjepa_feat": ("vjepa_feat", "vjepa_feat"), "voe_ftwin": ("voe", "voe_ftwin"), "wmreward_ftwin": ("wmreward", "wmreward_ftwin"),
         "vjepa_feat_ftwin": ("vjepa_feat", "vjepa_feat_ftwin")}        # full_ft 는 pool 전부의 latent 가 필요해 제외
RES_DEP = ("motive", "motive_wo_motion_mask", "motion_magnitude")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rows_of(p, cols):
    with open(p, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if any(c not in (rd.fieldnames or []) for c in cols):
            raise SystemExit(f"[sel_import] {p}: {cols} 열이 필요함 ({rd.fieldnames})")
        return rd.fieldnames, list(rd)


def put(path, data):
    t = f"{path}.tmp.{os.getpid()}"
    with open(t, "wb") as f:
        f.write(data)
    os.replace(t, path)


def check_content(a, pool):
    """pool 의 지금 원본 sha256 = ref_meta 의 기록. → [[id, sha]] 의 sha256 (기록용)."""
    from utils_local.motive.common import content_sha, flush_sha_cache
    from utils_local.common.progress import pbar
    miss, bad, rec = [], [], []
    for r in pbar(pool, desc="[sel_import] 원본 sha256", unit="clip"):
        p, v = os.path.join(a.ref_meta, r["id"] + ".json"), os.path.join(a.video_root, r["video"])
        try:
            m = json.load(open(p, encoding="utf-8")); ref = m["src"]["sha256"] if (m["id"], m["video"]) == (r["id"], r["video"]) else None
        except (OSError, ValueError, KeyError, TypeError):
            ref = None
        if not ref or not os.path.isfile(v):
            miss.append(r["id"]); continue
        if content_sha(v) != ref:
            bad.append(r["id"])
        rec.append([r["id"], ref])
    flush_sha_cache()
    if miss or bad:
        raise SystemExit(f"[sel_import] 선택 때의 영상과 같은지 확인 실패: 기록·원본 없음 {len(miss)} (예 {miss[:3]}), 내용이 바뀜 {len(bad)} (예 {bad[:3]}) → 가져오지 않음")
    return hashlib.sha256(json.dumps(rec).encode()).hexdigest()


def cmd_copy(a):
    from utils_local.motive.outpath import check_out
    check_out(a.out_dir, "sel_import")
    if os.path.realpath(a.src) == os.path.realpath(a.out_dir):
        raise SystemExit("[sel_import] 원본과 출력이 같은 폴더")
    if a.arm not in RULES:
        raise SystemExit(f"[sel_import] 가져올 수 없는 arm {a.arm} (full_ft 는 pool 전부의 latent 가 필요해 제외)")
    js, cs = os.path.join(a.src, "selection.json"), os.path.join(a.src, "selected.csv")
    for p in (js, cs, a.pool_list):
        if not os.path.isfile(p):
            raise SystemExit(f"[sel_import] 없음: {p} (원본 data key 에서 select 를 먼저)")
    d = json.load(open(js, encoding="utf-8"))
    win = (d.get("window") or {}).get("name")
    if (d.get("rule"), d.get("name")) != RULES[a.arm] or (win == "ft") != a.arm.endswith("_ftwin"):
        raise SystemExit(f"[sel_import] {js}: rule {d.get('rule')} name {d.get('name')} window {win} 가 arm {a.arm} 과 다름")
    if (d.get("outputs") or {}).get("selected.csv") != sha(cs):
        raise SystemExit(f"[sel_import] {cs} 가 selection.json 의 sha256 과 다름 (손으로 고침?)")
    if d["inputs"].get("pool_list") != sha(a.pool_list):
        raise SystemExit(f"[sel_import] {js} 의 pool_list 가 지금 {a.pool_list} 와 다름")
    ids = [r["id"] for r in rows_of(cs, ["id"])[1]]
    prow = rows_of(a.pool_list, ["id", "video", "caption"])[1]; pool = {r["id"] for r in prow}
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= pool or d.get("K") != len(ids):
        raise SystemExit(f"[sel_import] {cs}: id 가 비었거나 겹치거나 pool 밖이거나 K ({d.get('K')}) 와 다름")
    rec = {"arm": a.arm, "src": os.path.realpath(a.src), "selection_sha256": sha(js), "selected_sha256": sha(cs), "pool_list_sha256": sha(a.pool_list),
           "content_ref": {"dir": os.path.realpath(a.ref_meta), "n": len(prow), "sha256": check_content(a, prow)}, "fingerprint": d.get("fingerprint"), "res_dependent": a.arm in RES_DEP}
    o = {n: os.path.join(a.out_dir, n) for n in ("selection.json", "selected.csv", "sel_import.json")}
    if any(os.path.lexists(p) for p in o.values()):
        same = os.path.isfile(o["sel_import.json"]) and json.load(open(o["sel_import.json"])) == rec \
            and all(os.path.isfile(o[n]) and sha(o[n]) == rec[k] for n, k in (("selection.json", "selection_sha256"), ("selected.csv", "selected_sha256")))
        if same:
            print(f"[sel_import] 이미 끝남: {a.out_dir}"); return 0
        raise SystemExit(f"[sel_import] {a.out_dir} 에 다른 선택이 있음 (덮어쓰지 않음)")
    tmp = a.out_dir.rstrip("/") + ".sel_import.tmp"; check_out(tmp, "sel_import")
    if os.path.islink(tmp) or os.path.islink(a.out_dir):
        raise SystemExit(f"[sel_import] symlink 에는 쓰지 않음: {a.out_dir}")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)                                            # 끊긴 우리 임시 폴더
    os.makedirs(tmp)
    put(os.path.join(tmp, "selected.csv"), open(cs, "rb").read()); put(os.path.join(tmp, "selection.json"), open(js, "rb").read())
    put(os.path.join(tmp, "sel_import.json"), json.dumps(rec, indent=1, ensure_ascii=False).encode())
    if sha(os.path.join(tmp, "selected.csv")) != rec["selected_sha256"] or sha(os.path.join(tmp, "selection.json")) != rec["selection_sha256"]:
        raise SystemExit(f"[sel_import] 복사하는 사이 원본이 바뀜: {a.src}")
    os.rename(tmp, a.out_dir)                                         # 폴더째 설치 (out_dir 가 비었거나 없을 때만; 안에 무엇이 있으면 OSError)
    print(f"[Done] sel_import {a.arm}: {len(ids)} clip ← {a.src}{' (원본 해상도에서 고른 선택)' if rec['res_dependent'] else ''}")
    return 0


def cmd_union(a):
    from utils_local.motive.outpath import check_out
    check_out(a.out, "sel_import")
    cols, pool = rows_of(a.pool_list, ["id", "video", "caption"]); want = set()
    for s in a.sel:
        q = os.path.join(s, "sel_import.json")
        rec = json.load(open(q)) if os.path.isfile(q) else {}
        if rec.get("pool_list_sha256") != sha(a.pool_list) or rec.get("selected_sha256") != sha(os.path.join(s, "selected.csv")):
            raise SystemExit(f"[sel_import] {s}: 가져온 선택이 아니거나 바뀜 (select 단계를 먼저)")
        want |= {r["id"] for r in rows_of(os.path.join(s, "selected.csv"), ["id"])[1]}
    keep = [r for r in pool if r["id"] in want]
    if len(keep) != len(want):
        raise SystemExit("[sel_import] pool 에 없는 id 가 있음")
    import io
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows(keep)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); put(a.out, buf.getvalue().encode())
    print(f"[Done] sel_import union: {len(keep)} clip ({len(a.sel)} 선택) → {a.out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("copy"); c.add_argument("--arm", required=True); c.add_argument("--src", required=True); c.add_argument("--out_dir", required=True)
    c.add_argument("--video_root", required=True); c.add_argument("--ref_meta", required=True)
    u = sub.add_parser("union"); u.add_argument("--sel", action="append", required=True); u.add_argument("--out", required=True)
    for p in (c, u):
        p.add_argument("--pool_list", required=True)
    a = ap.parse_args(argv)
    return cmd_copy(a) if a.cmd == "copy" else cmd_union(a)


if __name__ == "__main__":
    sys.exit(main())
