"""[motive] 학습 DB 자체 평가 (2026-12-02 사용자: "MOTIVE 보다 random 이 이상하게 높음 → 고른 100 clip 자체도 평가").
arm 이 고른 학습 clip (record/selection/selected.csv) 을 VideoPhy·VideoPhy-2 (기존 physbench.videophy_eval 그대로) 로 채점하고, DB 끼리 비교.

  python -m utils_local.motive.db_eval paths --db_cmd "<motive_body.sh STAGES=db DRY_RUN 의 db_compare 줄>" --arms motive,random [--clip_mode ft|orig] [--H 352 --W 640 --T 81 --fps 16]
      → stdout: OUT·VIDEOS·CAPTIONS·EVAL_VP·EVAL_VP2·RECORD_VP (shell 이 videophy_eval 을 부를 자리; key=value)
  python -m utils_local.motive.db_eval clips --db_cmd "…" --arms motive,random [--clip_mode ft] [--batch_size 8]   (CPU)
  python -m utils_local.motive.db_eval table --db_cmd "…" --arms motive,random [--clip_mode ft] [--n_boot 10000] [--n_perm 10000] [--seed 0]  (CPU)

arm 과 경로: --db_cmd = motive_body.sh 의 db 단계가 찍는 `python -m utils_local.motive.db_compare --sel <arm>=<selected.csv> … --pool_list …` 한 줄
  (shell 이 DRY_RUN 으로 얻음 → arm 폴더·data key 를 몸통과 따로 계산하지 않음). arm = 그 --sel 이름들, 또는 'pool' (pool_valid.csv 전체 = 모든 arm 의
  상위 집합: pool 을 한 번 채점하면 모든 arm 의 표가 나옴). 출력 = <motive>/_db_eval/<data key>/{results,eval,record}/ (outpath.check_out).
clip (--clip_mode):
  ft (기본) = FT 와 똑같은 전처리: utils_local.motive.clip_io.load_clip (clip **시작부터** T frame @ fps, 짧은 변 resize + 가운데 crop H×W —
       FT latent (latents.py) 가 쓰는 구간 = clip 시작, VoE·WMReward 점수의 '가운데 4 초' 가 아님) → mp4 (libx264 yuv420p crf 18, fps) 를
       record/clips/ft_<H>x<W>x<T>_fps<fps>/<id>.mp4 에 (id 마다 한 번, arm 사이에 공유). 이어 하기: <id>.json 지문 (원본 크기·sha256, PREP, T·fps·H·W,
       writer) 이 같으면 건너뜀. --batch_size = 동시에 decode 하는 clip 수 (thread), tqdm.
  orig = 원본 파일 그대로 (VIDEOS = video_root, 파일 이름 = pool 의 video).
평가: captions.csv (video = 파일 이름, caption = OpenVid caption) = 지금 --arms 의 id 합집합 → 한 폴더를 한 번 채점 (같은 clip 을 두 번 채점하지 않음),
  arm 표는 id 로 골라냄. VideoPhy-2 는 shell 이 vp2_retry 로 (파싱 실패만 다시).
표 (table):
  eval/<mode>/db_eval_<arms>.{md,json}: arm 마다 VideoPhy SA·PC (≥0.5 비율), VideoPhy-2 SA·PC (≥4 비율), 0–1 소수 2 자리 + bootstrap 95% CI (clip 재표집).
    짝 비교 (Codex r2): 주 = 전체 선택 DB 의 비율 차이 A − B, CI = 합집합 clip id 재표집 bootstrap (A·B 소속 표시를 같이 끌고 다님),
    p = 겹친 clip 을 뺀 차집합끼리 permutation (n_perm, seed; 양쪽, (k+1)/(n+1)); 보조 = 차집합 평균 차이. 기본 짝 = 다른 arm 마다 − random.
    VideoPhy-2 점수 1–5 밖 (파싱 실패) · VideoPhy 0–1 밖 · 빠진 clip 이 있으면 표를 만들지 않고 목록을 알림.
  record/<mode>/db_aux_<arms>.{md,json} (보조): flow mag_mean (<data>/flow/<flow_mode>/<id>.npz), OpenVid motion·aesthetic score·seconds
    (lists.iter_rows 와 같은 행), caption 의 물리 keyword 비율 (lists.KEYWORDS 10 종 중 하나라도 맞음 + 종류별; lists.match), caption 길이 (낱말 수).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import sys

import numpy as np

from utils_local.phyco.arm_eval import boot

WRITER = "pyav libx264 yuv420p crf 18"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------- 경로·목록
def parse_db_cmd(line):
    """db_compare 명령 줄 → {sel: {arm: selected.csv}, pool_list, csv}."""
    toks = shlex.split(line.strip().lstrip("+").strip())
    if "utils_local.motive.db_compare" not in toks:
        raise SystemExit(f"[db_eval] --db_cmd 가 db_compare 명령이 아님: {line[:120]}")
    sel, out = {}, {}
    for i, t in enumerate(toks):
        if t in ("--sel", "--pool_list", "--csv", "--flow_dir") and i + 1 < len(toks):
            v = toks[i + 1]
            if t == "--sel":
                n, _, p = v.partition("=")
                sel[n] = p
            else:
                out[t[2:]] = v
    if "pool_list" not in out:
        raise SystemExit("[db_eval] --db_cmd 에 --pool_list 가 없음")
    out["sel"] = sel
    return out


def fill_res(a, db):
    """--H·--W·--T·--fps 를 안 주면 data key 의 res=<H>x<W>x<T>/fps=<F> 에서 (motive_body.sh 와 같은 값; Codex r1 db_eval)."""
    import re
    m = re.search(r"/res=(\d+)x(\d+)x(\d+)/fps=(\d+)(/|$)", os.path.abspath(db["pool_list"]))
    for k, j in (("H", 1), ("W", 2), ("T", 3), ("fps", 4)):
        if getattr(a, k) is None:
            if not m:
                raise SystemExit(f"[db_eval] --{k} 가 없고 data key 에서도 읽을 수 없음")
            setattr(a, k, int(m.group(j)))


def layout(db, a):
    """출력 자리: <motive>/_db_eval/<data key>/…  (data key = pool_list 의 _data/<…>/record/lists 사이)."""
    fill_res(a, db)
    pl = os.path.abspath(db["pool_list"])
    head, sep, rest = pl.partition(os.sep + "_data" + os.sep)
    if not sep or os.sep + "record" + os.sep + "lists" + os.sep not in rest:
        raise SystemExit(f"[db_eval] pool_list 가 <motive>/_data/<data key>/record/lists/ 아래가 아님: {pl}")
    dkey = rest.split(os.sep + "record" + os.sep + "lists" + os.sep)[0]
    out = os.path.join(head, "_db_eval", dkey)
    mode = mode_tag(a)
    data = os.path.join(head, "_data", dkey, "record")
    return {"out": out, "mode": mode, "data": data, "dkey": dkey,
            "clips": os.path.join(out, "record", "clips", mode),
            "captions": os.path.join(out, "record", mode, "captions.csv"),
            "captions_vp2": os.path.join(out, "record", mode, "captions_vp2.csv"),
            "record_vp2": os.path.join(out, "record", mode, "videophy2_firstsent"),
            "eval_vp": os.path.join(out, "eval", mode, "videophy"), "eval_vp2": os.path.join(out, "eval", mode, "videophy2"),
            "record_vp": os.path.join(out, "record", mode, "videophy"), "eval_dir": os.path.join(out, "eval", mode),
            "record_dir": os.path.join(out, "record", mode)}


def mode_tag(a):
    return f"ft_{a.H}x{a.W}x{a.T}_fps{a.fps}" if a.clip_mode == "ft" else "orig"


SAFE_ID = re.compile(r"\A[A-Za-z0-9_-][A-Za-z0-9_.-]{0,199}\Z")          # 파일 이름 하나 (경로 문자·.. 없음; YouTube id 라 '-'·'_' 로 시작할 수 있음)


def read_pool(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if not rows or any(c not in rows[0] for c in ("id", "video", "caption")):
        raise SystemExit(f"[db_eval] {path}: id·video·caption 열이 있는 목록이어야 함")
    bad = [r["id"] for r in rows if not SAFE_ID.match(r["id"] or "") or ".." in r["id"]]
    if bad or len({r["id"] for r in rows}) != len(rows):
        raise SystemExit(f"[db_eval] {path}: 비었거나 안전하지 않거나 겹친 id (예 {bad[:3]})")
    return {r["id"]: r for r in rows}


def safe_out(path):
    """쓸 파일 하나: 허용 root 안이고 symlink 가 아니어야 함 (Codex r3)."""
    from utils_local.motive.outpath import check_out
    check_out(path, "db_eval")
    if os.path.islink(path):
        raise SystemExit(f"[db_eval] 출력 파일이 symlink: {path}")
    return path


def arm_ids(db, arms, pool):
    out = {}
    for arm in arms:
        if arm == "pool":
            out[arm] = list(pool)
            continue
        if arm not in db["sel"]:
            raise SystemExit(f"[db_eval] arm {arm} 의 selected.csv 가 --db_cmd 에 없음 (있는 것: {sorted(db['sel'])})")
        p = db["sel"][arm]
        if not os.path.isfile(p):
            raise SystemExit(f"[db_eval] {arm}: 선택 목록 없음 {p} (select 단계를 먼저)")
        ids = [r["id"] for r in csv.DictReader(open(p, newline="", encoding="utf-8"))]
        if not ids:
            raise SystemExit(f"[db_eval] {arm}: 선택 목록이 비었음 {p}")
        bad = [i for i in ids if i not in pool]
        if bad or len(set(ids)) != len(ids):
            raise SystemExit(f"[db_eval] {arm}: pool 에 없는·겹친 id (예 {bad[:3]})")
        out[arm] = ids
    return out


def vname(a, pool, i):
    """평가 폴더 안 파일 이름: ft = <id>.mp4, orig = 원본 파일 이름."""
    if a.clip_mode == "ft":
        return f"{i}.mp4"
    v = pool[i]["video"]
    if "/" in v:
        raise SystemExit(f"[db_eval] --clip_mode orig 는 video_root 바로 아래 파일만: {v}")
    return v


# ---------------------------------------------------------------- clip
def clip_conf(a, pool, i):
    from utils_local.motive.clip_io import PREP
    from utils_local.motive.common import src_fp
    return {"src": src_fp(a.video_root, pool[i]["video"]), "prep": PREP, "T": a.T, "fps": a.fps, "H": a.H, "W": a.W, "writer": WRITER}


def write_mp4(path, u8, fps):
    """u8 [T, 3, H, W] uint8 → mp4 (tmp → rename)."""
    import av
    arr = u8.permute(0, 2, 3, 1).contiguous().numpy()
    tmp = f"{path}.tmp.{os.getpid()}.mp4"
    with av.open(tmp, "w") as c:
        s = c.add_stream("libx264", rate=int(fps))
        s.width, s.height, s.pix_fmt = arr.shape[2], arr.shape[1], "yuv420p"
        s.options = {"crf": "18"}
        for fr in arr:
            for p in s.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    os.replace(tmp, path)


def make_clip(a, pool, i, d, loader=None):
    """→ (id, 'done'|'made'|'short')."""
    mp4, js = safe_out(os.path.join(d, f"{i}.mp4")), safe_out(os.path.join(d, f"{i}.json"))
    conf = clip_conf(a, pool, i)
    if conf["src"]["sha256"] is None:
        raise SystemExit(f"[db_eval] 원본 없음: {os.path.join(a.video_root, pool[i]['video'])}")
    if os.path.isfile(mp4) and os.path.isfile(js):
        try:
            if json.load(open(js)) == conf:
                return i, "done"
        except ValueError:
            pass
    if loader is None:
        from utils_local.motive.clip_io import load_clip as loader
    x = loader(os.path.join(a.video_root, pool[i]["video"]), a.T, a.fps, a.H, a.W)
    if x is None:
        return i, "short"
    write_mp4(mp4, x, a.fps)
    tmp = f"{js}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(conf, f)
    os.replace(tmp, js)
    return i, "made"


def norm_cap(c):
    """captions.csv 의 caption = OpenVid caption 의 공백 정규화 (write_captions·check_scored 공통)."""
    return " ".join((c or "").split())


# ---------------------------------------------------------------- VideoPhy-2 caption (공식 generate max_length 256 = prompt 포함)
VP2_MAX_LEN, VP2_MARGIN, VIDEO_TOK = 256, 64, 65     # 공식 inference.py generate_kwargs max_length · 답 여유 · processor 의 <|video|> 길이 (media_info 65)
VP2_RULE = "first sentence (없으면 앞 40 낱말), prompt 전체 ≤ 256 − 64 token 이 되도록 caption 의 뒤 token 을 자름"


def first_sentence(c, n_words=40):
    import re
    c = norm_cap(c)
    m = re.search(r"[.!?](\s|$)", c)
    return c[:m.start() + 1] if m else " ".join(c.split()[:n_words])


def vp2_counter(ckpt):
    """caption → 공식 SA prompt 의 입력 token 수 (LlamaTokenizer (ckpt) 로 PROMPT_SA 를 세고, '<|video|>' 글 token 을 processor 의 65 media token 으로 바꿈)."""
    import importlib.util
    from transformers.models.llama.tokenization_llama import LlamaTokenizer
    from utils_local.common.baselines import baseline_dir
    spec = importlib.util.spec_from_file_location("vp2_template", baseline_dir("VideoREPA", "evaluation", "VIDEOPHY2", "template.py"))
    tm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tm)
    tok = LlamaTokenizer.from_pretrained(ckpt, legacy=True)
    vt = len(tok("<|video|>", add_special_tokens=False)["input_ids"])
    def count(c):
        return len(tok(tm.PROMPT_SA.format(caption=c))["input_ids"]) - vt + VIDEO_TOK
    count.encode = lambda c: tok(c, add_special_tokens=False)["input_ids"]
    count.decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
    return count


def vp2_caption(c, count):
    """첫 문장 (없으면 앞 40 낱말) → 입력 token 수가 VP2_MAX_LEN − VP2_MARGIN 을 넘으면 caption 의 뒤 token 을 하나씩 뺌 (Codex r3). → (caption, token 수).
    넘지 않으면 첫 문장 그대로. 끝에 길이·빈 글을 검증."""
    full = first_sentence(c); limit = VP2_MAX_LEN - VP2_MARGIN; c, n = full, count(full)
    if n > limit:
        ids = count.encode(full)
        while ids and n > limit:
            ids = ids[:-1]; c = norm_cap(count.decode(ids)); n = count(c)
    if not c or n > limit:
        raise SystemExit(f"[db_eval] VideoPhy-2 caption 을 {limit} token 안의 글로 만들 수 없음 ({n} token): {full[:60]!r}")
    return c, n


def ordered_ids(path, a, pool, ids):
    """captions 파일의 줄 순서: 이미 있는 줄을 그 순서대로 (지금 arm 에 없어도) 앞에 두고 새 id 를 뒤에 (id 순). videophy_eval 은 목록을 batch 로 끊고 빠진 점수가
    있는 batch 를 통째로 다시 재므로, 새 clip 을 사이에 끼우면 이미 잰 clip 이 다른 batch 구성으로 다시 채점됨 (Codex r3 확인). 처음이면 id 순."""
    old = []
    if os.path.isfile(path):
        by = {vname(a, pool, i): i for i in pool}
        names = [r["video"] for r in csv.DictReader(open(path, newline="", encoding="utf-8"))]
        bad = [n for n in names if n not in by]
        if bad or len(set(names)) != len(names):
            raise SystemExit(f"[db_eval] {path}: 지금 pool 에 없는·겹친 영상 (예 {bad[:3]}) → 옛 captions 를 옮긴 뒤 다시")
        old = [by[n] for n in names]
    return old + sorted(set(ids) - set(old))


def write_vp2_captions(L, a, pool, ids, count):
    """captions_vp2.csv (video, caption = vp2_caption) + captions_vp2.json (규칙·token 수)."""
    out = safe_out(L["captions_vp2"]); os.makedirs(os.path.dirname(out), exist_ok=True)
    rows, ntok = [], {}; ids = ordered_ids(out, a, pool, ids)
    for i in ids:
        c, n = vp2_caption(pool[i]["caption"], count); rows.append([vname(a, pool, i), c]); ntok[vname(a, pool, i)] = n
    tmp = f"{out}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["video", "caption"]); w.writerows(rows)
    os.replace(tmp, out)
    write(out[:-4] + ".json", json.dumps({"rule": VP2_RULE, "max_length": VP2_MAX_LEN, "margin": VP2_MARGIN, "video_tokens": VIDEO_TOK,
                                          "max_tokens": max(ntok.values()) if ntok else None, "tokens": ntok}, indent=1, ensure_ascii=False))
    return rows


def cmd_vp2caps(a, count=None):
    db = parse_db_cmd(a.db_cmd); L = layout(db, a); check_tree(L); pool = read_pool(db["pool_list"])
    ids = sorted({i for v in arm_ids(db, a.arms, pool).values() for i in v})
    rows = write_vp2_captions(L, a, pool, ids, count or vp2_counter(a.vp2_ckpt))
    print(f"[Done] db_eval vp2caps: {len(rows)} → {L['captions_vp2']}", flush=True)
    return 0


def write_captions(path, a, pool, ids, vp_batch=0):
    safe_out(path); new = ordered_ids(path, a, pool, ids)
    n_old = sum(1 for _ in csv.DictReader(open(path, newline="", encoding="utf-8"))) if os.path.isfile(path) else 0
    if vp_batch and len(new) > n_old and n_old % vp_batch:
        print(f"[warn] [db_eval] 이미 있는 {n_old} 줄이 VP_BATCH {vp_batch} 의 배수가 아님 → 마지막 batch 의 clip {n_old % vp_batch} 개는 새 clip 과 함께 다시 채점됨", flush=True)
    ids = new
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["video", "caption"])
        for i in ids:
            w.writerow([vname(a, pool, i), norm_cap(pool[i]["caption"])])
    os.replace(tmp, path)


def cmd_clips(a, loader=None):
    from concurrent.futures import ThreadPoolExecutor
    from utils_local.common.progress import pbar
    from utils_local.motive.outpath import check_out
    db = parse_db_cmd(a.db_cmd); L = layout(db, a); check_tree(L); pool = read_pool(db["pool_list"])
    ids_by = arm_ids(db, a.arms, pool)
    ids = sorted({i for v in ids_by.values() for i in v})
    check_out(L["out"], "db_eval")
    if a.clip_mode == "ft":
        check_out(L["clips"], "db_eval"); os.makedirs(L["clips"], exist_ok=True)
        if os.path.realpath(L["clips"]) != os.path.join(os.path.realpath(L["out"]), os.path.relpath(L["clips"], L["out"])):
            raise SystemExit(f"[db_eval] clip 폴더가 symlink 로 _db_eval 밖을 가리킴: {L['clips']} → {os.path.realpath(L['clips'])}")
        short, made = [], 0
        with ThreadPoolExecutor(max(1, a.batch_size)) as ex, pbar(total=len(ids), desc="[db_eval] clip", unit="clip") as bar:
            for i, st in ex.map(lambda x: make_clip(a, pool, x, L["clips"], loader), ids):
                short += [i] if st == "short" else []; made += st == "made"; bar.update(1)
        try:
            from utils_local.motive.common import flush_sha_cache
            flush_sha_cache()
        except ImportError:
            pass
        if short:
            raise SystemExit(f"[db_eval] frame 이 모자란 clip {len(short)} 개 (예 {short[:3]}) — pool_valid 인데 이상함, 확인")
        print(f"[db_eval] clip {len(ids)} 개 ({made} 새로) → {L['clips']}", flush=True)
    write_captions(L["captions"], a, pool, ids, a.vp_batch)
    print(f"[Done] db_eval clips: arms {a.arms} · id {len(ids)} · captions {L['captions']}", flush=True)
    return 0


def check_tree(L):
    """출력 하위 경로 (clips·captions·eval·record) 의 realpath 가 <out> 의 realpath 아래 같은 상대 자리인지 (symlink 로 밖을 가리키지 않게; Codex r2)."""
    from utils_local.motive.outpath import check_out
    ro = os.path.realpath(L["out"])
    for k in ("clips", "captions", "captions_vp2", "eval_vp", "eval_vp2", "record_vp", "record_vp2", "eval_dir", "record_dir"):
        check_out(L[k], "db_eval")
        if os.path.realpath(L[k]) != os.path.join(ro, os.path.relpath(L[k], L["out"])):
            raise SystemExit(f"[db_eval] {k} 경로가 symlink 로 다른 곳을 가리킴: {L[k]} → {os.path.realpath(L[k])}")
    for top in ("eval", "record"):                                     # 안의 기존 파일·폴더 symlink (평가기가 따라가 밖을 덮어쓸 수 있음; Codex r3)
        for dp, dn, fn in os.walk(os.path.join(L["out"], top)):
            ln = [x for x in dn + fn if os.path.islink(os.path.join(dp, x))]
            if ln:
                raise SystemExit(f"[db_eval] 출력 폴더 안에 symlink 가 있음: {os.path.join(dp, ln[0])}")


def cmd_paths(a):
    db = parse_db_cmd(a.db_cmd); L = layout(db, a); check_tree(L)
    vids = L["clips"] if a.clip_mode == "ft" else os.path.abspath(a.video_root)
    for k, v in (("OUT", L["out"]), ("VIDEOS", vids), ("CAPTIONS", L["captions"]), ("CAPTIONS_VP2", L["captions_vp2"]), ("EVAL_VP", L["eval_vp"]),
                 ("EVAL_VP2", L["eval_vp2"]), ("RECORD_VP", L["record_vp"]), ("RECORD_VP2", L["record_vp2"])):
        print(f"{k}={v}")
    return 0


# ---------------------------------------------------------------- 표
def read_scores(path, lo, hi, what):
    if not os.path.isfile(path):
        raise SystemExit(f"[db_eval] {what}: 점수 없음 {path} (vp·vp2 단계를 먼저)")
    out, bad = {}, []
    for r in csv.DictReader(open(path, newline="")):
        try:
            sa, pc = float(r["sa"]), float(r["pc"])
        except (KeyError, ValueError):
            bad.append(r.get("video")); continue
        if not (math.isfinite(sa) and math.isfinite(pc) and lo <= sa <= hi and lo <= pc <= hi):
            bad.append(r["video"]); continue
        out[os.path.basename(r["video"])] = (sa, pc)
    return out, bad


def union_boot(val, A, B, n_boot, seed):
    """주 추정 (Codex r2 db_eval): 전체 선택 DB 의 비율 차이 mean(A) − mean(B). CI = 합집합 clip id 를 재표집 (각 clip 의 A·B 소속 표시를 같이
    끌고 다님 → 두 arm 이 함께 고른 clip 의 의존성 보존). val: id → 값."""
    from utils_local.common.progress import pbar
    U = sorted(set(A) | set(B)); v = np.array([val[i] for i in U], float)
    ina = np.array([i in set(A) for i in U]); inb = np.array([i in set(B) for i in U])
    obs = float(v[ina].mean() - v[inb].mean())
    rng = np.random.default_rng(seed); bs = []
    for _ in pbar(range(n_boot), desc="[db_eval] union bootstrap", unit="회"):
        k = rng.integers(0, len(U), len(U)); a_, b_ = ina[k], inb[k]
        if a_.any() and b_.any():
            bs.append(v[k][a_].mean() - v[k][b_].mean())
    return {"diff": obs, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_boot_used": len(bs), "n_union": len(U)}


def unpaired(x, y, n_boot, n_perm, seed):
    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = float(x.mean() - y.mean())
    rng = np.random.default_rng(seed)
    from utils_local.common.progress import pbar
    bs = [x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in pbar(range(n_boot), desc="[db_eval] bootstrap", unit="회")]
    rng = np.random.default_rng(seed)
    allv = np.concatenate([x, y]); k = 0
    for _ in pbar(range(n_perm), desc="[db_eval] permutation", unit="회"):
        p = rng.permutation(allv)
        k += abs(p[:len(x)].mean() - p[len(x):].mean()) >= abs(obs) - 1e-12
    return {"diff": obs, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p_perm": (k + 1) / (n_perm + 1), "n_perm": n_perm}


MAIN = [("vp_sa", "vp", 0, 0.5, "VideoPhy SA↑"), ("vp_pc", "vp", 1, 0.5, "VideoPhy PC↑"), ("vp2_sa4", "vp2", 0, 4, "VideoPhy-2 SA↑"), ("vp2_pc4", "vp2", 1, 4, "VideoPhy-2 PC↑")]


def default_pairs(arms):
    return [(x, "random") for x in arms if x not in ("random", "pool")] if "random" in arms else []


def flow_dir_of(a, db, L):
    """--flow_mode 의 flow 폴더 (<data>/flow/<mode>); db 명령의 --flow_dir 와 mode 가 다르면 멈춤."""
    d = os.path.join(L["data"], "flow", a.flow_mode)
    if db.get("flow_dir") and os.path.abspath(db["flow_dir"]) != os.path.abspath(d):
        raise SystemExit(f"[db_eval] --flow_mode {a.flow_mode} 의 폴더 {d} ≠ 몸통 db 명령의 --flow_dir {db['flow_dir']} (FLOW_MODE 를 맞출 것)")
    return d


def check_scored(a, L, pool, need_ids):
    """점수 기록이 지금 clip·caption·평가기의 것인지 (Codex r1 db_eval): videophy_eval 의 <record>/<bench>_fingerprint.json 의 ckpt 지문 = 지금 ckpt,
    영상마다 {caption sha, 크기, sha256} = 지금 파일·captions.csv; ft clip 은 <id>.json 지문 = 지금 원본·전처리. 다르면 멈춤."""
    from utils_local.physbench import videophy_eval as VE
    rd = lambda p: {r["video"]: r["caption"] for r in csv.DictReader(open(p, newline="", encoding="utf-8"))} if os.path.isfile(p) else {}
    vdir = L["clips"] if a.clip_mode == "ft" else os.path.abspath(a.video_root)
    bad = []
    count = None
    for bench, ck in (("videophy", a.vp1_ckpt), ("videophy2", a.vp2_ckpt)):
        caps = rd(L["captions"] if bench == "videophy" else L["captions_vp2"])     # VP = 전체 caption, VP-2 = 첫 문장 (captions_vp2.csv)
        want_cap = norm_cap
        if bench == "videophy2":
            count = count or (a.vp2_counter or vp2_counter(a.vp2_ckpt))
            want_cap = lambda c: vp2_caption(c, count)[0]
        fp = os.path.join(L["record_vp"] if bench == "videophy" else L["record_vp2"], f"{bench}_fingerprint.json")
        if not os.path.isfile(fp):
            raise SystemExit(f"[db_eval] {bench} 점수 지문 없음 {fp}")
        d = json.load(open(fp))
        if ck and (d.get("ckpt") or {}).get("files") != VE.ckpt_id(os.path.abspath(ck)):
            raise SystemExit(f"[db_eval] {bench}: 점수 기록의 평가기 ckpt 지문이 지금 {ck} 와 다름 → 다시 평가")
        if a.check_code and d.get("code") != VE.code_id(bench):                  # 공식 평가 code 지문 (Codex r2 db_eval)
            raise SystemExit(f"[db_eval] {bench}: 점수 기록의 평가 code 지문 {d.get('code')} ≠ 지금 → 다시 평가")
        for i in need_ids:
            n = vname(a, pool, i); vp = os.path.abspath(os.path.join(vdir, n))
            if n not in caps:
                bad.append(f"{n} (captions.csv 에 없음)"); continue
            if caps[n] != want_cap(pool[i]["caption"]):                       # 지금 pool caption (같은 규칙) = 저장된 captions(_vp2).csv
                bad.append(f"caption:{bench}:{n}"); continue
            if d.get("videos", {}).get(vp) != VE.video_fp(vp, caps[n]):
                bad.append(f"{bench}:{n}")
    if a.clip_mode == "ft":
        for i in need_ids:
            js = os.path.join(L["clips"], f"{i}.json")
            try:
                ok = json.load(open(js)) == clip_conf(a, pool, i)
            except (OSError, ValueError):
                ok = False
            if not ok:
                bad.append(f"clip:{i}")
    if bad:
        raise SystemExit(f"[db_eval] 점수 기록이 지금 clip·caption·평가기와 맞지 않음 {len(bad)} 개 (예 {bad[:5]}) → clips·vp·vp2 를 다시")


def aux_rows(a, db, L, pool, ids):
    """id → 보조 값 (flow mag_mean, OpenVid motion·aesthetic·seconds, keyword, caption 길이)."""
    from utils_local.motive.db_compare import lists_args
    from utils_local.motive.lists import KEYWORDS, iter_rows, match
    vr, ms = lists_args(db["pool_list"], a.video_root, None)
    want = {pool[i]["video"]: i for i in ids}
    ov = {}
    if db.get("csv") and os.path.isfile(db["csv"]):
        for r in iter_rows(db["csv"], vr, ms):
            if r["video"] in want and r["video"] not in ov:
                ov[r["video"]] = r
    flow_dir = flow_dir_of(a, db, L)
    fl = lambda x: (lambda v: v if math.isfinite(v) else None)(float(x)) if x not in (None, "") else None
    out = {}
    for i in ids:
        cap = pool[i]["caption"] or ""; r = ov.get(pool[i]["video"], {})
        mag = None
        p = os.path.join(flow_dir, f"{i}.npz")
        if os.path.isfile(p):
            with np.load(p) as z:
                mag = fl(z["mag_mean"])
        kw = {t: float(match(cap, t) is not None) for t in KEYWORDS}
        out[i] = {"flow_mag_mean": mag, "motion_score": fl(r.get("motion score")), "aesthetic_score": fl(r.get("aesthetic score")),
                  "seconds": fl(r.get("seconds")), "caption_words": float(len(cap.split())), "kw_any": float(any(kw.values())),
                  **{f"kw_{t}": v for t, v in kw.items()}}
    return out


def cmd_table(a):
    from utils_local.motive.outpath import check_out
    db = parse_db_cmd(a.db_cmd); L = layout(db, a); check_tree(L); pool = read_pool(db["pool_list"])
    ids_by = arm_ids(db, a.arms, pool)
    vp, bad1 = read_scores(os.path.join(L["eval_vp"], "videophy_per_video.csv"), 0.0, 1.0, "VideoPhy")
    vp2, bad2 = read_scores(os.path.join(L["eval_vp2"], "videophy2_per_video.csv"), 1.0, 5.0, "VideoPhy-2")
    need = {vname(a, pool, i) for v in ids_by.values() for i in v}
    bad = sorted((set(bad1) | set(bad2)) & need)
    miss = sorted(v for v in need if v not in vp or v not in vp2)
    if bad or miss:
        raise SystemExit(f"[db_eval] 범위 밖 (VideoPhy-2 파싱 실패 등) {len(bad)} 개 {bad[:5]} · 점수 없는 clip {len(miss)} 개 {miss[:5]} → 다시 평가한 뒤 표")
    if a.check_fp:
        check_scored(a, L, pool, sorted({i for v in ids_by.values() for i in v}))
    src = {"vp": vp, "vp2": vp2}
    res = {"clip_mode": a.clip_mode, "mode_tag": L["mode"], "data_key": L["dkey"], "n_boot": a.n_boot, "n_perm": a.n_perm, "seed": a.seed, "arms": {}, "pairs": [],
           "selected": {k: db["sel"].get(k, db["pool_list"]) for k in a.arms}}
    vals = {}
    for arm, ids in ids_by.items():
        row = {"n": len(ids)}; vals[arm] = {}
        for key, s, col, th, _ in MAIN:
            v = [float(src[s][vname(a, pool, i)][col] >= th) for i in ids]
            vals[arm][key] = v; row[key] = float(np.mean(v)); row[key + "_ci95"] = boot(v, a.n_boot, a.seed)
        res["arms"][arm] = row
    pairs = [tuple(p.split(":")) for p in a.pairs.split(",") if p] if a.pairs else default_pairs(a.arms)
    for x, y in pairs:
        if x not in ids_by or y not in ids_by:
            raise SystemExit(f"[db_eval] 짝 {x}:{y} 의 arm 이 --arms 에 없음")
        ov = set(ids_by[x]) & set(ids_by[y])
        xi = [k for k, i in enumerate(ids_by[x]) if i not in ov]; yi = [k for k, i in enumerate(ids_by[y]) if i not in ov]
        pr = {"a": x, "b": y, "overlap": len(ov), "n_a_only": len(xi), "n_b_only": len(yi), "metrics": {}, "metrics_disjoint": {}}
        for key, *_ in MAIN:   # 주 = 전체 선택 DB 의 차이 + 합집합 재표집 CI, p = 차집합끼리 permutation; 보조 = 차집합 평균 차이 (Codex r2 db_eval)
            val = {i: v for arm_ in (x, y) for i, v in zip(ids_by[arm_], vals[arm_][key])}
            m = union_boot(val, ids_by[x], ids_by[y], a.n_boot, a.seed)
            if xi and yi:
                dj = unpaired([vals[x][key][k] for k in xi], [vals[y][key][k] for k in yi], a.n_boot, a.n_perm, a.seed)
                m["p_perm_disjoint"] = dj["p_perm"]; pr["metrics_disjoint"][key] = dj
            else:
                m["p_perm_disjoint"] = None
            pr["metrics"][key] = m
        res["pairs"].append(pr)
    tag = "+".join(a.arms) + "_" + table_hash(a, db, pairs)
    check_out(L["eval_dir"], "db_eval"); os.makedirs(L["eval_dir"], exist_ok=True)
    f2 = lambda z: "—" if z is None else f"{z:.2f}"
    md = [f"# 학습 DB 자체 평가 ({L['mode']}; data key {L['dkey']})", "",
          "| DB | n | " + " | ".join(m[4] for m in MAIN) + " |", "|---|---:|" + "---:|" * len(MAIN)]
    for arm, row in res["arms"].items():
        md.append(f"| {arm} | {row['n']} | " + " | ".join(f"{f2(row[k])} [{f2(row[k + '_ci95'][0])}, {f2(row[k + '_ci95'][1])}]" for k, *_ in MAIN) + " |")
    md += ["", f"값 0–1 [clip 재표집 bootstrap 95% CI, {a.n_boot} 회, seed {a.seed}]. VideoPhy SA·PC = ≥ 0.5 비율, VideoPhy-2 SA·PC = ≥ 4 비율. "
               f"clip = {'FT 와 같은 전처리 (시작부터 ' + str(a.T) + ' frame @ ' + str(a.fps) + ' fps, ' + str(a.H) + '×' + str(a.W) + ')' if a.clip_mode == 'ft' else '원본 파일'}, "
               "caption = OpenVid caption."]
    if res["pairs"]:
        pfmt = lambda p: "—" if p is None else f"{p:.3g}"
        cellm = lambda m: "—" if m is None else f"{m['diff']:+.2f} [{m['ci95'][0]:+.2f}, {m['ci95'][1]:+.2f}] p(차집합)={pfmt(m.get('p_perm_disjoint'))}"
        celld = lambda m: "—" if m is None else f"{m['diff']:+.2f} [{m['ci95'][0]:+.2f}, {m['ci95'][1]:+.2f}] p={pfmt(m['p_perm'])}"
        md += ["", "| 짝 | 겹친 clip | n (A·B) | " + " | ".join(f"Δ {m[4]} [95% CI]" for m in MAIN) + " |", "|---|---:|---:|" + "---|" * len(MAIN)]
        for pr in res["pairs"]:
            md.append(f"| {pr['a']} − {pr['b']} (전체 선택 DB, 주) | {pr['overlap']} | {len(ids_by[pr['a']])}·{len(ids_by[pr['b']])} | "
                      + " | ".join(cellm(pr["metrics"][k]) for k, *_ in MAIN) + " |")
            md.append(f"| ↳ 보조: 차집합끼리 (겹침 뺌) | {pr['overlap']} | {pr['n_a_only']}·{pr['n_b_only']} | "
                      + " | ".join(celld(pr["metrics_disjoint"].get(k)) for k, *_ in MAIN) + " |")
        md += ["", f"주 = 두 arm 의 전체 선택 DB (각 n 개) 의 비율 차이, CI = 합집합 clip id 를 재표집하는 bootstrap ({a.n_boot} 회, seed {a.seed}; 각 clip 의 "
                   f"A·B 소속을 같이 끌고 다녀 겹친 clip 의존성 보존). p = 겹친 clip 을 뺀 **차집합 기준** permutation ({a.n_perm} 회, 양쪽). "
                   "보조 줄 = 차집합끼리 평균 차이 (두 묶음을 따로 재표집한 CI)."]
    md += ["", "caption: VideoPhy (VP) = OpenVid 전체 caption, VideoPhy-2 (VP-2) = 첫 문장 (없으면 앞 40 낱말, 공식 VideoPhy-2 inference 의 generate "
               "max_length 256 이 prompt 를 포함해 긴 caption 이면 실패 → prompt ≤ 192 token 이 되게 자름; record/<mode>/captions_vp2.{csv,json})."]
    md += ["", "주의: ft clip 은 clip_io.load_clip 결과를 mp4 (libx264 yuv420p crf 18) 로 다시 encode 한 것 → FT 가 본 frame 의 근사 (손실 압축). "
               "clip_io 의 fps 재표집은 stream average_rate 기준 (가변 fps 원본은 시간이 어긋날 수 있음) — FT 와 같은 code 라 고치지 않음."]
    write(os.path.join(L["eval_dir"], f"db_eval_{tag}.json"), dumps(res))
    write(os.path.join(L["eval_dir"], f"db_eval_{tag}.md"), "\n".join(md) + "\n")
    print("\n".join(md))
    # 보조
    allids = sorted({i for v in ids_by.values() for i in v})
    ax = aux_rows(a, db, L, pool, allids)
    keys = list(next(iter(ax.values())).keys()) if ax else []
    aux = {"flow_dir": os.path.join(L["data"], "flow", a.flow_mode), "arms": {}}
    for arm, ids in ids_by.items():
        aux["arms"][arm] = {}
        for k in keys:
            v = [ax[i][k] for i in ids if ax[i][k] is not None]
            aux["arms"][arm][k] = {"mean": float(np.mean(v)) if v else None, "ci95": boot(v, a.n_boot, a.seed), "n": len(v), "n_missing": len(ids) - len(v)}
    show = ["flow_mag_mean", "motion_score", "aesthetic_score", "seconds", "caption_words", "kw_any"]
    amd = ["| DB | " + " | ".join(show) + " |", "|---|" + "---:|" * len(show)]
    for arm, d in aux["arms"].items():
        amd.append(f"| {arm} | " + " | ".join("—" if d[k]["mean"] is None else f"{d[k]['mean']:.3f} [{d[k]['ci95'][0]:.3f}, {d[k]['ci95'][1]:.3f}]" for k in show) + " |")
    kt = [k for k in keys if k.startswith("kw_") and k != "kw_any"]
    amd += ["", "keyword 종류별 비율 (lists.KEYWORDS, caption 정규식):", "", "| DB | " + " | ".join(k[3:] for k in kt) + " |", "|---|" + "---:|" * len(kt)]
    for arm, d in aux["arms"].items():
        amd.append(f"| {arm} | " + " | ".join(f"{d[k]['mean']:.3f}" for k in kt) + " |")
    amd += ["", f"평균 [clip 재표집 bootstrap 95% CI]. flow = {aux['flow_dir']} 의 mag_mean, OpenVid score·seconds = lists.iter_rows 와 같은 행, "
                "kw_any = KEYWORDS 10 종 중 하나라도 맞는 비율, caption_words = 낱말 수."]
    check_out(L["record_dir"], "db_eval"); os.makedirs(L["record_dir"], exist_ok=True)
    write(os.path.join(L["record_dir"], f"db_aux_{tag}.json"), dumps(aux))
    write(os.path.join(L["record_dir"], f"db_aux_{tag}.md"), "\n".join(amd) + "\n")
    print("\n".join(amd))
    print(f"[Done] db_eval table -> {L['eval_dir']}", flush=True)
    return 0


def table_hash(a, db, pairs):
    """표 파일 이름의 지문: arm 마다 selection.json 의 fingerprint (pool = pool_list sha) + 분석 설정 (Codex r1 db_eval)."""
    import hashlib as H
    fps = {}
    for arm in a.arms:
        if arm == "pool":
            fps[arm] = H.sha256(open(db["pool_list"], "rb").read()).hexdigest()[:16]
        else:
            sj = os.path.join(os.path.dirname(db["sel"][arm]), "selection.json")
            fps[arm] = [json.load(open(sj)).get("fingerprint") if os.path.isfile(sj) else None,
                        H.sha256(open(db["sel"][arm], "rb").read()).hexdigest()[:16]]       # selected.csv 실제 sha 는 항상 (Codex r2)
    conf = {"sel": fps, "mode": mode_tag(a), "n_boot": a.n_boot, "n_perm": a.n_perm, "seed": a.seed, "pairs": pairs, "flow_mode": a.flow_mode}
    return H.sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()[:10]


def dumps(x):
    """집계 json (유한하지 않은 값이 있으면 멈춤; Codex r3)."""
    try:
        return json.dumps(x, indent=1, ensure_ascii=False, allow_nan=False)
    except ValueError:
        raise SystemExit("[db_eval] 집계에 유한하지 않은 값이 있음 → 표를 쓰지 않음")


def write(path, txt):
    safe_out(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(txt)
    os.replace(tmp, path)


vp2_counter_hook = None   # 시험용: caption → token 수 함수 (None = 실제 tokenizer)


def main(argv=None, loader=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = [sub.add_parser(n) for n in ("paths", "clips", "table", "vp2caps")]
    for p in ps:
        p.add_argument("--db_cmd", required=True); p.add_argument("--arms", default="motive,random")
        p.add_argument("--clip_mode", default="ft", choices=["ft", "orig"]); p.add_argument("--video_root", required=True)
        p.add_argument("--H", type=int, default=None); p.add_argument("--W", type=int, default=None); p.add_argument("--T", type=int, default=None)
        p.add_argument("--fps", type=int, default=None, help="H·W·T·fps 기본 = data key 의 res·fps (FT 와 같은 값)")
    ps[1].add_argument("--vp_batch", type=int, default=0, help="videophy_eval 의 batch (목록이 늘 때 다시 채점될 줄을 알림)")
    ps[1].add_argument("--batch_size", type=int, default=8, help="동시에 decode·encode 하는 clip 수 (thread)")
    ps[2].add_argument("--n_boot", type=int, default=10000); ps[2].add_argument("--n_perm", type=int, default=10000); ps[2].add_argument("--seed", type=int, default=0)
    ps[2].add_argument("--pairs", default="", help="A:B[,…] (기본: 다른 arm 마다 − random)"); ps[2].add_argument("--flow_mode", default="pair")
    ps[2].add_argument("--vp1_ckpt", default="")
    for p in (ps[2], ps[3]):
        p.add_argument("--vp2_ckpt", default=os.path.join(ROOT, "ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto"))
    ps[2].add_argument("--check_fp", type=int, default=1, help="점수 기록 지문 = 지금 clip·caption·평가기 확인 (0 = 끔, 시험용)")
    ps[2].add_argument("--check_code", type=int, default=1, help="점수 기록의 평가 code 지문 확인 (0 = 끔, 시험용)")
    a = ap.parse_args(argv)
    a.arms = [x for x in a.arms.split(",") if x]
    if not a.arms or len(set(a.arms)) != len(a.arms):
        raise SystemExit("[db_eval] --arms 가 비었거나 겹침")
    a.vp2_counter = vp2_counter_hook
    if a.cmd == "paths":
        return cmd_paths(a)
    if a.cmd == "vp2caps":
        return cmd_vp2caps(a, vp2_counter_hook)
    return cmd_clips(a, loader) if a.cmd == "clips" else cmd_table(a)


if __name__ == "__main__":
    sys.exit(main())
