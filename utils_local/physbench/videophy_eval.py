"""B8: VD 물리 타당성 평가기 — VideoPhy (ICLR 2025) / VideoPhy-2 (ICLR 2026) 공식 평가를 VideoREPA 의 평가 code 그대로 부르는 얇은 wrapper.

공식 code (고치지 않음): utils_local/third_party/VideoREPA/evaluation/{videophy, VIDEOPHY2}  (github aHapBean/VideoREPA @ 8d581dc, Apache-2.0;
  그 안의 videophy code 는 github Hritikbansal/videophy, MIT). 가중치: ckpt/original_ckpt/evaluator/phyeval/{videocon_physics, videophy_2_auto}.
  VideoPhy  : utils/prepare_data.py (SA = "Does this video entail the description: {caption}?", PC = "Does this video follow the physical laws?")
              → videocon/training/pipeline_video/entailment_inference.py (VideoCon-Physics, 0–1 점) → calculate_mean.py 와 같은 집계
              (점수 ≥ 0.5 비율 = SA·PC, VideoREPA 표의 값).
  VideoPhy-2: inference.py --task sa|pc (AutoRater, 1–5 점) → calculate_mean.py 와 같은 집계 (평균, ≥3·≥4·≥5 비율, SA·PC 둘 다 ≥4 비율).

  python -m utils_local.physbench.videophy_eval --bench videophy --videos <results/<arm>> --captions <csv: video,caption> \
      --ckpt ckpt/original_ckpt/evaluator/phyeval/videocon_physics --eval_dir <eval/<arm>> --record_dir <record/<arm>> [--batch_size 8]
출력: <record_dir>/videophy_{sa,pc}.csv (공식 inference 의 줄 그대로: videopath, caption, score), <eval_dir>/videophy.json (집계) ·
  videophy_per_video.csv (video, caption, sa, pc). 이어 하기: record 의 csv 에 유효 점수 (유한, VideoPhy 0–1 · VideoPhy-2 0–5) 가 있는 video 는
  건너뛰고 남은 것만 공식 script 로 (SA·PC 를 따로, video 단위).
점검 (2026-11-17 Codex 리뷰): 경로는 모두 절대 경로로; caption 목록의 video 가 없거나 목록이 비면 오류; 집계는 이번 caption 목록의 video 만,
  SA·PC 가 모두 유효해야 함 (아니면 오류). <record_dir>/<bench>_fingerprint.json = 평가기 ckpt (절대 경로 + 파일마다 상대 경로·크기·mtime_ns
  의 hash; 수 GB 가중치의 내용 hash 는 비싸서 하지 않음) + video 마다 {caption sha, 크기, 내용 sha256 (mp4 는 작아 싸다)}:
  ckpt 나 같은 video 의 caption·파일이 바뀌면 옛 점수를 쓰지 않고 멈춤 (새 --record_dir 를 쓰라고 알림).
  옛 지문 (ckpt = 크기만, video = 초 단위 mtime) 은 그 옛 방식으로 한 번 맞춰 보고 맞으면 새 지문으로 바꿔 씀.
점검 (2026-11-17 Codex r2): caption 목록에 같은 video 가 두 번 나오면 오류 (video 하나에 caption 하나).
  VideoPhy-2 는 공식 protocol 그대로: 공식 inference.py 는 출력을 못 읽으면 0 을 적고 calculate_mean.py 는 그 0 도 평균·비율에 넣음 →
  여기서도 0 은 기록된 유효 점수 (범위 0–5) 로 집계에 넣고, 0 의 개수를 parse_fail_n (SA·PC 따로) 으로 따로 적음.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from utils_local.common.baselines import baseline_dir

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TP = baseline_dir("VideoREPA", "evaluation")   # common/baselines.py
RUNNER = os.path.join(ROOT, "utils_local", "physbench", "vp_runner.py")   # transformers 4.57 상대 import 우회 (공식 code 는 그대로)


RANGE = {"videophy": (0.0, 1.0), "videophy2": (0.0, 5.0)}   # VideoPhy-2: 1–5 + 공식 parse 실패 기본값 0


def read_scored(path, col=2, pcol=0, lo=-math.inf, hi=math.inf):
    """VideoPhy: 줄 = (videopath, caption, score) → pcol 0, col 2. VideoPhy-2: pandas to_csv (index, videopath, caption, score) → pcol 1, col 3.
    유한하고 [lo, hi] 안의 점수만 (아니면 그 줄은 없는 것으로 → 다시 평가). 같은 video 가 여러 줄이면 마지막 유효 줄."""
    out = {}
    if os.path.exists(path):
        for r in csv.reader(open(path, newline="")):
            if len(r) > col and r[pcol] != "videopath":
                try:
                    x = float(r[col])
                except ValueError:
                    continue
                if math.isfinite(x) and lo <= x <= hi:
                    out[os.path.abspath(r[pcol])] = x
    return out


def run(cmd, cwd):
    print("+ " + " ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONPATH=cwd + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.run(cmd, cwd=cwd, env=env, preexec_fn=MG.pdeathsig_preexec()).returncode   # 이 process 가 죽으면 공식 script 도


def trim_partial(path):
    """개행 없이 끊긴 마지막 줄을 떼어 냄 (공식 script 가 점수 csv 에 append 하다 끊긴 경우; 잘린 '0.' 을 점수로 읽지 않게, 2026-11-19 Codex r3)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        data = f.read()
        if not data.endswith(b"\n"):
            f.seek(data.rfind(b"\n") + 1); f.truncate()


def write_input(path, todo):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["videopath", "caption"]); w.writerows(todo)


def videophy1(a, todos, rec):
    base = os.path.join(TP, "videophy")
    pv = os.path.join(base, "videocon", "training", "pipeline_video")
    for task, src in (("sa", "sa_testing.csv"), ("pc", "physics_testing.csv")):
        if not todos[task]:
            continue
        inp = os.path.join(rec, f"videophy_input_{task}.csv"); write_input(inp, todos[task])
        tmp = os.path.join(rec, f"videophy_tmp_{task}"); os.makedirs(tmp, exist_ok=True)
        if run([sys.executable, "utils/prepare_data.py", "--input_csv", inp, "--output_folder", tmp], base):
            raise SystemExit("[videophy_eval] prepare_data 실패")
        out = os.path.join(rec, f"videophy_{task}.csv")   # 공식 script 는 append 로 씀 → 이어 하기에 그대로 맞음
        if run([sys.executable, RUNNER, "entailment_inference.py", "--input_csv", os.path.join(tmp, src), "--output_csv", out,
                "--checkpoint", a.ckpt, "--batch_size", str(a.batch_size)], pv):
            raise SystemExit(f"[videophy_eval] entailment_inference ({task}) 실패")


def videophy2(a, todos, rec):
    base = os.path.join(TP, "VIDEOPHY2")
    for task in ("sa", "pc"):
        if not todos[task]:
            continue
        inp = os.path.join(rec, f"videophy2_input_{task}.csv"); write_input(inp, todos[task])
        out = os.path.join(rec, f"videophy2_{task}.csv")
        part = out + ".part.csv"
        if run([sys.executable, RUNNER, "inference.py", "--input_csv", inp, "--checkpoint", a.ckpt, "--output_csv", part, "--task", task,
                "--batch_size", str(a.batch_size)], base):
            raise SystemExit(f"[videophy_eval] VideoPhy-2 inference ({task}) 실패")
        new = not os.path.exists(out)                     # VideoPhy-2 script 는 새로 씀 → 우리 쪽에서 덧붙임 (이어 하기)
        with open(part, newline="") as fi, open(out, "a", newline="") as fo:
            rows = list(csv.reader(fi)); w = csv.writer(fo)
            for r in (rows if new else rows[1:]):
                w.writerow(r)
        os.replace(part, part + ".done")


FP_VERSION = 2   # 2: ckpt = 크기 + mtime_ns, video = 크기 + 내용 sha256 (1 = 옛: ckpt 크기만, video 초 단위 mtime)


def ckpt_id(d, mtime=True):
    """평가기 ckpt 폴더의 파일마다 [상대 경로, 크기, mtime_ns] 의 hash (mtime=False = 옛 v1: 크기만). 내용 hash 는 하지 않음 (수 GB)."""
    items = []
    for dp, dn, fn in os.walk(d):
        dn.sort()
        for f in sorted(fn):
            if not f.startswith(".") and not f.endswith((".lock", ".tmp")):
                q = os.path.join(dp, f); st = os.stat(q)
                items.append([os.path.relpath(q, d), st.st_size] + ([st.st_mtime_ns] if mtime else []))
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]


def file_sha(path, bs=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def video_fp(path, caption):
    st = os.stat(path)
    return {"caption_sha": hashlib.sha256(caption.encode()).hexdigest()[:16], "size": st.st_size, "sha256": file_sha(path)}


def video_fp_v1(path, caption):
    st = os.stat(path)
    return {"caption_sha": hashlib.sha256(caption.encode()).hexdigest()[:16], "size": st.st_size, "mtime": int(st.st_mtime)}


def dup_videos(caps):
    seen, dup = set(), []
    for vp, _ in caps:
        (dup.append(os.path.basename(vp)) if vp in seen else seen.add(vp))
    return dup


def check_fingerprint(a, caps, pre):
    """record 의 점수가 이번 평가기·caption·video 의 것인지. 다르면 SystemExit (옛 점수를 섞지 않음). 맞으면 이번 video 를 더해 저장."""
    fpath = os.path.join(a.record_dir, f"{pre}_fingerprint.json")
    ck = {"path": a.ckpt, "files": ckpt_id(a.ckpt), "fp_version": FP_VERSION}
    cur = {vp: video_fp(vp, cap) for vp, cap in caps}
    if os.path.exists(fpath):
        old = json.load(open(fpath))
        oc = old.get("ckpt") or {}
        v1 = oc.get("fp_version") is None                  # 옛 지문: 옛 방식으로 맞춰 보고 맞으면 새 지문으로
        want = {"path": a.ckpt, "files": ckpt_id(a.ckpt, mtime=False)} if v1 else ck
        if oc != want:
            raise SystemExit(f"[videophy_eval] {a.record_dir} 의 점수는 다른 평가기 ckpt 의 것 ({oc} ≠ {want}) → 새 --record_dir 를 쓰세요")
        if old.get("code") not in (None, code_id(a.bench)):        # 공식 평가 code 지문 (2026-11-27 부터 기록; 없는 옛 기록은 그대로)
            raise SystemExit(f"[videophy_eval] {a.record_dir} 의 점수는 다른 공식 평가 code 의 것 → 새 --record_dir 를 쓰세요")
        ov = old.get("videos", {})
        bad = []
        for vp, cap in caps:
            f = ov.get(vp)
            if f is None:
                continue
            if "sha256" in f:
                ok = f == cur[vp]
            else:                                          # 옛 video 지문 (초 단위 mtime)
                ok = f == video_fp_v1(vp, cap)
            if not ok:
                bad.append(os.path.basename(vp))
        if bad:
            raise SystemExit(f"[videophy_eval] caption 이나 video 파일이 바뀜 ({len(bad)} 개, 예 {bad[:3]}) → 옛 점수를 쓰지 않음, 새 --record_dir 를 쓰세요")
        vids = {v: f for v, f in ov.items() if v not in cur}   # 이번 video 는 새 지문으로 바꿔 씀
    else:
        if any(os.path.exists(os.path.join(a.record_dir, f"{pre}_{t}.csv")) for t in ("sa", "pc")):
            raise SystemExit(f"[videophy_eval] {a.record_dir} 에 지문 ({pre}_fingerprint.json) 없는 옛 점수가 있음 → 확인할 수 없어 쓰지 않음, 새 --record_dir 를 쓰세요")
        vids = {}
    vids.update(cur)
    with open(fpath + ".tmp", "w") as f:
        json.dump({"bench": a.bench, "ckpt": ck, "code": code_id(a.bench), "videos": vids}, f, indent=1)
    os.replace(fpath + ".tmp", fpath)


def shard_dir(record_dir, i, n):
    return os.path.join(record_dir, f"shard_s{i}of{n}")


def import_shards(a, caps, pre, col, pcol, lo, hi):
    """--num_shards 1 (merge) 실행: record_dir/shard_s*of*/ 의 점수 중 지금 평가기 ckpt·같은 video 지문의 것만, main record 에 아직 유효 점수가
    없는 video 의 줄을 main csv 에 덧붙임 (공식 csv 꼴 그대로; read_scored 는 마지막 유효 줄을 씀). 들여온 video 수."""
    import glob
    ck = {"path": a.ckpt, "files": ckpt_id(a.ckpt), "fp_version": FP_VERSION}
    cur = {vp: video_fp(vp, cap) for vp, cap in caps}
    n_in = 0
    for d in sorted(glob.glob(os.path.join(glob.escape(a.record_dir), "shard_s*of*"))):
        fp = os.path.join(d, f"{pre}_fingerprint.json")
        if not os.path.isfile(fp):
            continue
        old = json.load(open(fp))
        if old.get("ckpt") != ck or old.get("code") != code_id(a.bench):
            print(f"[videophy_eval] {d}: 다른 평가기 ckpt·공식 평가 code 의 점수 → 들여오지 않음", flush=True); continue
        okv = {vp for vp, f in old.get("videos", {}).items() if vp in cur and f == cur[vp]}
        for tk in ("sa", "pc"):
            src, dst = os.path.join(d, f"{pre}_{tk}.csv"), os.path.join(a.record_dir, f"{pre}_{tk}.csv")
            trim_partial(src); trim_partial(dst)          # 읽기 전에 양쪽 끊긴 마지막 줄을 뗌
            have = read_scored(dst, col, pcol, lo, hi)
            good = {vp for vp in read_scored(src, col, pcol, lo, hi) if vp in okv and vp not in have}
            if not good:
                continue
            allr = list(csv.reader(open(src, newline="")))
            head = [r for r in allr[:1] if len(r) > pcol and r[pcol] == "videopath"]    # 공식 csv header (VideoPhy-2 = pandas index 열 포함)
            rows = [r for r in allr if len(r) > col and r[pcol] != "videopath" and os.path.abspath(r[pcol]) in good]
            new = not os.path.exists(dst) or os.path.getsize(dst) == 0
            tmp = f"{dst}.tmp.{os.getpid()}"              # 기존 내용 + 새 줄 → tmp → rename (끊겨도 main csv 가 깨지지 않게)
            with open(tmp, "w", newline="") as fo:
                if not new:
                    fo.write(open(dst, newline="").read())
                csv.writer(fo).writerows((head if new else []) + rows)
                fo.flush(); os.fsync(fo.fileno())
            os.replace(tmp, dst)
            n_in += len(good) if tk == "pc" else 0
    return n_in


def code_id(bench):
    """공식 평가 code (VideoREPA evaluation/<videophy|VIDEOPHY2> 의 .py, 상대 경로 + 내용) + vp_runner.py 의 지문 — shard 점수를 들여올 때만 비교."""
    base = os.path.join(TP, "videophy" if bench == "videophy" else "VIDEOPHY2")
    h = hashlib.sha256(file_sha(RUNNER).encode())
    for dp, dn, fn in os.walk(base):
        dn.sort()
        for f in sorted(fn):
            if f.endswith(".py"):
                q = os.path.join(dp, f); h.update(os.path.relpath(q, base).encode()); h.update(file_sha(q).encode())
    return h.hexdigest()[:16]


def summarize(a, caps):
    """이번 caption 목록의 video 만 집계. SA·PC 가 하나라도 유효하지 않으면 SystemExit."""
    rec, ev = a.record_dir, a.eval_dir
    keep = {vp for vp, _ in caps}
    pre, (col, pcol) = ("videophy", (2, 0)) if a.bench == "videophy" else ("videophy2", (3, 1))
    lo, hi = RANGE[a.bench]
    sa, pc = ({k: v for k, v in read_scored(os.path.join(rec, f"{pre}_{t}.csv"), col, pcol, lo, hi).items() if k in keep} for t in ("sa", "pc"))
    miss = [os.path.basename(vp) for vp in sorted(keep) if vp not in sa or vp not in pc]
    if miss:
        raise SystemExit(f"[videophy_eval] {a.bench}: 유효한 SA·PC 점수가 없는 video {len(miss)} 개 (예 {miss[:3]}) → 집계하지 않음")
    order = list(dict.fromkeys(vp for vp, _ in caps))                    # 집계 순서 = caption 목록 순서 (shard 로 나눠 들여와도 같은 합)
    sa, pc = {vp: sa[vp] for vp in order}, {vp: pc[vp] for vp in order}
    if a.bench == "videophy":
        thr = lambda d: sum(v >= 0.5 for v in d.values()) / len(d)
        res = {"bench": "VideoPhy (VideoCon-Physics)", "n": len(pc), "SA": thr(sa), "PC": thr(pc),
               "SA_raw_mean": sum(sa.values()) / len(sa), "PC_raw_mean": sum(pc.values()) / len(pc),
               "note": "SA·PC = 점수 ≥ 0.5 비율 (VideoREPA evaluation/videophy/calculate_mean.py 와 같음); *_raw_mean = 원점수 (0–1) 평균"}
    else:
        def st(d):
            v = list(d.values())
            return {"mean": sum(v) / len(v), "ge3": sum(x >= 3 for x in v) / len(v), "ge4": sum(x >= 4 for x in v) / len(v),
                    "ge5": sum(x >= 5 for x in v) / len(v)}
        both = [k for k in sa if k in pc and sa[k] >= 4 and pc[k] >= 4]
        res = {"bench": "VideoPhy-2 (AutoRater)", "n": len(pc), "SA": st(sa), "PC": st(pc),
               "SA_PC_both_ge4": len(both) / len(pc),
               "parse_fail_n": {"SA": sum(v == 0 for v in sa.values()), "PC": sum(v == 0 for v in pc.values())},
               "note": "VideoREPA evaluation/VIDEOPHY2/calculate_mean.py 와 같은 집계: 공식 inference.py 가 출력을 못 읽어 적은 0 도 "
                       "평균·비율에 넣음 (공식 protocol); 그 개수 = parse_fail_n"}
    os.makedirs(ev, exist_ok=True)
    jp, cp = os.path.join(ev, f"{a.bench}.json"), os.path.join(ev, f"{a.bench}_per_video.csv")   # tmp → rename (2026-11-19 Codex: 끊겨도 잘린 집계가 남지 않게)
    with open(jp + ".tmp", "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(cp + ".tmp", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
        for vp, cap in caps:
            w.writerow([os.path.basename(vp), cap, sa[vp], pc[vp]])
    os.replace(cp + ".tmp", cp); os.replace(jp + ".tmp", jp)
    print(f"[videophy_eval] {res['bench']}: n {res['n']}, SA {res['SA']}, PC {res['PC']} -> {ev}/{a.bench}.json", flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="videophy", choices=["videophy", "videophy2"])
    ap.add_argument("--videos", required=True, help="mp4 폴더"); ap.add_argument("--captions", required=True, help="csv: video (파일 이름), caption")
    ap.add_argument("--ckpt", required=True); ap.add_argument("--eval_dir", required=True); ap.add_argument("--record_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    SH.add_shard_args(ap)   # 여러 GPU: shard 마다 record_dir/shard_s<i>of<n>/ 에 점수, 끝에 --num_shards 1 (기본) 로 다시 → 들여와 남은 것 평가·집계
    MG.add_args(ap)         # --num_gpus N: GPU 마다 worker (common/multi_gpu.py), --batch_size 는 GPU 당, 끝에 N = 1 과 같은 record·eval 로 합침
    a = ap.parse_args(argv)
    SH.check_shard(a.shard_id, a.num_shards)
    if a.num_gpus > 1:
        if a.num_shards > 1:
            raise SystemExit("[videophy_eval] --num_gpus 와 --num_shards 는 함께 쓰지 않음")
        MG.check_num_gpus(a.num_gpus)
    for k in ("ckpt", "videos", "captions", "eval_dir", "record_dir"):        # subprocess 는 다른 cwd 에서 돎 → 모두 절대 경로
        setattr(a, k, os.path.abspath(getattr(a, k)))
    rows = list(csv.DictReader(open(a.captions)))
    if a.limit:
        rows = rows[:a.limit]
    caps = [(os.path.join(a.videos, os.path.basename(r["video"])), r["caption"]) for r in rows]
    dup = dup_videos(caps)
    if dup:                                     # video 하나에 caption 하나 (점수·재개 키가 video)
        raise SystemExit(f"[videophy_eval] caption 목록에 같은 video 가 여러 번 ({len(dup)} 개, 예 {dup[:3]}) → video 하나에 caption 하나로")
    miss = [os.path.basename(p) for p, _ in caps if not os.path.exists(p)]
    if miss:
        raise SystemExit(f"[videophy_eval] caption 목록의 video {len(miss)} 개가 {a.videos} 에 없음 (예 {miss[:3]})")
    if not caps:
        raise SystemExit(f"[videophy_eval] 평가할 video 가 없음 ({a.captions})")
    os.makedirs(a.record_dir, exist_ok=True)
    pre = "videophy" if a.bench == "videophy" else "videophy2"
    col, pcol = (2, 0) if a.bench == "videophy" else (3, 1)
    lo, hi = RANGE[a.bench]
    sharded = a.num_shards > 1
    if sharded:                                  # 이 shard 의 video 만, 자기 record 폴더에 (shard 끼리 같은 파일에 쓰지 않음)
        caps_all, caps = caps, SH.shard_items(caps, a.shard_id, a.num_shards, a.batch_size)   # batch 통째로: 공식 script 의 batch 구성 (padding) 이 N = 1 과 같게
        a.record_dir = shard_dir(a.record_dir, a.shard_id, a.num_shards); os.makedirs(a.record_dir, exist_ok=True)
    check_fingerprint(a, caps, pre)
    if not sharded:
        n_in = import_shards(a, caps, pre, col, pcol, lo, hi)
        if n_in:
            print(f"[videophy_eval] shard 점수 {n_in} video 를 들여옴", flush=True)
    if a.num_gpus > 1:
        for t in ("sa", "pc"):
            trim_partial(os.path.join(a.record_dir, f"{pre}_{t}.csv"))
        scored = lambda d: [read_scored(os.path.join(d, f"{pre}_{t}.csv"), col, pcol, lo, hi) for t in ("sa", "pc")]
        left = [vp for vp, _ in caps if not all(vp in s for s in scored(a.record_dir))]
        if left:
            import glob
            def cnt():
                n = 0
                for vp, _ in caps:
                    for d in [a.record_dir] + glob.glob(os.path.join(glob.escape(a.record_dir), "shard_s*of*")):
                        if all(vp in s for s in scored(d)):
                            n += 1; break
                return n
            rc = MG.run_on_gpus("utils_local.physbench.videophy_eval", argv if argv is not None else sys.argv[1:], a.num_gpus,
                                os.path.join(a.record_dir, "log"), done_fn=cnt, total=len(caps), desc=f"{a.bench} ×{a.num_gpus}gpu")
            if rc:
                return rc
            import_shards(a, caps, pre, col, pcol, lo, hi)
    for t in ("sa", "pc"):
        trim_partial(os.path.join(a.record_dir, f"{pre}_{t}.csv"))
    todos = {t: [c for c in caps if c[0] not in read_scored(os.path.join(a.record_dir, f"{pre}_{t}.csv"), col, pcol, lo, hi)] for t in ("sa", "pc")}
    if sharded:                                  # 부모 record (다른 N 의 shard 를 들여온 곳) 에 이미 있는 점수는 다시 재지 않음
        parent = os.path.dirname(a.record_dir)
        for t in ("sa", "pc"):
            pp = os.path.join(parent, f"{pre}_{t}.csv"); trim_partial(pp)
            have = read_scored(pp, col, pcol, lo, hi)
            todos[t] = [c for c in todos[t] if c[0] not in have]
    # batch = caps 의 고정된 묶음 (batch_size): 빠진 점수가 하나라도 있는 batch 는 통째로 다시 (공식 script 의 batch 안 padding 이
    #   끊기지 않은 실행과 같게; 이미 있던 점수는 같은 batch 에서 다시 나온 줄이 뒤에 붙음 — read_scored 는 마지막 줄)
    for t in ("sa", "pc"):
        miss = {c[0] for c in todos[t]}
        todos[t] = [c for s in range(0, len(caps), a.batch_size) for blk in [caps[s:s + a.batch_size]] if any(x[0] in miss for x in blk) for c in blk]
    sh = f" shard {a.shard_id}/{a.num_shards}" if sharded else ""
    print(f"[videophy_eval] {a.bench}{sh}: {len(caps)} video, 남은 SA {len(todos['sa'])} · PC {len(todos['pc'])} ({a.videos})", flush=True)
    n_todo = len(todos["sa"]) + len(todos["pc"])
    if a.num_gpus > 1 and n_todo:
        raise SystemExit(f"[videophy_eval] worker 뒤에도 점수가 없는 video (SA {len(todos['sa'])} · PC {len(todos['pc'])}) → 같은 명령으로 다시")
    with SH.progress(2 * len(caps), 2 * len(caps) - n_todo, f"{a.bench}{sh}", "score") as bar:   # 공식 script (SA·PC) 가 끝나면 한 번에 (안쪽 진행은 공식 script 의 출력)
        if n_todo:
            (videophy1 if a.bench == "videophy" else videophy2)(a, todos, a.record_dir)
            bar.update(n_todo)
    if sharded:                                  # shard: 맡은 video 가 모두 유효한 SA·PC 를 가져야 0 (자기 폴더 또는 부모 record)
        sa, pc = ({**read_scored(os.path.join(os.path.dirname(a.record_dir), f"{pre}_{t}.csv"), col, pcol, lo, hi),
                   **read_scored(os.path.join(a.record_dir, f"{pre}_{t}.csv"), col, pcol, lo, hi)} for t in ("sa", "pc"))
        miss = [os.path.basename(vp) for vp, _ in caps if vp not in sa or vp not in pc]
        if miss:
            raise SystemExit(f"[videophy_eval]{sh}: 유효한 SA·PC 점수가 없는 video {len(miss)} 개 (예 {miss[:3]}) → 같은 명령으로 다시")
        print(f"[videophy_eval]{sh} 끝 → 모든 shard 뒤 같은 명령을 --num_shards 1 로 (들여와 집계)", flush=True)
        return 0
    summarize(a, caps)
    if a.num_gpus > 1:                           # 다 들여왔으면 그 shard 폴더만 지움 (N = 1 과 같은 record 꼴; 다른 bench·목록 밖 점수가 남은 폴더는 둠)
        import glob, shutil
        main_s = [read_scored(os.path.join(a.record_dir, f"{pre}_{t}.csv"), col, pcol, lo, hi) for t in ("sa", "pc")]
        other = "videophy2" if pre == "videophy" else "videophy"
        for d in glob.glob(os.path.join(glob.escape(a.record_dir), "shard_s*of*")):
            mine = [read_scored(os.path.join(d, f"{pre}_{t}.csv"), col, pcol, lo, hi) for t in ("sa", "pc")]
            if all(set(m) <= set(s) for m, s in zip(mine, main_s)) and not glob.glob(os.path.join(glob.escape(d), f"{other}_*")):
                shutil.rmtree(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
