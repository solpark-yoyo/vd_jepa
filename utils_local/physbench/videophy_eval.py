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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TP = os.path.join(ROOT, "utils_local", "third_party", "VideoREPA", "evaluation")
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
    return subprocess.run(cmd, cwd=cwd, env=env).returncode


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
        json.dump({"bench": a.bench, "ckpt": ck, "videos": vids}, f, indent=1)
    os.replace(fpath + ".tmp", fpath)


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
    a = ap.parse_args(argv)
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
    check_fingerprint(a, caps, pre)
    for t in ("sa", "pc"):
        trim_partial(os.path.join(a.record_dir, f"{pre}_{t}.csv"))
    lo, hi = RANGE[a.bench]
    todos = {t: [c for c in caps if c[0] not in read_scored(os.path.join(a.record_dir, f"{pre}_{t}.csv"), col, pcol, lo, hi)] for t in ("sa", "pc")}
    print(f"[videophy_eval] {a.bench}: {len(caps)} video, 남은 SA {len(todos['sa'])} · PC {len(todos['pc'])} ({a.videos})", flush=True)
    if todos["sa"] or todos["pc"]:
        (videophy1 if a.bench == "videophy" else videophy2)(a, todos, a.record_dir)
    summarize(a, caps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
