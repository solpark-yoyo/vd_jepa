"""[motive] FT 가 실제로 쓰는 구간만 자른 clip (CPU): pool·query clip 의 **처음 T/fps 초** (기본 81/16 = 5.0625 초) 를 원본 fps·해상도 그대로
lossless 로 다시 저장 → voe_ftwin·wmreward_ftwin·vjepa_feat_ftwin arm 의 점수 입력 (2026-12-02).

  python -m utils_local.motive.ft_window --list <lists/pool_valid.csv> <lists/queries_valid.csv> --video_root <OpenVid 원본 폴더> \
      --out <_data/<data key>/record/ftwin_clips> [--T 81] [--fps 16] [--batch_size 16] [--workers 8]
출력: <out>/<id>.mp4, <out>/_meta/<id>.json (지문: 원본 sha256·크기, 결과 sha256, frame 수, fps, 해상도, pix_fmt, conf_fp), <out>/condition.json (설정).
  목록의 video 는 <id>.mp4 여야 함 (그래야 같은 pool_valid.csv 를 --video_root <out> 으로 그대로 씀).

까닭: voe·wmreward·vjepa_feat 은 clip 가운데 4 초를 점수화하는데 FT (latents → clip_io.load_clip) 는 clip 처음 81 frame @ 16 fps 를 봄.
구간: clip_io 는 원본 frame floor(k·src/fps + 1/2), k = 0..T−1 을 봄 (0 초부터, 마지막 frame 은 80/16 = 5.0 초 자리). 여기서는 시각 i/src < T/fps 인
  원본 frame 전부 = 처음 ceil(T/fps·src) 장 → FT 가 보는 frame 을 모두 포함하고 구간 끝 = T/fps 초.
  src = clip_io._rate (average_rate), frame 번호 = decode 순서 (clip_io 와 같음).
16 fps 로 재표집한 frame 을 쓰지 않는 까닭: vjepa_proxy.extract (v2) 와 wmreward_ftwin 은 24 fps 로 다시 고름 → 16 → 24 fps 는 frame 을 반복해
  (멈춤·움직임 무늬) surprise 가 왜곡됨. 그래서 **같은 시간 구간이지만 FT 와 같은 frame 은 아님** (FT 는 16 fps·352×640 crop, 점수는 24 fps·256×256).
제한: 24 fps 로 다시 고른 frame 수가 122 인 원본 fps 만 됨 (23.976·24·25·29.97·30·50·60 등). 16 fps (81 frame → 121) 처럼 다른 clip 은 FT 에는 쓸 수
  있어도 여기서는 자르기 전에 오류로 멈추고 실패로 기록 (window 수를 맞추려고 끝 frame 을 자르거나 더하지 않음; Codex r1). 2026-12-02 의 a6000_12h
  pool 1000 + query 50 에는 그런 clip 이 없음. 구간은 81/16 초 고정 (--T·--fps 로 다른 길이를 주면 멈춤).
점수가 실제로 덮는 frame (24 fps 열의 0–121 가운데; Codex r1, 계산은 바꾸지 않음):
  WMReward (16 frame window, 4 칸): window 27 개 = frame 0–119, 마지막 2 frame (120–121) 미사용.
  VoE (s4f_c4·s4f_c8_24·s4f_c12) 와 vjepa_feat (feat_s4f): 간격 4 열 (frame 0, 4, …, 120 = 31 장) 의 window 4 개 = 열 0–27 = frame 0–108 (0–4.5 초),
  열의 마지막 3 장 (frame 112·116·120) 미사용. 즉 세 점수 모두 FT 구간의 앞부분부터 보지만 끝 (WMReward 0.08 초, VoE·feat 약 0.5 초) 은 보지 않음.
lossless: libx264 qp 0, yuv420p, B-frame 없음; 쓴 뒤 다시 decode 해 화소 (Y·U·V) 의 sha256 이 원본 frame 과 같은지·frame 수·fps 를 확인.
  원본이 yuv420p 가 아니면 yuv420p 로 한 번 바꿈 (meta 의 src_pix_fmt 에 기록). 색 정보 (range·matrix·primaries·transfer) 는 그대로 옮김.
resume: meta 의 conf_fp (설정 + 원본 sha256) 가 같고 결과 파일 sha256 이 meta 와 같으면 건너뜀. 실패한 clip 은 남기고 끝에 rc 1.
batch: --batch_size 개씩 묶어 --workers thread. CPU 작업이라 --num_gpus 는 없음. 출력은 ROOT/workdir 아래만 (outpath).
"""
import argparse
import hashlib
import json
import math
import os
import sys
from fractions import Fraction

from utils_local.motive import clip_io
from utils_local.motive import common as C

VERSION = "2026-12-02a"
BASE_FPS, N24 = 24.0, 122                                         # extract v2 의 base_fps 와 그때의 frame 수 (처음 81/16 초)
ENC = {"qp": "0", "preset": "veryfast", "bf": "0"}
DIR_NAME = "ftwin_clips"


def n_src(src_fps, T=81, fps=16):
    """구간 [0, T/fps) 초 안의 원본 frame 수 = ceil(T/fps·src)."""
    return math.ceil(Fraction(T) / Fraction(fps) * Fraction(src_fps))


def n24(n, src_fps):
    """n frame (src_fps) 을 24 fps 로 다시 고른 frame 수 (extract.resample_idx 그대로)."""
    from utils_local.physical_aware.vjepa_proxy.extract import resample_idx
    return len(resample_idx(n, float(src_fps), BASE_FPS))


def conf(T, fps):
    return {"v": VERSION, "window": f"first ceil({T}/{fps}*src_fps) decoded frames", "T": T, "fps": fps, "encoder": "libx264", "enc": ENC,
            "pix_fmt": "yuv420p", "rate": "clip_io._rate (average_rate)"}


def meta_path(out, i):
    return os.path.join(out, "_meta", i + ".json")


def clip_path(out, i):
    return os.path.join(out, i + ".mp4")


def conf_fp(cf, src):
    return C.fp({"conf": cf, "src": src})


def is_done(out, i, want):
    m = C.read_json(meta_path(out, i))
    p = clip_path(out, i)
    return bool(m) and m.get("conf_fp") == want and os.path.isfile(p) and C.content_sha(p) == m.get("out_sha256")


def _digest(h, frame):
    h.update(frame.to_ndarray().tobytes())                        # yuv420p planar [h·3/2, w]


def encode(src, dst, T, fps):
    """src 의 처음 구간을 dst 에 lossless 로. → meta dict (지문). dst 는 부르는 쪽이 준 tmp 경로."""
    import av
    h = hashlib.sha256()
    with av.open(src) as ci, av.open(dst, "w", format="mp4") as co:
        st = ci.streams.video[0]
        rate = clip_io._rate(st, fps)
        need = n_src(rate, T, fps)
        cc = st.codec_context
        pix = cc.pix_fmt
        if n24(need, rate) != N24:
            raise RuntimeError(f"지원하지 않는 원본 fps {rate}: 처음 {T}/{fps} 초 ({need} frame) 를 24 fps 로 다시 고르면 {n24(need, rate)} frame ≠ {N24} "
                               "→ window 수가 다른 clip 과 달라 점수를 비교할 수 없음 (docstring '제한')")
        os_ = co.add_stream("libx264", rate=rate)
        os_.width, os_.height, os_.pix_fmt, os_.options = cc.width, cc.height, "yuv420p", dict(ENC)
        os_.time_base = 1 / rate
        oc = os_.codec_context
        for k in ("color_range", "colorspace", "color_primaries", "color_trc"):
            setattr(oc, k, getattr(cc, k))
        n = 0
        for f in ci.decode(st):
            if n >= need:
                break
            if f.format.name != "yuv420p":
                f = f.reformat(format="yuv420p")
            f.pts, f.time_base, f.pict_type = n, 1 / rate, 0
            _digest(h, f)
            for p in os_.encode(f):
                co.mux(p)
            n += 1
        for p in os_.encode(None):
            co.mux(p)
    if n < need:
        raise RuntimeError(f"{n} frame < {need} (처음 {T}/{fps} 초, {rate} fps)")
    h2, m = hashlib.sha256(), 0
    with av.open(dst) as c:                                       # 다시 decode 해서 화소·frame 수·fps 확인
        s2 = c.streams.video[0]
        r2 = s2.average_rate
        for f in c.decode(s2):
            _digest(h2, f); m += 1
    if m != n or h2.hexdigest() != h.hexdigest() or r2 != rate:
        raise RuntimeError(f"다시 읽은 결과가 다름: frame {m}/{n}, fps {r2}/{rate}, 화소 {'같음' if h2.hexdigest() == h.hexdigest() else '다름'}")
    return {"n_frames": n, "fps": str(rate), "n24": n24(n, rate), "W": cc.width, "H": cc.height, "src_pix_fmt": pix, "pixel_sha256": h.hexdigest()}


def one(a, cf, r):
    """→ (id, 'skip' | 'ok' | 오류 문자열)."""
    i = r["id"]
    try:
        src = C.src_fp(a.video_root, r["video"])
        want = conf_fp(cf, src)
        if is_done(a.out, i, want):
            return i, "skip"
        tmp = os.path.join(a.out, f".{i}.tmp.{os.getpid()}.mp4")
        try:
            m = encode(os.path.join(a.video_root, r["video"]), tmp, a.T, a.fps)
            mp = meta_path(a.out, i)
            if os.path.exists(mp):
                os.unlink(mp)                                     # 옛 meta 가 새 영상의 완료 표시가 되지 않게
            os.replace(tmp, clip_path(a.out, i))
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        C.write_json(mp, {"id": i, "video": r["video"], "src": src, "out_sha256": C.content_sha(clip_path(a.out, i)), "conf_fp": want, **m})
        return i, "ok"
    except Exception as e:
        return i, f"{type(e).__name__}: {e}"


def verify(clip_dir, rows, src_root=None, T=81, fps=16):
    """ftwin 폴더가 이 목록에 대해 완전한지: 폴더 이름·condition.json·clip 마다 meta 와 파일 sha256 (src_root 를 주면 지금 원본 sha256 도).
    → 지문 (16 자). 하나라도 어긋나면 멈춤."""
    if os.path.basename(os.path.realpath(clip_dir)) != DIR_NAME:
        raise SystemExit(f"[ft_window] 폴더 이름이 {DIR_NAME} 이 아님: {clip_dir}")
    cf = C.read_json(os.path.join(clip_dir, "condition.json"))
    if cf != conf(T, fps):
        raise SystemExit(f"[ft_window] {clip_dir}/condition.json 이 없거나 다름 (지금 판 {conf(T, fps)})")
    bad, items = [], []
    for r in rows:
        m = C.read_json(meta_path(clip_dir, r["id"])) or {}
        ok = r["video"] == r["id"] + ".mp4" and m.get("video") == r["video"] and m.get("conf_fp") == conf_fp(cf, m.get("src")) \
            and is_done(clip_dir, r["id"], m.get("conf_fp")) and (src_root is None or C.src_fp(src_root, r["video"]) == m.get("src"))
        if not ok:
            bad.append(r["id"])
        items.append([r["id"], m.get("out_sha256"), m.get("src")])
    if bad:
        raise SystemExit(f"[ft_window] 없거나 바뀐 ftwin clip {len(bad)}/{len(rows)} (예 {bad[:3]}) in {clip_dir} → ft_window 를 같은 명령으로 이어서")
    return C.fp({"conf": cf, "items": items})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", nargs="+", required=True, help="csv (id, video) 하나 이상")
    ap.add_argument("--video_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=81); ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=16, help="한 묶음의 clip 수"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    from utils_local.motive.outpath import check_no_links, check_out
    check_out(a.out, "ft_window"); check_no_links(a.out, "ft_window")
    if os.path.basename(os.path.normpath(a.out)) != DIR_NAME or min(a.T, a.fps, a.batch_size, a.workers) < 1:
        raise SystemExit(f"[ft_window] --out 의 마지막 폴더는 {DIR_NAME}, T·fps·batch_size·workers ≥ 1")
    if Fraction(a.T, a.fps) != Fraction(81, 16):
        raise SystemExit(f"[ft_window] 구간은 81/16 초만 지원 (--T {a.T} --fps {a.fps}): 점수 쪽 frame 수가 {N24} 로 고정")
    if os.path.realpath(a.out) == os.path.realpath(a.video_root):
        raise SystemExit("[ft_window] --out 이 --video_root 와 같음 (원본을 덮어씀)")
    rows = {}
    for p in a.list:
        for r in C.read_rows(p, ("id", "video")):
            if r["video"] != r["id"] + ".mp4":
                raise SystemExit(f"[ft_window] {p}: video {r['video']!r} ≠ id + '.mp4'")
            rows[r["id"]] = r
    rows = list(rows.values())
    miss = [r["video"] for r in rows if not os.path.isfile(os.path.join(a.video_root, r["video"]))]
    if miss:
        raise SystemExit(f"[ft_window] 영상 없음 {len(miss)} 개 (예 {miss[:3]})")
    cf, cp = conf(a.T, a.fps), os.path.join(a.out, "condition.json")
    old = C.read_json(cp)
    if old is not None and old != cf:
        raise SystemExit(f"[ft_window] {cp} 가 다른 설정 ({old} ≠ {cf}) → 다른 --out")
    if old is None and os.path.isdir(a.out) and any(f.endswith(".mp4") for f in os.listdir(a.out)):
        raise SystemExit(f"[ft_window] {a.out} 에 condition.json 없이 mp4 가 있음 → 옮긴 뒤 다시")
    if old is None:
        C.write_json(cp, cf)
    from utils_local.common.progress import pbar
    n, bad = {"ok": 0, "skip": 0}, []
    bar = pbar(total=len(rows), desc="[ft_window]", unit="clip")
    for b in C.batches(rows, a.batch_size):
        for i, s in C.parallel_map(lambda r: one(a, cf, r), b, a.workers):
            bar.update(1)
            if s in n:
                n[s] += 1
            else:
                bad.append((i, s)); print(f"[ft_window] {i}: {s}", flush=True)
    bar.close(); C.flush_sha_cache()
    print(f"[{'Done' if not bad else '실패 ' + str(len(bad))}] ft_window: 새로 {n['ok']}, 건너뜀 {n['skip']} / {len(rows)} → {a.out}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
