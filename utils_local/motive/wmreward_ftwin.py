"""[motive] wmreward_ftwin arm 의 점수 (GPU): WMReward 공식 surprise 를 FT 구간 clip (ft_window.py 의 ftwin_clips) 전체에서 잼.

  python -m utils_local.motive.wmreward_ftwin --pool_list <lists/pool_valid.csv> --video_root <record>/ftwin_clips --src_root <OpenVid 원본 폴더> \
      --out <record>/wmreward_ftwin/scores.jsonl [--batch_size 4] [--num_gpus N] [--device cuda]
wmreward_pool.py 에 옵션을 더하지 않고 파일을 나눈 까닭: 그 파일의 source sha256 이 기존 wmreward arm 의 condition.json 에 들어 있어 한 글자만 고쳐도
  기존 점수를 이어 하거나 다시 확인할 수 없음. 여기서는 wmreward_pool 의 함수 (scorer·이어 하기·조각·merge·조건 검사) 를 그대로 부르고
  (1) frame 고르기 (가운데 4 초 → clip 전체를 24 fps 로 다시 고른 122 frame; extract v2 의 center_sec 0 과 같은 frame) 와
  (2) condition 의 clip 항목 ("window": "ft", ftwin 지문) 만 바꿔 끼움. 출력 형식·부호·선택 명령 (select wmreward --window ft) 은 같음.
frame 수가 122 가 아닌 clip 은 실패로 침 (window 수 27 개로 모두 같아야 mode 'max' 를 비교할 수 있음).
window 27 개 (16 frame, 4 칸) 가 덮는 것은 frame 0–119 이고 마지막 2 frame (120–121) 은 어느 window 에도 들어가지 않음 (Codex r1; 공식 window 그대로, padding 없음).
"""
import contextlib
import os
import sys

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH
from utils_local.motive import ft_window as FW
from utils_local.motive import wmreward_pool as WP

CODE_VER = "2026-12-02a"
SEC = 81 / 16


def whole_idx(n, src_fps, fps=FW.BASE_FPS):
    """clip 전체를 fps 로 다시 고른 index (extract.resample_idx); N24 장이 아니면 오류."""
    from utils_local.physical_aware.vjepa_proxy.extract import resample_idx
    sel = resample_idx(n, src_fps, fps)
    if len(sel) != FW.N24:
        raise RuntimeError(f"24 fps frame {len(sel)} ≠ {FW.N24} ({n} frame, {src_fps} fps)")
    return sel


def load_whole(path, center_sec, fps):
    """wmreward_pool.load_center 자리에 끼움 (center_sec 는 쓰지 않음: clip 전체)."""
    from decord import VideoReader
    vr = VideoReader(str(path))
    src = vr.get_avg_fps()
    if not src or src <= 0:
        raise RuntimeError(f"{path}: fps 를 못 읽음")
    return vr.get_batch(whole_idx(len(vr), src, fps)).asnumpy(), float(src)


@contextlib.contextmanager
def patched(ftwin_fp):
    def clip_cond(a):
        return {"window": "ft", "clip": f"whole ftwin clip (first 81/16 s) resampled to {a.fps} fps (extract.resample_idx rule), {FW.N24} frames; 27 windows cover frames 0-119, last 2 unused",
                "center_sec": SEC, "fps": a.fps, "n_frames": FW.N24, "ftwin_fp": ftwin_fp, "src_wmreward_ftwin": WP._sha(os.path.abspath(__file__)),
                "src_ft_window": WP._sha(os.path.abspath(FW.__file__)), "code": "motive.wmreward_ftwin", "code_ver": CODE_VER}
    old = WP.load_center, WP.clip_cond
    WP.load_center, WP.clip_cond = load_whole, clip_cond
    try:
        yield
    finally:
        WP.load_center, WP.clip_cond = old


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = WP.parser(); ap.description = __doc__
    ap.add_argument("--src_root", required=True, help="OpenVid 원본 폴더 (ftwin clip 이 지금 원본에서 나왔는지 sha256 확인)")
    a = ap.parse_args(argv)
    from utils_local.motive.outpath import check_out
    check_out(a.out, "wmreward_ftwin")
    if not a.out.endswith(".jsonl") or a.batch_size < 1:
        raise SystemExit("[wmreward_ftwin] --out 은 .jsonl, --batch_size ≥ 1")
    if a.center_sec != 4.0 or a.fps != FW.BASE_FPS:                # 4.0 = 물려받은 parser 의 기본값 (안 준 것)
        raise SystemExit("[wmreward_ftwin] --center_sec·--fps 는 쓰지 않음 (clip 전체, 24 fps 고정)")
    a.center_sec = SEC
    SH.check_shard(a.shard_id, a.num_shards)
    WP.check_paths(a)
    WP.check_min_seconds(a.pool_list, SEC, "wmreward_ftwin")
    rows = WP.read_pool(a.pool_list)
    from utils_local.motive.common import check_device, content_sha, flush_sha_cache
    ftwin_fp = FW.verify(a.video_root, rows, a.src_root)
    shas = {r["id"]: content_sha(os.path.join(a.video_root, r["video"])) for r in rows}
    flush_sha_cache()
    with patched(ftwin_fp):
        WP.check_condition(a, WP.full_condition(a))
        if a.num_gpus > 1:
            done_fn = lambda: len({r["id"] for p in [a.out] + SH.part_paths(a.out) for r in SH.read_jsonl(p) if WP.good(r, shas)})
            rc = MG.run_on_gpus("utils_local.motive.wmreward_ftwin", argv, a.num_gpus, os.path.join(os.path.dirname(os.path.abspath(a.out)), "log"),
                                done_fn=done_fn, total=len(rows), desc=f"wmreward_ftwin ×{a.num_gpus}gpu")
            return rc or WP.merge(a, rows, shas)
        if a.num_shards > 1:
            check_device(a, "wmreward_ftwin")
            return WP.run_shard(a, rows, shas)
        return WP.run_shard(a, rows, shas) or WP.merge(a, rows, shas)


if __name__ == "__main__":
    sys.exit(main())
