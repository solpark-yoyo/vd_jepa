"""물리 타당성 평가 입구 하나: video 폴더 + caption csv + benchmark 이름 → videophy · videophy2 · phygenbench.

  python -m utils_local.physbench.physical_aware_eval --videos <results/<prompt_name>> --captions <csv: video,caption> --target_dir <method 폴더> --setting <setting> \
      --benches videophy2,phygenbench [--batch_size 8] [--dry_run]
출력 (shells/_paths.sh 의 wd_eval·wd_record 와 같은 자리):
  <target_dir>/eval/physical_aware/<bench>/<N>/          집계 json·per-video csv (videophy2 는 videophy2_tracks.json = Hard/Activity/Interaction/Overall 도)
  <target_dir>/record/<prompt_name>/<N>/<bench>/         점수 원본·지문·작업공간
  (<prompt_name>·<N> = --setting 에서 읽음, utils_local/common/wd_layout. record/<prompt_name>/generation.txt 가 --setting 과 다르면 멈춤)
caption csv 하나는 한 prompt 묶음이므로, benchmark 마다 prompt 가 다르면 benchmark 별로 따로 부른다. 이어 하기는 각 평가기가 맡음 (같은 명령).
"""
import argparse
import os
import re
import subprocess
import sys

from utils_local.common import wd_layout as W
from utils_local.physbench.phygenbench_eval import check_output_dir as check_inside
from utils_local.physical_aware.b14_report import need_same_gen

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CK = os.path.join(ROOT, "ckpt", "original_ckpt", "evaluator", "phyeval")
BENCH = ("videophy", "videophy2", "phygenbench")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")


def out_dirs(a, b):
    """benchmark b 의 (eval 폴더, record 폴더)."""
    return W.eval_dir(a.target_dir, b, a.setting), os.path.join(W.record_dir(a.target_dir, a.setting), b)


def plan(a):
    out = []
    for b in a.benches:
        ev, rec = out_dirs(a, b)
        base = ["--videos", a.videos, "--captions", a.captions, "--eval_dir", ev, "--record_dir", rec, "--batch_size", str(a.batch_size)]
        if b == "phygenbench":
            out.append([sys.executable, "-m", "utils_local.physbench.phygenbench_eval"] + base + (["--dry_run"] if a.dry_run else []) + (["--allow_outside_workdir"] if a.allow_outside_workdir else []))
            continue
        ck = os.path.join(CK, "videocon_physics" if b == "videophy" else "videophy_2_auto")
        out.append([sys.executable, "-m", "utils_local.physbench.videophy_eval", "--bench", b, "--ckpt", ck] + base)
        if b == "videophy2":
            out.append([sys.executable, "-m", "utils_local.physbench.videophy2_tracks", "--per_video", os.path.join(ev, "videophy2_per_video.csv"),
                        "--out_json", os.path.join(ev, "videophy2_tracks.json")])
    return out


def main(argv=None, call=subprocess.call):
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--captions", required=True); ap.add_argument("--target_dir", required=True); ap.add_argument("--setting", required=True)
    ap.add_argument("--benches", required=True, help="쉼표로: videophy,videophy2,phygenbench (caption csv 의 prompt 묶음에 맞는 것만)"); ap.add_argument("--batch_size", type=int, default=8); ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--allow_outside_workdir", action="store_true", help="시험용: target_dir 가 ROOT/workdir 밖이어도 허용")
    a = ap.parse_args(argv)
    a.benches = [b.strip() for b in a.benches.split(",") if b.strip()]
    if not a.benches or any(b not in BENCH for b in a.benches) or len(set(a.benches)) != len(a.benches):
        raise SystemExit(f"[physical_aware_eval] --benches 는 {BENCH} 중에서 (겹치지 않게): {a.benches}")
    if not _NAME.match(a.setting) or ".." in a.setting:
        raise SystemExit(f"[physical_aware_eval] --setting 은 폴더 이름 하나: {a.setting!r}")
    for k in ("videos", "captions", "target_dir"):
        setattr(a, k, os.path.abspath(getattr(a, k)))
    wd = os.path.realpath(os.path.join(ROOT, "workdir"))
    if not a.allow_outside_workdir:
        for b in a.benches:                     # symlink 를 따라간 실제 출력 자리까지 확인
            for d in out_dirs(a, b):
                check_inside(d, wd)
    need_same_gen(a.target_dir, a.setting, "physical_aware_eval")
    for cmd in plan(a):
        print("+ " + " ".join(cmd), flush=True)
        if a.dry_run and "utils_local.physbench.phygenbench_eval" not in cmd:
            continue
        rc = call(cmd, cwd=ROOT)
        if rc:
            print(f"[physical_aware_eval] 멈춤 (exit {rc}): {cmd[2]}", flush=True)
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
