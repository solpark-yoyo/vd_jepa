"""폐쇄망에 OpenVid 학습 clip 이 몇 개 있는지 세기 (읽기만, GPU 없음).

  python -m utils_local.check.count_openvid --root datasets/openvid [--meta datasets/openvid/OpenVid-1M.csv]
mp4 파일 수, 그중 공식 metadata csv 에 caption 이 있는 수, 바탕 모델별 latent 저장 용량 추정을 출력한다.
  --min_frames T --max_clips 64000 [--seed 0] --count_only 1   → 학습에 쓸 clip 수만 출력 (T frame 이상, 고른 순서는 seed 로 고정)
  --min_frames T --max_clips 64000 --write_csv <csv> --path_root ROOT   → 학습 목록 csv (path, caption) 를 tmp → rename 으로 씀"""
import argparse
import csv
import os
import random
import sys

csv.field_size_limit(sys.maxsize)
LATENT_MB = {"Wan2.2-5B 704×1280×121": 48 * 31 * 44 * 80 * 4 / 1e6, "Wan2.1-1.3B 480×832×81": 16 * 21 * 60 * 104 * 4 / 1e6, "CogVideoX-5B 480×720×49": 16 * 13 * 60 * 90 * 4 / 1e6}


def find_mp4(root):
    out = {}
    for dp, _, fs in os.walk(root, followlinks=True):
        for f in fs:
            if f.endswith(".mp4"):
                out.setdefault(f, os.path.join(dp, f))
    return out


def count_captioned(meta, names):
    """metadata csv 를 한 줄씩 읽어 names 중 caption 이 있는 clip 수를 셈 (전체를 메모리에 올리지 않음)."""
    seen = set()
    with open(meta, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r.get("video") in names and r.get("caption"):
                seen.add(r["video"])
    return len(seen)


def select(meta, vids, min_frames, max_clips, seed=0):
    """학습에 쓸 clip [(파일 이름, caption)]: 영상이 있고 caption 이 있으며 frame 이 충분한 것. 이름순 → seed 로 섞음 → 앞 max_clips 개."""
    rows = {}
    with open(meta, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            v = r.get("video")
            if v in vids and r.get("caption") and float(r.get("frame") or 0) >= min_frames:
                rows[v] = " ".join(r["caption"].split())
    out = sorted(rows.items())
    random.Random(seed).shuffle(out)
    return out[:max_clips]


def write_list(rows, vids, out, root):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["path", "caption"])
        w.writerows((os.path.relpath(os.path.abspath(vids[v]), os.path.abspath(root)), c) for v, c in rows)
    os.replace(out + ".tmp", out)


def summary(n_mp4, n_cap):
    lines = [f"mp4 파일: {n_mp4} 개", f"caption 있는 clip (학습 가능): {n_cap} 개"]
    lines += [f"latent 저장 용량 추정 · {k}: {v * n_cap / 1e3:.1f} GB" for k, v in LATENT_MB.items()]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="datasets/openvid"); ap.add_argument("--meta", default="")
    ap.add_argument("--min_frames", type=int, default=0); ap.add_argument("--max_clips", type=int, default=64000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count_only", type=int, default=0); ap.add_argument("--write_csv", default=""); ap.add_argument("--path_root", default=".")
    a = ap.parse_args(argv)
    meta = a.meta or os.path.join(a.root, "OpenVid-1M.csv")
    if not os.path.isdir(a.root) or not os.path.isfile(meta):
        raise SystemExit(f"[count_openvid] 폴더 또는 metadata 없음: {a.root}, {meta}")
    vids = find_mp4(a.root)
    if a.count_only or a.write_csv:
        rows = select(meta, vids, a.min_frames, a.max_clips, a.seed)
        if a.write_csv:
            write_list(rows, vids, a.write_csv, a.path_root)
        print(len(rows))
        return 0
    print("\n".join(summary(len(vids), count_captioned(meta, set(vids)))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
