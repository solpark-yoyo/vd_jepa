"""학습·참조용 OpenVid pool 목록 (CPU): jepa_sample 에서 길이 ≥ --min_seconds 인 영상 중 --exclude 목록 (dev·보류 DB) 을 뺀 나머지에서 seed 고정 무작위 n 개.
PC 는 쓰지 않음 (PhyProbe 식 섭동 head·JEDi 참조 분포·VL-JEPA 식 text 대응 학습용). 이미 있으면 같은 내용인지 확인만 (다르면 멈춤).

  python -m utils_local.physical_aware.vjepa_proxy.pool_list --data_root datasets/openvid --exclude a.csv,b.csv --n 200 --seed 2 --out <exp>/record/pool/list.csv
"""
import argparse
import csv
import io
import os
import random
import sys


def build(data_root, excludes, n, seed, min_seconds):
    meta = list(csv.DictReader(open(os.path.join(data_root, "jepa_sample", "sample_seed=0.csv"), newline="", encoding="utf-8")))
    used = set()
    for e in excludes:
        rows = list(csv.DictReader(open(e, newline="", encoding="utf-8")))
        if not rows:
            raise SystemExit(f"[pool_list] 빈 제외 목록: {e}")
        used |= {os.path.basename(r["video"]) for r in rows}
    cand = sorted({m["video"]: m for m in meta if float(m["seconds"]) >= min_seconds and os.path.basename(m["video"]) not in used
                   and os.path.exists(os.path.join(data_root, "jepa_sample", m["video"]))}.values(), key=lambda m: m["video"])
    if len(cand) < n:
        raise SystemExit(f"[pool_list] 후보 {len(cand)} < n {n}")
    pick = random.Random(seed).sample(cand, n)
    buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(["video", "caption"])
    w.writerows([[os.path.join("jepa_sample", m["video"]), m["caption"].strip()] for m in pick])
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True); ap.add_argument("--exclude", required=True, help="쉼표 목록 (video 열 csv)")
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=2); ap.add_argument("--min_seconds", type=float, default=4.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from utils_local.physical_aware.vjepa_proxy.extract import check_in_workdir
    check_in_workdir(a.out)
    txt = build(a.data_root, [e for e in a.exclude.split(",") if e], a.n, a.seed, a.min_seconds)
    if os.path.exists(a.out):
        if open(a.out, encoding="utf-8").read() != txt:
            raise SystemExit(f"[pool_list] {a.out} 가 지금 만든 목록과 다름 → 다른 폴더를 쓰거나 옮긴 뒤 다시")
        print(f"[pool_list] 이미 있음 (같음): {a.out}"); return 0
    os.makedirs(os.path.dirname(a.out), exist_ok=True); tmp = a.out + f".tmp.{os.getpid()}"
    open(tmp, "w", encoding="utf-8").write(txt); os.replace(tmp, a.out)
    print(f"[pool_list] {a.n} 영상 → {a.out}"); return 0


if __name__ == "__main__":
    sys.exit(main())
