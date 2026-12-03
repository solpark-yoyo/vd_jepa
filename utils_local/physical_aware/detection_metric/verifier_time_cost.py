"""verifier 별 영상 하나 채점 시간·peak VRAM (논문 Fig. 11 과 같은 물음; A6000 한 장, 영상 하나씩 = 모든 행 같은 batch).

  measure --metric <m> : warm-up 뒤 영상마다 decode 제외 (전처리 + GPU 계산 + 최종 점수) / 포함 (decode 까지) 초. 경계는 모든 metric 이 같음: frame 배열이 메모리에 있는 때부터 최종 점수 (row) 까지
      → <record>/time_analysis/<m>.json
     peak_alloc = torch.cuda.max_memory_allocated, peak_smi = 이 process 의 nvidia-smi 사용량 (표본). 행마다 새 process (다른 모델이 VRAM 에 섞이지 않게).
  table                : record 의 json → <results>/time_analysis.md. 논문 값은 † 열 (H100, 다른 장비라 직접 비교 아님).
     'OR ensemble' 시간 = 있는 backbone 의 합 (공식 4 개가 아니면 그 수를 적음), VRAM = 순차 실행 최댓값.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

from utils_local.physical_aware.detection_metric import score as SC

PAPER = {"videomae": ("0.47", "-"), "wm_vitg": ("1.50", "9.3 GB"), "geo_dinov3": ("0.25", "1.2 GB"), "geo_or": ("1.00", "2.0 GB")}
NAME = {"videomae": "VideoMAE", "wm_vitg": "WMReward (ViT-g)", "wm_vitl": "WMReward (ViT-L)", "geo_dinov2": "GEOPHYS (DINOv2)", "geo_dinov3": "GEOPHYS (DINOv3)",
        "geo_cornet": "GEOPHYS (CORnet-S)", "geo_vonenet": "GEOPHYS (VOneNet)", "voe": "ours (VoE)"}


def smi_peak(stop, out, pid):
    while not stop.is_set():
        try:
            t = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
            for line in t.splitlines():
                p, m = [x.strip() for x in line.split(",")]
                if int(p) == pid and m.isdigit():
                    out[0] = max(out[0], int(m))
        except Exception:
            pass
        stop.wait(0.5)


def key_of(a, vids):
    import hashlib
    return hashlib.sha256(json.dumps([a.metric, a.n, a.warmup, vids, [SC.file_sha(os.path.join(a.data_root, v)) for v in vids], os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                                      SC.CODE_VER, [SC.ckpt_id(p) for p in SC.ckpt_files(a.metric)]]).encode()).hexdigest()


def common_of(a, vids, gpu):
    """모든 행이 함께 쓰는 조건 (영상·순서·내용·warm-up·GPU)."""
    import hashlib
    return hashlib.sha256(json.dumps([vids, [SC.file_sha(os.path.join(a.data_root, v)) for v in vids], a.n, a.warmup, gpu]).encode()).hexdigest()


def cmd_measure(a):
    import torch
    full = SC.read_list(a.list); vids = full[:a.n + a.warmup]
    if a.n < 2 or a.warmup < 0:
        raise SystemExit("[verifier_time_cost] --n ≥ 2, --warmup ≥ 0")
    if len(vids) < a.warmup + a.n:
        raise SystemExit(f"[verifier_time_cost] 영상 {len(vids)} 개 < warm-up {a.warmup} + {a.n}")
    key = key_of(a, vids); out = os.path.join(a.out, f"{a.metric}.json")
    if os.path.exists(out) and json.load(open(out)).get("key") == key:
        print(f"[verifier_time_cost] {a.metric}: 같은 조건의 측정이 있음", flush=True); return 0
    paths = [os.path.join(a.data_root, v) for v in vids]
    step = SC.voe_step(full, a.data_root)          # score.py 와 같이 목록 전체로 if a.metric == "voe" else 4
    sc = SC.make_scorer(a.metric, "cuda", step, ("direct",), False)
    peak = [0]; stop = threading.Event(); th = threading.Thread(target=smi_peak, args=(stop, peak, os.getpid()), daemon=True); th.start()
    exc, inc = [], []
    for i, p in enumerate(paths):
        if i == a.warmup:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter(); d = sc.decode(p); t1 = time.perf_counter()
        sc.row(sc.run(sc.prep(d))); torch.cuda.synchronize(); t2 = time.perf_counter()
        if i >= a.warmup:
            exc.append(t2 - t1); inc.append(t2 - t0)
    alloc = torch.cuda.max_memory_allocated() / (1 << 20); stop.set(); th.join()
    r = {"key": key, "common": common_of(a, vids, torch.cuda.get_device_name(0)), "videos": len(vids), "sec_excl": exc, "sec_incl": inc, "metric": a.metric, "n": len(exc), "warmup": a.warmup, "gpu": torch.cuda.get_device_name(0), "voe_step": step if a.metric == "voe" else None,
         "sec_excl_decode_mean": float(np.mean(exc)), "sec_excl_decode_std": float(np.std(exc)), "sec_incl_decode_mean": float(np.mean(inc)), "sec_incl_decode_std": float(np.std(inc)),
         "peak_alloc_mib": round(alloc), "peak_smi_mib": peak[0] or None}
    os.makedirs(a.out, exist_ok=True); json.dump(r, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
    print(json.dumps(r), flush=True); return 0


def cmd_table(a):
    R = {m: json.load(open(os.path.join(a.out, f"{m}.json"))) for m in (a.metrics.split(',') if a.metrics else SC.METRICS) if os.path.exists(os.path.join(a.out, f"{m}.json"))}
    if not R:
        raise SystemExit("[verifier_time_cost] 측정 json 없음")
    if len({r["common"] for r in R.values()}) != 1:
        raise SystemExit("[verifier_time_cost] 측정 조건 (영상·GPU) 이 행마다 다름 → record 의 옛 json 을 옮기고 다시")
    rows = []
    def cell(r):
        return [f"{r['sec_excl_decode_mean']:.3f} ± {r['sec_excl_decode_std']:.3f}", f"{r['sec_incl_decode_mean']:.3f} ± {r['sec_incl_decode_std']:.3f}",
                f"{r['peak_alloc_mib'] / 1024:.1f}", "N/A" if r["peak_smi_mib"] is None else f"{r['peak_smi_mib'] / 1024:.1f}"]
    for m in ("videomae", "wm_vitg", "wm_vitl", "geo_dinov2", "geo_dinov3", "geo_cornet", "geo_vonenet"):
        if m in R:
            rows.append([NAME[m], *cell(R[m]), *PAPER.get(m, ("-", "-"))])
    geo = [R[m] for m in SC.METRICS if m.startswith("geo_") and m in R]
    if geo:
        ex, ic = sum(np.array(r["sec_excl"]) for r in geo), sum(np.array(r["sec_incl"]) for r in geo)      # 같은 영상의 backbone 시간 합 → 평균·표준편차
        smi = [r["peak_smi_mib"] for r in geo]
        o = {"sec_excl_decode_mean": float(ex.mean()), "sec_excl_decode_std": float(ex.std()), "sec_incl_decode_mean": float(ic.mean()), "sec_incl_decode_std": float(ic.std()),
             "peak_alloc_mib": max(r["peak_alloc_mib"] for r in geo), "peak_smi_mib": None if None in smi else max(smi)}
        rows.append([f"GEOPHYS OR ensemble ({len(geo)} backbone, 순차 합)", *cell(o), *PAPER["geo_or"]])
    if "voe" in R:
        rows.append([NAME["voe"], *cell(R["voe"]), "-", "-"])
    h = ["Verifier", "s/video (decode 제외) ↓", "s/video (decode 포함) ↓", "peak alloc GB ↓", "peak nvidia-smi GB ↓", "논문 s/video †", "논문 VRAM †"]
    md = ["| " + " | ".join(h) + " |", "|---" * len(h) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]
    g = next(iter(R.values()))
    txt = "# verifier 채점 시간 (영상 하나씩)\n\n" + "\n".join(md) + f"\n\n- GPU {g['gpu']}, warm-up {g['warmup']} 개 뒤 영상 {sorted({r['n'] for r in R.values()})} 개, 평균 ± 표준편차. GEOPHYS 는 DINOv3 없음이면 그 행이 빠지고 OR 은 있는 backbone 만의 합.\n- † = 논문 (arXiv 2606.20707 Fig. 11, H100 한 장) 인용값: 장비가 다름.\n"
    os.makedirs(a.results, exist_ok=True); p = os.path.join(a.results, "time_analysis.md"); open(p + ".tmp", "w").write(txt); os.replace(p + ".tmp", p)
    print(txt); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("measure", "table")); ap.add_argument("--metric", choices=SC.METRICS); ap.add_argument("--list"); ap.add_argument("--data_root")
    ap.add_argument("--out", required=True, help="record/time_analysis"); ap.add_argument("--results", default=""); ap.add_argument("--metrics", default="", help="table: 이 metric 만 (쉼표)")
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--warmup", type=int, default=3)
    a = ap.parse_args(argv)
    for p in (a.out, a.results):
        if p and not os.path.realpath(p).startswith(os.path.join(os.path.realpath(SC.ROOT), "workdir") + os.sep):
            raise SystemExit(f"[verifier_time_cost] 결과는 {SC.ROOT}/workdir 안: {p}")
    return cmd_measure(a) if a.cmd == "measure" else cmd_table(a)


if __name__ == "__main__":
    sys.exit(main())
