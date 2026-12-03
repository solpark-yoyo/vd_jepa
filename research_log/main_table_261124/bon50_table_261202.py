"""50-prompt BoN block (first 50 slots of vpfirst100 BoN) in the data-curation table format, then both blocks in one md."""
import csv, os, sys
import numpy as np

ROOT = "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0"
B = f"{ROOT}/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers"
CUR = f"{B}/motive/_tables/vpfirst50_seed0_352x640x81_fps16_nfe50/base+full_ft+random+motion_magnitude+vjepa_feat+wmreward+motive_wo_motion_mask+motive+voe_surprise_99f24fbe51/table.md"
ARMS = [("base", "base (seed 0)"), ("wmreward", "WMReward BoN"), ("vjs", "ours Full VJS BoN"), ("aprx_vjs_top1", "ours Top-1 VJS BoN"),
        ("aprx_vjs_top2", "ours Top-2 VJS BoN"), ("aprx_vjs_top4", "ours Top-4 VJS BoN"), ("voe", "ours VoE BoN"), ("pc_oracle", "PC oracle BoN (상한)")]
N = 50


def per_video(arm, bench):
    f = f"{B}/bon_{arm}/ncand=4/eval/physical_aware/{bench}/first100/{bench}_per_video.csv"
    return {r["video"]: (float(r["sa"]), float(r["pc"])) for r in csv.DictReader(open(f))}


def first50_videos():
    sel = list(csv.DictReader(open(f"{B}/bon_base/ncand=4/record/videophy/first100/selection.csv")))
    sel = [r for r in sel if int(r["prompt_id"][1:]) < N]
    assert len(sel) == N, len(sel)
    return [r["video"] for r in sel]


def ci(x, rng):
    bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return f"{x.mean():.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]"


def main(out):
    vids = first50_videos()
    rows, diffs = [], []
    data = {}
    for arm, label in ARMS:
        vp, vp2 = per_video(arm, "videophy"), per_video(arm, "videophy2")
        miss = [v for v in vids if v not in vp or v not in vp2]
        assert not miss, (arm, miss[:3])
        rng = np.random.default_rng(0)
        cols = [np.array([vp[v][0] >= 0.5 for v in vids], float), np.array([vp[v][1] >= 0.5 for v in vids], float),
                np.array([vp2[v][0] >= 4 for v in vids], float), np.array([vp2[v][1] >= 4 for v in vids], float)]
        data[arm] = cols
        rows.append(f"| {label} | " + " | ".join(ci(c, rng) for c in cols) + " |")
    for arm, label in ARMS[1:]:
        rng = np.random.default_rng(0)
        d = [data[arm][i] - data["wmreward" if arm != "wmreward" else "base"][i] for i in (1, 3)]
        ref = "WMReward" if arm != "wmreward" else "base"
        diffs.append(f"| {label} − {ref} | {ci(d[0], rng)} | {ci(d[1], rng)} |")
    cur = open(CUR).read().split("\n\n")[0]
    md = ["# BoN (rollout) 과 데이터 선별 — 같은 VideoPhy 앞 50 prompt", "",
          "두 블록은 생성 설정이 달라 base 가 다름 → 블록 안에서 자기 base 대비로 비교 (사용자 결정 2026-12-02).", "",
          "## A. 데이터 선별 (FT, Wan2.2-TI2V-5B 352×640×81 @16 fps, NFE 50, seed 0)", "", cur, "",
          "## B. Best-of-4 rollout (Wan2.2-TI2V-5B 480×832×97 @24 fps, NFE 50, 후보 seed 0·1000·2000·3000)", "",
          "| arm | VideoPhy SA↑ | VideoPhy PC↑ | VideoPhy-2 SA↑ | VideoPhy-2 PC↑ |", "|---|---:|---:|---:|---:|", *rows, "",
          "값 0–1 [영상 단위 bootstrap 95% CI, 10000 회, seed 0]. VideoPhy = 점수 ≥ 0.5 비율, VideoPhy-2 = 점수 ≥ 4 비율. vpfirst100 BoN 의 앞 50 slot (p00–p49) 을 다시 집계 (영상·점수는 100-prompt run 과 같음).",
          "PC oracle 은 후보 4 개 중 VideoPhy PC 원점수가 가장 높은 영상 → VideoPhy PC 칸은 고른 기준과 같은 평가기 (순환, 상한), VideoPhy-2 가 독립 확인.", "",
          "### B 의 짝 차이 (같은 prompt, PC 통과 여부 차)", "", "| 비교 | VideoPhy PC | VideoPhy-2 PC |", "|---|---:|---:|", *diffs, ""]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])
