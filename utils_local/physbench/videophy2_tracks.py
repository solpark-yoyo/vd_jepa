"""VideoPhy-2 트랙별 표 (PhyGDPO, ECCV 2026 표의 열): Hard / Activity / Interaction / Overall.

  python -m utils_local.physbench.videophy2_tracks --per_video <eval>/videophy2_per_video.csv --out_json <eval>/videophy2_tracks.json
점수 = SA ≥ 4 이고 PC ≥ 4 인 video 의 비율 (0–1). 입력은 videophy_eval.py 의 per-video csv (video, caption, sa, pc); AutoRater 는 다시 돌리지 않음.
트랙 정의는 examples/assets/physical_aware/videophy2/full.csv (make_prompt_sets.py). 공식 test prompt 가 아닌 caption 이 있으면 멈춤.
"""
import argparse
import csv
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
META = os.path.join(ROOT, "examples", "assets", "physical_aware", "videophy2", "full.csv")


def load_meta(path=META):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["caption"]: r for r in csv.DictReader(f)}


def frac(rows):
    return {"score": sum(r["joint"] for r in rows) / len(rows), "n": len(rows)} if rows else {"score": None, "n": 0}


def tracks(rows, meta):
    """rows: dict(caption, sa, pc). 반환: 트랙별 {score, n} + 전체 포함 여부."""
    bad = sorted({r["caption"] for r in rows if r["caption"] not in meta})
    if bad:
        raise SystemExit(f"[videophy2_tracks] 공식 test prompt 가 아닌 caption {len(bad)} 개 (예 {bad[0][:60]!r})")
    if not rows:
        raise SystemExit("[videophy2_tracks] 집계할 video 가 없음")
    for r in rows:
        if not (math.isfinite(r["sa"]) and math.isfinite(r["pc"])):
            raise SystemExit(f"[videophy2_tracks] 유한하지 않은 점수: {r['caption'][:60]!r}")
    x = [dict(r, joint=int(r["sa"] >= 4 and r["pc"] >= 4), **{k: meta[r["caption"]][k] for k in ("track", "is_hard_any", "is_hard_majority")}) for r in rows]
    caps = {r["caption"] for r in rows}
    return {"Hard": frac([r for r in x if r["is_hard_any"] == "1"]), "Activity": frac([r for r in x if r["track"] == "Activity"]),
            "Interaction": frac([r for r in x if r["track"] == "Interaction"]), "Overall": frac(x),
            "Hard_majority_rule": frac([r for r in x if r["is_hard_majority"] == "1"]),
            "n_prompts": len(caps), "complete": caps == set(meta)}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--per_video", required=True); ap.add_argument("--out_json", required=True); ap.add_argument("--meta", default=META)
    a = ap.parse_args(argv)
    with open(a.per_video, newline="", encoding="utf-8") as f:
        rows = [{"caption": r["caption"], "sa": float(r["sa"]), "pc": float(r["pc"])} for r in csv.DictReader(f)]
    res = tracks(rows, load_meta(a.meta))
    res["note"] = "score = SA≥4 이고 PC≥4 비율 (PhyGDPO 표와 같은 정의). complete=false 면 공식 590 prompt 의 일부라 논문 수치와 직접 비교하지 않음"
    tmp = a.out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    os.replace(tmp, a.out_json)
    print("[videophy2_tracks] " + " · ".join(f"{k} {res[k]['score'] if res[k]['score'] is None else round(res[k]['score'], 4)} (n={res[k]['n']})" for k in ("Hard", "Activity", "Interaction", "Overall")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
