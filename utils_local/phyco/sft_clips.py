"""[phyco] S1 SFT clip 목록 (CPU) → csv (path, caption, source, group). 이 csv 를 jepa_reward.aux_data 가 latent 로 바꾸고
lora_train.train --loss base --lazy_data 1 이 학습 (PhyCo 부록 Table 6 "Wan2.2 text-only LoRA" 의 우리 판).
  phyco: scenario 공통 caption (common_caption_cosmos.txt) + 물성 문장 (judge_data._prop_value 의 scenario 안 3 분위:
         low/high 만 문장을 붙이고 가운데는 공통 caption 만) — PhyCo text-only 조건.
  wisa : WISA-80K 의 caption (json 의 caption·text·prompt 중 있는 것) 그대로.
eval split (judge_data.split_of, 같은 --eval_frac) 에 든 group 은 처음부터 빼서 judge 평가 영상이 SFT 에 들어가지 않게 함
(물성 문장 경계도 train 영상만으로; 값 기준 = judge_data.prop_bounds). 요청한 source 가 0 개면 멈춤.
같은 명령 다시: csv 를 다시 씀 (결정적: 정렬·hash 로만 고름).
"""
import argparse
import csv
import glob
import json
import os
import sys

from utils_local.phyco.judge_data import _prop_value, h01, scen_bounds, split_of

PROP_TXT = {
    "bounciness": ("The ball is very bouncy and rebounds high after each impact.", "The ball is barely elastic and stops bouncing almost immediately."),
    "deformable": ("The object is very soft and squashes strongly on impact before recovering.", "The object is stiff and barely deforms on impact."),
    "friction": ("The surface has strong friction, so the object slows down and stops quickly.", "The surface is slippery, so the object slides a long way."),
}


def phyco_rows(root, a):
    rows = []
    for scen in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith(".")):
        sdir = os.path.join(root, scen)
        capf = os.path.join(sdir, "common_caption_cosmos.txt")
        if not os.path.isfile(capf):
            continue
        cap = open(capf).read().strip()
        props = json.load(open(os.path.join(sdir, "props_of_interest.json"))) if os.path.isfile(os.path.join(sdir, "props_of_interest.json")) else []
        vids = sorted(glob.glob(os.path.join(sdir, "extracted", "*", "*", "*.mp4")))
        sid_of = lambda p: os.path.basename(os.path.dirname(p))
        vids = [p for p in vids if split_of(f"phyco:{scen}:{sid_of(p)}", a.eval_frac) == "train"]      # eval 영상은 처음부터 뺌
        vids = sorted(vids, key=lambda p: h01(f"sft:{scen}:{sid_of(p)}"))[:a.phyco_per_scen] if a.phyco_per_scen else vids
        vals = {}
        for vp in vids:
            mp = os.path.join(os.path.dirname(vp), "metadata.json")
            try:
                meta = json.load(open(mp))
            except (OSError, ValueError):
                meta = {}
            for prop in props:
                if prop in PROP_TXT:
                    v = _prop_value(meta, prop)
                    if v is not None:
                        vals.setdefault(prop, []).append((v, vp))
        extra = {vp: [] for vp in vids}
        bounds = scen_bounds(sdir, scen, props, a.eval_frac)        # judge_data 와 같은 함수·같은 train 영상 전부 → 같은 경계
        for prop, vv in vals.items():
            if prop not in bounds:
                continue
            q1, q2 = bounds[prop]
            for v, vp in vv:
                if v <= q1:
                    extra[vp].append(PROP_TXT[prop][1])
                elif v >= q2:
                    extra[vp].append(PROP_TXT[prop][0])
        for vp in vids:
            grp = f"phyco:{scen}:{sid_of(vp)}"
            rows.append(dict(path=vp, caption=" ".join([cap] + extra[vp]), source="phyco", group=grp))
    return rows


def wisa_rows(root, a):
    ann = os.path.join(root, "wisa80k", "data", "wisa-80k.json")
    vroot = os.path.join(root, "wisa80k_videos", "extracted")
    if not (os.path.isfile(ann) and os.path.isdir(vroot)):
        return []
    have = {}
    for dp, _, fn in os.walk(vroot):
        for f in fn:
            if f.endswith(".mp4"):
                have[f] = os.path.join(dp, f)
    data = json.load(open(ann))
    recs = data if isinstance(data, list) else list(data.values())
    rows = []
    for r in recs:
        if not isinstance(r, dict):
            continue
        name = os.path.basename(str(r.get("video_name") or r.get("path") or r.get("video") or ""))
        cap = r.get("captions") or r.get("caption")
        if name in have and isinstance(cap, str) and cap.strip():
            grp = "wisa:" + name
            if split_of(grp, a.eval_frac) == "eval":
                continue
            rows.append(dict(path=have[name], caption=cap.strip().replace("\n", " "), source="wisa", group=grp))
    rows.sort(key=lambda x: h01("sft:" + x["group"]))
    return rows[:a.wisa_max] if a.wisa_max else rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/phyco"); ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="phyco,wisa"); ap.add_argument("--eval_frac", type=float, default=0.1)
    ap.add_argument("--phyco_per_scen", type=int, default=1000); ap.add_argument("--wisa_max", type=int, default=5000)
    a = ap.parse_args(argv)
    from utils_local.phyco.qwen_judge import check_out
    check_out(a.out, "out")
    rows = []
    for src in a.sources.split(","):
        got = phyco_rows(os.path.join(a.root, "phyco_kubric"), a) if src == "phyco" else wisa_rows(a.root, a) if src == "wisa" else None
        if got is None:
            raise SystemExit(f"[sft_clips] 모르는 source: {src}")
        if not got:
            raise SystemExit(f"[sft_clips] {src}: clip 0 개 (받기·prep_data 를 먼저)")
        rows += got
    stems = [os.path.splitext(os.path.basename(r["path"]))[0] for r in rows]     # aux_data 는 파일 이름 stem 으로 구별
    if len(set(stems)) != len(stems):
        raise SystemExit("[sft_clips] 파일 이름 stem 이 겹침 (aux_data 가 멈춤)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "caption", "source", "group"]); w.writeheader(); w.writerows(rows)
    os.replace(a.out + ".tmp", a.out)
    n = {}
    for r in rows:
        n[r["source"]] = n.get(r["source"], 0) + 1
    print(f"[Done] sft_clips -> {a.out} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
