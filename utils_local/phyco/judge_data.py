"""[phyco] S0 judge 학습·평가 항목 만들기 → <out>/items.jsonl (+ items.json 요약). CPU, 몇 초~분.

항목 = {id, video, question, label (1 = Yes 가 정답, 0 = No), source, kind, split, aug, pc (human PC 1–5, 없으면 null), group}
source
  vp2    VideoPhy-2 train (videophysics/videophy2_train; human label). kind
           pc   : PC_QUESTION, pc ≥ --pc_pos → 1, pc ≤ --pc_neg → 0, 그 사이 (기본 3) 는 학습에서 뺌 (평가 split 에는 pc 값으로 남김: kind=pc_mid)
           rule : physics_rules_followed → 1, physics_rules_unfollowed · human_violated_rules → 0 (rule_question)
  phyco  PhyCo-Sim (nnsriram97/phyco_kubric; 시뮬레이션 = 물리적으로 맞음). kind
           pc   : 원 영상 → 1 (aug=none); 시간 뒤집기 (aug=reverse; 중력 낙하·튕김이 거꾸로) · 조각 섞기 (aug=shuffle) · 중간 정지
                  (aug=freeze) → 0. aug 는 judge_train 이 cache frame 에 적용 (frame 순서만 바꿈).
           prop : props_of_interest 의 값 구간 질문 (restitution·friction·Neo-Hookean μ) — 값이 그 scenario 안 하위 1/3 → "low" 질문 1,
                  상위 1/3 → "high" 질문 1, 반대 질문 0 (가운데 1/3 은 뺌). (PhyCo 의 thresholded Yes/No 질문 꼴)
  wisa   WISA-80K (qihoo360/WISA-80K; 실제 영상) kind pc → 1 (+ reverse aug → 0, 시간 비대칭 category 만: --wisa_reverse_cats)
split: group (vp2 = caption, phyco = sample id, wisa = video id) 의 sha256 → [0,1) < --eval_frac 이면 eval. 같은 group 은 같은 split.
aug 음성은 움직임 검증 (aug_ok; motion.jsonl cache) 을 통과한 영상만 (정지·이미 멈춘 장면은 변환해도 물리적으로 맞을 수 있음).
prop 경계는 train split 값으로만 정하고 값 기준 (경계와 같은 값은 뺌).
요청한 source 의 항목이 0 개면 멈춤 (--allow_missing 이면 건너뛰고 items.json 에 적음).
같은 명령 다시: items.jsonl 이 있고 conf 가 같으면 아무것도 안 함 (data 가 더 내려받아졌으면 --force).
"""
import argparse
import ast
import csv
import glob
import hashlib
import json
import os
import sys

from utils_local.phyco.qwen_judge import PC_QUESTION, rule_question

AUGS_NEG = ("reverse", "shuffle", "freeze")
PROP_Q = {
    "bounciness": ("Does the ball bounce back high after hitting the surface (high restitution)? Answer Yes or No.",
                   "Does the ball barely bounce and quickly come to rest after hitting the surface (low restitution)? Answer Yes or No."),
    "deformable": ("Does the soft object deform strongly on impact (very soft material)? Answer Yes or No.",
                   "Does the soft object keep its shape almost rigidly on impact (stiff material)? Answer Yes or No."),
    "friction": ("Does the sliding object stop quickly because of strong friction? Answer Yes or No.",
                 "Does the sliding object keep sliding a long distance because of low friction? Answer Yes or No."),
}


def h01(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / float(1 << 48)


def split_of(group, frac):
    return "eval" if h01(group) < frac else "train"


def lit(s):
    if s is None or (isinstance(s, float)) or s == "":
        return []
    try:
        v = ast.literal_eval(s) if isinstance(s, str) else s
    except (ValueError, SyntaxError):
        return []
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else []


def vp2_items(root, a):
    csvp = os.path.join(root, "videophy2_training.csv")
    vdir = os.path.join(root, "videos")
    if not os.path.isfile(csvp):
        return None, f"없음: {csvp}"
    out, miss = [], 0
    rows = list(csv.DictReader(open(csvp, newline="", encoding="utf-8")))
    paths = []
    for r in rows:                                               # url …/<model 폴더>/<name> → videos/<model 폴더>/<name> (같은 name 이 다른 model 에 있음)
        parts = r["video_url"].split("?")[0].split("/")
        vp = os.path.join(vdir, parts[-2], parts[-1])
        if not os.path.isfile(vp) and ";" in parts[-1]:          # zip 안 이름은 ';' 앞에서 잘리고 확장자 없음 → prep_data 가 .mp4 를 붙임
            vp = os.path.join(vdir, parts[-2], parts[-1].split(";")[0] + ".mp4")
        paths.append(vp if os.path.isfile(vp) else None)
    cnt = {}
    for vp in paths:
        if vp:
            cnt[vp] = cnt.get(vp, 0) + 1
    amb = {vp for vp, c in cnt.items() if c > 1}                 # 잘린 이름이 겹치면 어느 행의 영상인지 모름 → 둘 다 뺌
    for i, (r, vp) in enumerate(zip(rows, paths)):
        if vp is None or vp in amb:
            miss += 1; continue
        grp = "vp2:" + r["caption"].strip()
        sp = split_of(grp, a.eval_frac); pc = int(r["pc"])
        base = dict(video=vp, source="vp2", split=sp, aug="none", pc=pc, group=grp)
        if pc >= a.pc_pos or pc <= a.pc_neg:
            out.append(dict(base, id=f"vp2/{i}/pc", question=PC_QUESTION, label=int(pc >= a.pc_pos), kind="pc"))
        elif sp == "eval":
            out.append(dict(base, id=f"vp2/{i}/pc", question=PC_QUESTION, label=-1, kind="pc_mid"))
        rules = [(x, 1) for x in lit(r.get("physics_rules_followed"))] + \
                [(x, 0) for x in lit(r.get("physics_rules_unfollowed")) + lit(r.get("human_violated_rules"))]
        for j, (rule, lab) in enumerate(rules[:a.max_rules]):
            out.append(dict(base, id=f"vp2/{i}/rule{j}", question=rule_question(rule), label=lab, kind="rule"))
    if a.max_missing_frac >= 0 and miss > a.max_missing_frac * len(rows):
        raise SystemExit(f"[judge_data] vp2 영상 없음 {miss}/{len(rows)} > --max_missing_frac {a.max_missing_frac} (prep_data 를 먼저)")
    return out, f"vp2 영상 없음·겹침 {miss} (겹친 파일 {len(amb)})"


STATIC_TYPES = ("dome", "platform", "floor", "ground", "wall", "table", "tower_base")   # 이름에 들어 있으면 정지 물체 (pool_table·cube_platform 등)


def _col(od, key):
    v = od.get(key)
    return v if isinstance(v, list) else []


def _prop_value(meta, prop):
    """metadata.json → 값 (클수록 "high" 질문이 정답). object_data 는 열 꼴 (key → 물체마다 값 list).
    bounciness = ball_restitution (없으면 움직이는 물체 restitution 최대), friction = ball_friction (없으면 움직이는 물체 friction 최대),
    deformable = −neo_hookean_mu (μ 작을수록 무름 → 많이 변형)."""
    od = meta.get("object_data") if isinstance(meta.get("object_data"), dict) else {}
    types = _col(od, "type")
    moving = [k for k, t in enumerate(types) if not any(w in str(t).lower() for w in STATIC_TYPES)]
    def pick(key):
        col = _col(od, key)
        vals = [col[k] for k in moving if k < len(col) and isinstance(col[k], (int, float))]
        return max(vals) if vals else None
    if prop == "bounciness":
        v = meta.get("ball_restitution", meta.get("pool_ball_restitution"))
        return float(v) if isinstance(v, (int, float)) else pick("restitution")
    if prop == "friction":
        v = meta.get("ball_friction", meta.get("pool_ball_friction", meta.get("brick_friction", meta.get("object_friction"))))
        return float(v) if isinstance(v, (int, float)) else pick("friction")
    if prop == "deformable":
        mu, use = _col(od, "neo_hookean_mu"), _col(od, "use_neo_hookean")
        vals = [-float(mu[k]) for k in range(min(len(mu), len(use))) if use[k] and isinstance(mu[k], (int, float))]
        return max(vals) if vals else None
    return None


def motion_profile(path, n=16, size=(64, 112)):
    """영상 → 고르게 n 장 (작게) 의 이웃 frame 평균 절대 차 [n−1] (0–1 pixel). aug 음성 검증용."""
    import decord
    import numpy as np
    vr = decord.VideoReader(path, ctx=decord.cpu(0), width=size[1], height=size[0])
    idx = np.linspace(0, len(vr) - 1, num=n).round().astype(np.int64).tolist()
    x = vr.get_batch(idx).asnumpy().astype(np.float32) / 255.0
    return np.abs(np.diff(x, axis=0)).mean(axis=(1, 2, 3)).tolist()


class MotionCache:
    """<out>/motion.jsonl: video → {fp, prof}. 같은 명령 다시 = 읽기만 (영상 지문이 같을 때)."""

    def __init__(self, path):
        self.path, self.d = path, {}
        if os.path.isfile(path):
            with open(path) as f:
                for line in f:
                    if line.endswith("\n"):
                        try:
                            x = json.loads(line); self.d[x["video"]] = x
                        except ValueError:
                            pass
        _truncate_partial(path)
        self.f = open(path, "a")

    def get(self, vp):
        from utils_local.phyco.qwen_judge import vid_fp
        fp = vid_fp(vp)
        x = self.d.get(vp)
        if x and x.get("fp") == fp and x.get("prof") is not None:      # 실패 (None) 는 다시 계산
            return x["prof"]
        try:
            prof = motion_profile(vp)
        except Exception as e:                                 # noqa: BLE001 — 읽을 수 없는 영상은 aug 를 만들지 않음
            print(f"[judge_data] motion 못 읽음 {vp}: {e}", flush=True); prof = None
        if prof is not None:
            self.d[vp] = {"video": vp, "fp": fp, "prof": prof}
            self.f.write(json.dumps(self.d[vp]) + "\n"); self.f.flush()
        return prof


def _truncate_partial(path):
    """끊긴 마지막 줄 (개행 없음) 을 잘라 냄 → 이어 쓰기가 깨진 줄에 붙지 않게."""
    if not os.path.isfile(path):
        return
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)


def aug_ok(aug, prof, thr):
    """aug 결과가 물리 위반임을 보장할 만큼 움직임이 있는지 (PhyCo-Sim 은 모두 마찰·비탄성으로 에너지가 줄어드는 낙하·충돌·미끄러짐 →
    거꾸로 돌리면 정지 물체가 스스로 튀어 오르거나 가속 (에너지 증가); 움직이는 중에 멈추면 공중 정지; 움직이는 경계에서 섞으면 순간이동.
    WISA 는 --wisa_reverse_cats 의 비가역 현상만. 이 가정이 깨지는 남은 경우 (아주 느린 움직임 등) 는 --motion_thr 로 줄임).
    reverse: 전체 움직임 평균 > thr (정지 장면을 뒤집어도 같은 영상) · freeze: 멈추는 자리 (T/3) 뒤 움직임 평균 > thr (원래도 멈춘 장면 제외) ·
    shuffle: 조각 경계 (1/4·2/4·3/4) 근처 움직임 최소 > thr (경계에서 움직이고 있어야 순간이동이 됨)."""
    if prof is None:
        return False
    n = len(prof)
    if aug == "reverse":
        return sum(prof) / n > thr
    if aug == "freeze":
        tail = prof[(n + 1) // 3:]
        return bool(tail) and sum(tail) / len(tail) > thr
    if aug == "shuffle":
        return min(prof[min(n - 1, round(k * (n + 1) / 4) - 1)] for k in (1, 2, 3)) > thr
    raise ValueError(aug)


def prop_bounds(tr):
    """train 값 → (q1, q2): v ≤ q1 → low, v ≥ q2 → high, 사이는 뺌 (같은 값은 늘 같은 쪽, q1 < q2 라 겹치지 않음).
    서로 다른 값이 6 개 이하 (이산 격자) 면 가장 작은 값 = low, 가장 큰 값 = high; 아니면 1/3·2/3 분위. 값이 3 종 미만이면 (None, None)."""
    u = sorted(set(tr))
    if len(u) < 3:
        return None, None
    if len(u) <= 6:
        return u[0], u[-1]
    q1, q2 = tr[len(tr) // 3], tr[len(tr) - 1 - len(tr) // 3]
    return (q1, q2) if q1 < q2 else (None, None)


def scen_bounds(sdir, scen, props, eval_frac):
    """scenario 의 train split 영상 전부 (영상 수 상한으로 고르기 전) 의 물성값 → {prop: (q1, q2)}. judge_data·sft_clips 가 같은 함수를 써서
    같은 값에 늘 같은 구간 판정을 줌 (eval 값은 쓰지 않음)."""
    vals = {}
    for vp in sorted(glob.glob(os.path.join(sdir, "extracted", "*", "*", "*.mp4"))):
        sid = os.path.basename(os.path.dirname(vp))
        if split_of(f"phyco:{scen}:{sid}", eval_frac) != "train":
            continue
        try:
            meta = json.load(open(os.path.join(os.path.dirname(vp), "metadata.json")))
        except (OSError, ValueError):
            continue
        for prop in props:
            if prop in PROP_Q:
                v = _prop_value(meta, prop)
                if v is not None:
                    vals.setdefault(prop, []).append(float(v))
    out = {}
    for prop, vv in vals.items():
        q1, q2 = prop_bounds(sorted(vv))
        if q1 is not None:
            out[prop] = (q1, q2)
    return out


def phyco_items(root, a, motion):
    if not os.path.isdir(root):
        return None, f"없음: {root}"
    out, notes = [], []
    for scen in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith(".")):
        sdir = os.path.join(root, scen)
        props = []
        if os.path.isfile(os.path.join(sdir, "props_of_interest.json")):
            props = json.load(open(os.path.join(sdir, "props_of_interest.json")))
        vids = sorted(glob.glob(os.path.join(sdir, "extracted", "*", "*", "*.mp4")))    # prep_data 가 rgba.mp4 만 (이름 바꿔) 풂
        key = lambda p: h01(f"pick:{scen}:{os.path.basename(os.path.dirname(p))}")      # 경로가 아니라 scenario·sample id 로
        if a.phyco_per_scen:
            vids = sorted(vids, key=key)[:a.phyco_per_scen]
        rows, n_aug, n_aug_drop = [], 0, 0
        for vp in vids:
            sid = os.path.basename(os.path.dirname(vp))
            grp = f"phyco:{scen}:{sid}"
            sp = split_of(grp, a.eval_frac)
            base = dict(video=vp, source="phyco", split=sp, pc=None, group=grp)
            out.append(dict(base, id=f"phyco/{scen}/{sid}/pc", question=PC_QUESTION, label=1, kind="pc", aug="none"))
            aug = AUGS_NEG[int(h01("aug:" + grp) * len(AUGS_NEG))]
            if aug_ok(aug, motion.get(vp), a.motion_thr):
                out.append(dict(base, id=f"phyco/{scen}/{sid}/pc_{aug}", question=PC_QUESTION, label=0, kind="pc", aug=aug)); n_aug += 1
            else:
                n_aug_drop += 1
            mp = os.path.join(os.path.dirname(vp), "metadata.json")
            if props and os.path.isfile(mp):
                try:
                    meta = json.load(open(mp))
                except (OSError, ValueError):
                    meta = {}
                for prop in props:
                    if prop in PROP_Q:
                        v = _prop_value(meta, prop)
                        if v is not None:
                            rows.append((prop, float(v), base, sid))
        n_prop = 0
        bounds = scen_bounds(sdir, scen, props, a.eval_frac)                     # train 영상 전부 (상한 전) 로만 → sft_clips 와 같은 경계, eval 유출 없음
        for prop in sorted({r[0] for r in rows}):
            rr = [r for r in rows if r[0] == prop]
            if prop not in bounds:
                continue
            q1, q2 = bounds[prop]
            for _, v, base, sid in rr:
                lvl = "low" if v <= q1 else ("high" if v >= q2 else None)
                if lvl is None:
                    continue
                qh, ql = PROP_Q[prop]
                out.append(dict(base, id=f"phyco/{scen}/{sid}/{prop}_h", question=qh, label=int(lvl == "high"), kind="prop", aug="none"))
                out.append(dict(base, id=f"phyco/{scen}/{sid}/{prop}_l", question=ql, label=int(lvl == "low"), kind="prop", aug="none"))
                n_prop += 2
        notes.append(f"{scen}: 영상 {len(vids)}, aug 음성 {n_aug} (움직임 부족으로 뺌 {n_aug_drop}), prop {n_prop}")
    return out, "; ".join(notes)


def wisa_items(root, a, motion):
    ann = os.path.join(root, "wisa80k", "data", "wisa-80k.json")
    vroot = os.path.join(root, "wisa80k_videos", "extracted")
    if not (os.path.isfile(ann) and os.path.isdir(vroot)):
        return None, f"없음: {ann} 또는 {vroot}"
    have = {}
    for dp, _, fn in os.walk(vroot):
        for f in fn:
            if f.endswith(".mp4"):
                have[f] = os.path.join(dp, f)
    data = json.load(open(ann))
    recs = data if isinstance(data, list) else list(data.values()) if isinstance(data, dict) else []
    out = []
    cats = set(a.wisa_reverse_cats.split(",")) if a.wisa_reverse_cats else set()
    for r in recs:
        if not isinstance(r, dict):
            continue
        name = os.path.basename(str(r.get("video_name") or r.get("path") or r.get("video") or ""))
        if name not in have:
            continue
        grp = "wisa:" + name; sp = split_of(grp, a.eval_frac)
        base = dict(video=have[name], source="wisa", split=sp, pc=None, group=grp, kind="pc", question=PC_QUESTION)
        out.append(dict(base, id=f"wisa/{name}/pc", label=1, aug="none"))
        cat = str(r.get("label", "")).lower()
        if cats and any(c in cat for c in cats) and aug_ok("reverse", motion.get(have[name]), a.motion_thr):
            out.append(dict(base, id=f"wisa/{name}/pc_reverse", label=0, aug="reverse"))
    return out, f"wisa 영상 {len(have)}, 항목 {len(out)}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="datasets/phyco")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="vp2,phyco,wisa")
    ap.add_argument("--eval_frac", type=float, default=0.1)
    ap.add_argument("--pc_pos", type=int, default=4); ap.add_argument("--pc_neg", type=int, default=2)
    ap.add_argument("--max_rules", type=int, default=6)
    ap.add_argument("--phyco_per_scen", type=int, default=2000, help="scenario 마다 영상 수 상한 (0 = 전부)")
    ap.add_argument("--wisa_reverse_cats", default="explosion,liquid motion,combustion,collision",
                    help="WISA label 중 시간 뒤집기가 물리 위반인 것 (melting↔solidification 처럼 뒤집어도 맞는 쌍은 넣지 않음)")
    ap.add_argument("--motion_thr", type=float, default=0.004, help="aug 음성의 최소 움직임 (이웃 frame 평균 절대 차, 0–1)")
    ap.add_argument("--max_missing_frac", type=float, default=0.01, help="vp2 csv 행 중 영상을 못 찾은 비율 상한 (넘으면 멈춤)")
    ap.add_argument("--allow_missing", action="store_true", help="없는 source·항목 0 개 source 를 건너뜀 (기본 = 멈춤)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    from utils_local.phyco.qwen_judge import check_out
    check_out(a.out, "out")
    conf = {k: getattr(a, k) for k in ("sources", "eval_frac", "pc_pos", "pc_neg", "max_rules", "phyco_per_scen", "wisa_reverse_cats",
                                       "motion_thr", "allow_missing", "max_missing_frac")}
    conf["data_root"] = os.path.abspath(a.data_root)
    os.makedirs(a.out, exist_ok=True)
    js, jl = os.path.join(a.out, "items.json"), os.path.join(a.out, "items.jsonl")
    if os.path.isfile(js) and os.path.isfile(jl) and not a.force:
        old = json.load(open(js))
        if old.get("conf") == conf:
            print(f"[judge_data] 이미 있음: {jl} ({old['n']} 항목; 새 data 를 넣으려면 --force)"); return 0
        raise SystemExit(f"[judge_data] {a.out} 에 다른 설정의 items 가 있음 ({old.get('conf')}); --force 또는 다른 --out")
    motion = MotionCache(os.path.join(a.out, "motion.jsonl"))
    fns = {"vp2": lambda: vp2_items(os.path.join(a.data_root, "videophy2_train"), a),
           "phyco": lambda: phyco_items(os.path.join(a.data_root, "phyco_kubric"), a, motion),
           "wisa": lambda: wisa_items(a.data_root, a, motion)}
    items, notes = [], {}
    for s in a.sources.split(","):
        got, note = fns[s]()
        notes[s] = note
        if not got:
            if not a.allow_missing:
                raise SystemExit(f"[judge_data] {s}: 항목 0 ({note}) — 받기·prep_data 를 먼저, 또는 --allow_missing")
            print(f"[judge_data] 건너뜀 {s}: {note}", flush=True); continue
        items += got
        print(f"[judge_data] {s}: {len(got)} 항목 ({note})", flush=True)
    if not items:
        raise SystemExit("[judge_data] 항목이 없음")
    ids = [x["id"] for x in items]
    if len(ids) != len(set(ids)):
        raise SystemExit("[judge_data] id 가 겹침")
    tmp = jl + ".tmp"
    with open(tmp, "w") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.replace(tmp, jl)
    summ = {}
    for x in items:
        k = f"{x['source']}/{x['kind']}/{x['split']}/{x['label']}"
        summ[k] = summ.get(k, 0) + 1
    with open(js + ".tmp", "w") as f:
        json.dump({"conf": conf, "n": len(items), "count": dict(sorted(summ.items())), "notes": notes}, f, indent=1, ensure_ascii=False)
    os.replace(js + ".tmp", js)
    print(f"[Done] judge_data -> {jl} ({len(items)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
