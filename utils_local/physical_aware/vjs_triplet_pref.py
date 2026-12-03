"""VJS triplet 선호 학습 (2026-11-24): 학습 prompt 고르기 · triplet DB · arm 비교 표. 모두 CPU.

  python -m utils_local.physical_aware.vjs_triplet_pref prompts --openvid datasets/openvid/OpenVid-1M.csv --n 100 \
      --exclude utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt --exclude examples/assets/physical_aware/videophy2/full.csv \
      --out <DB>/record/prompts.csv
  python -m utils_local.physical_aware.vjs_triplet_pref db --gen_dir <DB>/record/gen --vjs_dir <DB>/record/vjs --metrics <DB>/eval/umag/metrics.jsonl \
      --videophy <DB>/eval/videophy/videophy_per_video.csv --wan_ckpt <Wan> --vjepa <V-JEPA> --exclude <평가 prompt …> \
      --results_dir <DB>/results --eval_dir <DB>/eval --record_dir <DB>/record [--small_frac 0.5] [--rand_seed 0]
  python -m utils_local.physical_aware.vjs_triplet_pref table --arm base=<per_video.csv>,<vp2 per_video.csv>,<metrics.jsonl> --arm dpo_vjs=… \
      --ref base --out_dir <표 폴더>

prompts (학습 prompt; 평가 prompt 와 겹치지 않게, 미리 정함)
  출처 = OpenVid-1M caption (datasets/openvid/OpenVid-1M.csv, 이미 서버에 있음: 새 download 없음). camera motion 은 거르지 않음 (--camera "" 기본;
  static 만으로는 낙하·충돌 후보가 25 개가 안 됨, 2026-11-24 확인). clip 의 caption 에서
  물리 사건 (GROUPS 동사가 "is/are V-ing" 또는 3 인칭 "V-s" 꼴; fluid·fall/collide·deform/break·throw/push) 이 든 첫 문장을 고르고,
  앞머리 ("The video shows …", "In the video, …") 를 떼어 6–25 낱말이고 BAN 낱말 (풍경·문체·옷·말하기 등) 이 없으면 후보. 평가 prompt (--exclude: VideoPhy 344·VideoPhy-2 590) 와 같은 본문 (공백·대소문자 무시) 이거나 낱말 Jaccard ≥ --max_jaccard
  (기본 0.5) 이면 뺌. 같은 본문은 하나. group 마다 n/len(GROUPS) 개를 sha256(본문) 순으로 (결정적; 한 동사는 MAX_PER_VERB 개까지),
  모자란 group 은 남은 후보 (sha256 순) 로 채움. 출력 csv: id (t000…), prompt, group, verb, src_video.
db (chosen = prompt 안 정확 VJS 최고, rejected = 최저; 라벨은 VJS 만)
  pool = jepa_reward.gen 출력 (list.csv·latents·emb) + 정확 VJS (jepa_score.measure) + u_mag (b5_metrics) + VideoPhy SA·PC (검증용, 라벨 아님).
  짝 계산 = b12_pairs.build_pairs (margin_q 0·u_mag 거르기 없음 → 유한 VJS ≥ 2 이고 ΔVJS > 0 이면 모두 남김). 평가 prompt 와 같은 본문 prompt 는 뺌.
  small_margin 플래그: ΔVJS < --small_frac × (DB 짝 ΔVJS 중앙값). 학습에서 빼지 않음 (요약에 플래그 별 PC 일치율).
  무작위 대조 (dpo_random): 같은 짝 (같은 두 영상) 에서 chosen·rejected 를 동전 던지기 (Random(rand_seed), pair_id 순) 로 바꿈.
    (의도: 학습 영상 내용·ΔVJS 크기는 dpo_vjs 와 같게 두고 라벨만 무작위 → VJS 라벨의 효과만 분리. 4 개 중 두 영상을 새로 뽑는 판은 쓰지 않음.)
  출력: results/triplets.jsonl (prompt, chosen, rejected + 메타: VJS·u_mag·PC·SA 두 값, ΔVJS, small_margin), results/triplets.csv (= b12 짝 csv 꼴 + 메타;
    b12_pairs cache 입력), results/triplets_random.csv (뒤집힌 판), eval/db_summary.json (PC 일치율 등), eval/db_videos.csv (영상마다 VJS·u_mag·SA·PC).
  PC 일치: chosen 의 VideoPhy PC 원점수 > rejected 이면 일치, < 불일치, = 동점 (일치율 = 일치 / (일치 + 불일치)), 양측 이항 p (참고) 와
    prompt 안 순열 p (prompt 마다 4 영상의 PC 를 섞어 chosen·rejected 의 PC 비교; --n_perm) 를 같이 적음.
table (평가 표; 미리 정함)
  arm 마다: n, VideoPhy SA·PC 원점수 평균, ≥0.5 비율 (VideoREPA 표의 SA·PC), VideoPhy-2 SA·PC 평균 (1–5) 과 ≥4 비율, u_mag 평균 (b5_metrics, valid_frac ≥ 0.05).
  ref 와의 짝 차이 (같은 영상 이름 = 같은 prompt·seed): 평균, bootstrap 95% CI (2000 회, seed 0), 부호 검정 p (양측).
출력은 모두 tmp → rename. 같은 입력이면 같은 결과 (다시 돌려도 됨)."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re

import numpy as np

from utils_local.physical_aware.b11_pairs import stem
from utils_local.physical_aware.b12_pairs import (COLS as B12_COLS, MIN_VALID, build_pairs, check_pool_source, load_pool, norm_text, read_umag)

GROUPS = {   # 물리 사건 동사 (원형). 문장 안에 "is/are <V>ing" 또는 "<명사> <V>s" (3 인칭 현재) 꼴로 있어야 함 (명사 쓰임 "a splash of" 를 피함)
    "fluid": ["pour", "splash", "drip", "spill", "squirt", "spray", "melt", "overflow", "leak"],
    "fall_collide": ["drop", "fall", "bounce", "collide", "crash", "topple", "tumble", "knock", "hit", "slide", "sink", "smash"],
    "deform_break": ["break", "shatter", "crack", "crush", "squeeze", "tear", "slice", "cut", "fold", "knead", "chop", "mash"],
    "throw_push": ["throw", "toss", "kick", "push", "pull", "swing", "spin", "stir", "roll", "flip", "shake"],
}
BAN = re.compile(r"\b(style|frame|frames|relative|backdrop|atmosphere|scene|video|viewer|camera|suggest\w*|seem\w*|appear\w*|hills?|landscape|"
                 r"horizon|t-shirt|shirt|adding|touch|road|river|waves?|sky|clouds?|rain|snow|wind|music|song|text|logo|image|picture|"
                 r"wearing|dressed|smiling|talking|interview|tutorial|close-up|overall|background|foreground|buttons?|screen|ticker|news|"
                 r"hands\s+with|waterfall|cliff|dew|ocean|island|path|perspective|game|player|playfully|character|crowd|stadium|slides?|swings|shore|coastline|shoreline|rays|falls\s+themselves)\b", re.I)
MAX_PER_VERB = 8   # group 안 한 동사 최대 수 (pour 만 25 개가 되지 않게)


def _forms(v):
    """원형 → (3 인칭 -s 꼴, -ing 꼴)."""
    s = v + "es" if v.endswith(("sh", "ch", "ss", "x")) else (v[:-1] + "ies" if v.endswith("y") and v[-2] not in "aeiou" else v + "s")
    if v.endswith("e") and not v.endswith("ee"):
        g = v[:-1] + "ing"
    elif len(v) >= 3 and v[-1] not in "aeiouwxy" and v[-2] in "aeiou" and v[-3] not in "aeiou" and v not in ("press", "knead", "pull", "roll", "spill"):
        g = v + v[-1] + "ing"
    else:
        g = v + "ing"
    return s, g


VERB2GROUP = {}
EVENT_RX = []
for _g, _vs in GROUPS.items():
    for _v in _vs:
        _s, _ing = _forms(_v)
        VERB2GROUP[_v] = _g
        # "is/are [부사] V-ing" 어디서나, 또는 문장 첫머리 주어 (관사 + 낱말 0–3) 바로 뒤의 "V-s" (명사 "bread rolls"·"dew drops" 를 피함)
        EVENT_RX.append((_v, re.compile(rf"\b(is|are)\s+(\w+ly\s+)?{_ing}\b|^(the|a|an)\s+([\w'-]+,?\s+){{0,3}}(\w+ly\s+)?{_s}\b(?!,|\s+(are|were|have|had|is|was|of|and|themselves)\b)", re.I)))
LEAD = re.compile(r"^(in (this|the) video,?\s*|the video (shows|features|depicts|captures)\s*|this video (shows|features|depicts|captures)\s*|"
                  r"the scene (shows|features|depicts)\s*)", re.I)
WORD = re.compile(r"[a-z]+")


def _atomic_text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_csv(path, cols, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def _fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------- 평가 prompt (빼기)
def read_texts(path):
    """txt (한 줄 하나, # 무시) 또는 csv (caption·prompt 열) → 본문 목록."""
    if path.endswith(".csv"):
        rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
        col = "caption" if rows and "caption" in rows[0] else "prompt"
        return [r[col].strip() for r in rows if (r.get(col) or "").strip()]
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.strip().startswith("#")]


def words(s):
    return set(WORD.findall(str(s).lower()))


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


class Excluder:
    """평가 prompt 와 같은 본문 또는 낱말 Jaccard ≥ thr 이면 겹침."""

    def __init__(self, texts, thr=0.5):
        self.norm = {norm_text(t) for t in texts}
        self.ws = [words(t) for t in texts]
        self.thr = thr
        self.inv = {}
        for i, w in enumerate(self.ws):
            for x in w:
                self.inv.setdefault(x, []).append(i)

    def hit(self, text):
        if norm_text(text) in self.norm:
            return True
        w = words(text)
        cand = {i for x in w for i in self.inv.get(x, [])}
        return any(jaccard(w, self.ws[i]) >= self.thr for i in cand)


# ---------------------------------------------------------------- prompts
def pick_sentence(caption):
    """caption 에서 물리 사건 (EVENT_RX) 이 든 첫 문장 → (문장, 동사 원형, group) 또는 None. BAN 낱말 (풍경·문체·옷 등) 이 있으면 건너뜀."""
    for sent in re.split(r"(?<=[.!?])\s+", str(caption).strip()):
        s = LEAD.sub("", sent.strip()).strip()
        if not s or BAN.search(s):
            continue
        s = s[0].upper() + s[1:]
        ws = WORD.findall(s.lower())
        if not (6 <= len(ws) <= 25) or not s.isascii():
            continue
        for v, rx in EVENT_RX:
            if rx.search(s):
                if not s.endswith((".", "!", "?")):
                    s += "."
                return s, v, VERB2GROUP[v]
    return None


def select_prompts(rows, n, excl, camera=""):
    """rows = (video, caption, camera_motion) 반복자 → [{id, prompt, group, verb, src_video}] (group 마다 n/len(GROUPS) 개)."""
    if n % len(GROUPS):
        raise SystemExit(f"[triplet] --n {n} 은 group 수 {len(GROUPS)} 의 배수여야 함")
    per = n // len(GROUPS)
    cand = {g: {} for g in GROUPS}
    for video, cap, cam in rows:
        if camera and cam != camera:
            continue
        r = pick_sentence(cap)
        if r is None:
            continue
        s, verb, g = r
        k = norm_text(s)
        if k in cand[g] or excl.hit(s):
            continue
        cand[g][k] = {"prompt": s, "group": g, "verb": verb, "src_video": video}
    out, left, nv = [], [], {}
    for g in GROUPS:                                     # group 마다 per 개 (sha256 순, 한 동사는 MAX_PER_VERB 개까지)
        items = sorted(cand[g].values(), key=lambda d: hashlib.sha256(norm_text(d["prompt"]).encode()).hexdigest())
        take = []
        for d in items:
            if len(take) < per and nv.get(d["verb"], 0) < MAX_PER_VERB:
                nv[d["verb"]] = nv.get(d["verb"], 0) + 1; take.append(d)
            else:
                left.append(d)
        out += take
    left.sort(key=lambda d: hashlib.sha256(norm_text(d["prompt"]).encode()).hexdigest())
    for d in left:                                       # 모자란 group 이 있으면 남은 후보 (모든 group, sha256 순, 동사 상한) 로 채움
        if len(out) >= n:
            break
        if nv.get(d["verb"], 0) < MAX_PER_VERB:
            nv[d["verb"]] = nv.get(d["verb"], 0) + 1; out.append(d)
    if len(out) < n:
        raise SystemExit(f"[triplet] 후보 {len(out)} < {n}")
    seen = set()
    for i, d in enumerate(out):
        if norm_text(d["prompt"]) in seen:
            raise SystemExit("[triplet] 같은 본문이 두 group 에")
        seen.add(norm_text(d["prompt"]))
        d["id"] = f"t{i:03d}"
    return out


def openvid_rows(path):
    from utils_local.physical_aware.vjs_triplet_progress import bar
    pb = bar(os.path.getsize(path) >> 20, 0, "openvid rows", "MiB")

    def lines(f):                                          # 읽은 bytes 로 진행 막대 (csv 는 줄 단위로 읽음)
        acc = 0
        for line in f:
            acc += len(line.encode("utf-8"))
            if acc >= (1 << 20):
                pb.update(acc >> 20); acc &= (1 << 20) - 1
            yield line
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(lines(f)):
            yield r["video"], r["caption"], (r.get("camera motion") or "").strip()
    pb.close()


RULE_VERSION = "select_prompts_v1"   # GROUPS·BAN·EVENT_RX·MAX_PER_VERB 를 바꾸면 올림 (옛 prompts.csv 와 섞지 않게)


def prompt_ident(a):
    """prompts.csv 를 다시 쓸 수 있는 조건 (입력 내용·제외 목록·설정 지문)."""
    return {"source_sha256": _sha_full(a.openvid), "source_size": os.path.getsize(a.openvid), "rule": RULE_VERSION, "camera": a.camera,
            "max_jaccard": a.max_jaccard, "n": a.n, "exclude_sha": [hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] for p in a.exclude],
            "groups_def": hashlib.sha256(json.dumps([GROUPS, BAN.pattern, MAX_PER_VERB]).encode()).hexdigest()[:16]}


def cmd_prompts(a):
    ident = prompt_ident(a)
    sp = os.path.splitext(a.out)[0] + "_source.json"
    if os.path.exists(a.out):
        old = json.load(open(sp)).get("ident") if os.path.exists(sp) else None
        if old == ident:
            print(f"[triplet] prompts 이미 있음 (같은 입력·설정): {a.out}", flush=True); return 0
        raise SystemExit(f"[triplet] {a.out} 가 다른 입력·설정으로 만들어짐 (또는 지문 없음) → 섞지 않음 (다른 DB 폴더)")
    excl = Excluder([t for p in a.exclude for t in read_texts(p)], a.max_jaccard)
    sel = select_prompts(openvid_rows(a.openvid), a.n, excl, a.camera)
    src = {"source": os.path.relpath(a.openvid), "ident": ident, "exclude": [os.path.relpath(p) for p in a.exclude],
           "groups": {g: sum(d["group"] == g for d in sel) for g in GROUPS}}
    _atomic_text(sp, json.dumps(src, ensure_ascii=False, indent=1))
    _atomic_csv(a.out, ["id", "prompt", "group", "verb", "src_video"], sel)   # 지문 다음에 csv (csv 가 있으면 지문도 있음)
    print(f"[triplet] 학습 prompt {len(sel)} 개 ({src['groups']}) → {a.out}", flush=True)
    return 0


def _sha_full(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


def _sha_head(p, n=1 << 20):
    h = hashlib.sha256(str(os.path.getsize(p)).encode())
    with open(p, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- db
def read_vp(path):
    """videophy_eval 의 <bench>_per_video.csv → {stem: (sa, pc)} (유한 값만)."""
    out = {}
    if path and os.path.exists(path):
        for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
            out[stem(r["video"])] = (_f(r.get("sa")), _f(r.get("pc")))
    return out


def binom_two_sided(k, n):
    if n == 0:
        return None
    pmf = [math.comb(n, i) * 0.5 ** n for i in range(n + 1)]
    return float(min(1.0, sum(p for p in pmf if p <= pmf[k] * (1 + 1e-9))))


def agree_stats(pairs):
    """pairs = [(pc_c, pc_r)] → 일치·불일치·동점·일치율·이항 p."""
    ag = sum(1 for c, r in pairs if c is not None and r is not None and c > r)
    dg = sum(1 for c, r in pairs if c is not None and r is not None and c < r)
    tie = sum(1 for c, r in pairs if c is not None and r is not None and c == r)
    n = ag + dg
    tot = n + tie
    return {"agree": ag, "disagree": dg, "tie": tie, "n": tot, "rate_all": (ag / tot if tot else None), "rate": (ag / n if n else None),
            "binom_p": binom_two_sided(ag, n) if n else None}   # rate_all = 일치 / 전체 짝 (동점 포함), rate = 동점 뺀 일치율


def perm_p(groups, n_perm, seed=0):
    """groups = [(pc 목록, chosen index, rejected index)] → prompt 안에서 PC 를 섞은 일치 수 ≥ 관측 의 비율 (한쪽, +1 보정)."""
    def count(gs):
        return sum(1 for pcs, c, r in gs if pcs[c] > pcs[r]) - sum(1 for pcs, c, r in gs if pcs[c] < pcs[r])
    if not groups or n_perm <= 0:
        return None
    obs = count(groups)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        sh = []
        for pcs, c, r in groups:
            p = list(pcs); rng.shuffle(p); sh.append((p, c, r))
        ge += count(sh) >= obs
    return (ge + 1) / (n_perm + 1)


def make_db(videos, vp, eval_set, vjs_sign=1, small_frac=0.5, rand_seed=0, n_perm=2000):
    """→ (rows (짝 + 메타), rand_rows, summary, video_rows). videos = b12_pairs.load_pool 출력."""
    rows, b12s = build_pairs(videos, eval_set, vjs_sign, margin_q=0.0, umag_filter="none")
    kept = [r for r in rows if r["kept"]]
    if not kept:
        raise SystemExit("[triplet] 남은 짝이 없음")
    med = float(np.median([r["d_vjs"] for r in kept]))
    thr = small_frac * med
    byst = {v["stem"]: v for v in videos}
    for r in rows:
        if not r["kept"]:
            continue
        for k, s in (("c", r["w_stem"]), ("r", r["l_stem"])):
            sa, pc = vp.get(s, (None, None))
            r[f"sa_{k}"], r[f"pc_{k}"] = sa, pc
        r["small_margin"] = int(r["d_vjs"] < thr)
    rng = random.Random(rand_seed)
    rand_rows = []
    for r in sorted(kept, key=lambda x: x["pair_id"]):
        flip = rng.random() < 0.5
        q = dict(r)
        if flip:
            for a, b in (("w_stem", "l_stem"), ("vjs_w", "vjs_l"), ("u_w", "u_l"), ("w_latent", "l_latent"), ("sa_c", "sa_r"), ("pc_c", "pc_r")):
                q[a], q[b] = r[b], r[a]
            q["d_vjs"] = -r["d_vjs"]
            q["d_umag"] = (-r["d_umag"]) if r.get("d_umag") is not None else None
        q["flipped"] = int(flip)
        rand_rows.append(q)
    # 검증 (라벨 아님): PC·SA 일치
    def st(sub, key):
        return agree_stats([(r.get(f"{key}_c"), r.get(f"{key}_r")) for r in sub])
    groups, kept_pid = [], {(r["pool"], r["prompt_id"]) for r in kept}
    for (pool, pid), g in _groups(videos, eval_set).items():
        if (pool, pid) not in kept_pid:                  # 순열 검정은 DB 에 남은 짝의 prompt 만 (Codex r1)
            continue
        ok = sorted([v for v in g if v["vjs"] is not None], key=lambda v: (vjs_sign * v["vjs"], v["stem"]))
        pcs = [vp.get(v["stem"], (None, None))[1] for v in ok]
        if len(ok) >= 2 and all(p is not None for p in pcs):
            groups.append((pcs, len(ok) - 1, 0))
    summ = {
        "n_videos": len(videos), "n_prompts": b12s["n_prompts"], "n_pairs": len(kept), "reasons": b12s["reasons"],
        "n_videos_eval_overlap_dropped": b12s["n_videos_eval_overlap_dropped"], "vjs_sign": vjs_sign,
        "d_vjs_median": med, "small_frac": small_frac, "small_thr": thr, "n_small_margin": sum(r["small_margin"] for r in kept),
        "pc_agree_all": st(kept, "pc"), "pc_agree_not_small": st([r for r in kept if not r["small_margin"]], "pc"),
        "pc_agree_small": st([r for r in kept if r["small_margin"]], "pc"), "sa_agree_all": st(kept, "sa"),
        "pc_perm_p": perm_p(groups, n_perm), "n_perm": n_perm, "n_perm_groups": len(groups),
        "n_pc_missing": sum(1 for r in kept if r.get("pc_c") is None or r.get("pc_r") is None),
        "d_umag_mean": _mean([r.get("d_umag") for r in kept]), "abs_d_umag_mean": _mean([abs(r["d_umag"]) for r in kept if r.get("d_umag") is not None]),
        "rand_seed": rand_seed, "n_flipped": sum(q["flipped"] for q in rand_rows),
        "rand_vjs_consistent": sum(1 for q in rand_rows if q["d_vjs"] > 0),
    }
    vrows = [{"stem": v["stem"], "prompt_id": v["prompt_id"], "seed": v["seed"], "vjs": v["vjs"], "u_mag": v["u_mag"],
              "sa": vp.get(v["stem"], (None, None))[0], "pc": vp.get(v["stem"], (None, None))[1]} for v in videos]
    for r in kept:
        assert r["w_stem"] in byst and r["l_stem"] in byst
    return kept, rand_rows, summ, vrows


def _groups(videos, eval_set):
    g = {}
    for v in videos:
        if norm_text(v["prompt"]) not in eval_set:
            g.setdefault((v["pool"], v["prompt_id"]), []).append(v)
    return g


def _mean(xs):
    xs = [x for x in xs if x is not None and _fin(x)]
    return float(np.mean(xs)) if xs else None


def _fmt(x):
    return "" if x is None else (f"{x:.6g}" if isinstance(x, float) else x)


EXTRA = ["sa_c", "sa_r", "pc_c", "pc_r", "small_margin"]


def cmd_db(a):
    check_pool_source("tp", a.gen_dir, a.vjs_dir, a.wan_ckpt, a.vjepa)
    vids = load_pool("tp", a.gen_dir, a.vjs_dir, a.metrics, a.min_valid)
    if not vids:
        raise SystemExit("[triplet] pool 이 비었음")
    miss = [v["stem"] for v in vids if v["vjs"] is None]
    if miss and not a.allow_missing:
        raise SystemExit(f"[triplet] 정확 VJS 가 없는 영상 {len(miss)} 개 (예 {miss[:3]}) → VJS 단계를 먼저 끝내기")
    vp = read_vp(a.videophy)
    if a.need_pc:
        nv = [v["stem"] for v in vids if vp.get(v["stem"], (None, None))[1] is None]
        if nv:
            raise SystemExit(f"[triplet] VideoPhy PC 가 없는 영상 {len(nv)} 개 (예 {nv[:3]})")
    ev = set()
    for p in a.exclude:
        ev |= {norm_text(t) for t in read_texts(p)}
    nofile = [v["stem"] for v in vids if not (os.path.exists(v["latent"]) and os.path.exists(v["emb"]))]
    if nofile:
        raise SystemExit(f"[triplet] latent·emb 가 없는 영상 {len(nofile)} 개 (예 {nofile[:3]}) → gen 을 같은 명령으로 다시")
    kept, rand_rows, summ, vrows = make_db(vids, vp, ev, a.vjs_sign, a.small_frac, a.rand_seed, a.n_perm)
    if a.expect_pairs and summ["n_pairs"] != a.expect_pairs:
        raise SystemExit(f"[triplet] 짝 {summ['n_pairs']} ≠ 기대 {a.expect_pairs} (VJS 동점·평가 겹침: {summ['reasons']}) → 대체 규칙 없음, 멈춤")
    summ.update(gen_dir=a.gen_dir, vjs_dir=a.vjs_dir, metrics=a.metrics, videophy=a.videophy, wan_ckpt=a.wan_ckpt, vjepa=a.vjepa, min_valid=a.min_valid)
    cols = B12_COLS + EXTRA
    _atomic_csv(os.path.join(a.results_dir, "triplets.csv"), cols, [{k: _fmt(r.get(k)) for k in cols} for r in kept])
    _atomic_csv(os.path.join(a.results_dir, "triplets_random.csv"), cols + ["flipped"], [{k: _fmt(r.get(k)) for k in cols + ["flipped"]} for r in rand_rows])
    jl = "".join(json.dumps({"pair_id": r["pair_id"], "prompt_id": r["prompt_id"], "prompt": r["prompt"], "chosen": r["w_stem"], "rejected": r["l_stem"],
                             "chosen_latent": r["w_latent"], "rejected_latent": r["l_latent"], "emb": r["emb"],
                             "vjs_chosen": r["vjs_w"], "vjs_rejected": r["vjs_l"], "d_vjs": r["d_vjs"], "u_mag_chosen": r["u_w"], "u_mag_rejected": r["u_l"],
                             "pc_chosen": r.get("pc_c"), "pc_rejected": r.get("pc_r"), "sa_chosen": r.get("sa_c"), "sa_rejected": r.get("sa_r"),
                             "small_margin": r["small_margin"], "n_videos": r["n_videos"]}, ensure_ascii=False, allow_nan=False) + "\n" for r in kept)
    _atomic_text(os.path.join(a.results_dir, "triplets.jsonl"), jl)
    _atomic_csv(os.path.join(a.eval_dir, "db_videos.csv"), ["stem", "prompt_id", "seed", "vjs", "u_mag", "sa", "pc"],
                [{k: _fmt(v[k]) for k in v} for v in vrows])
    _atomic_text(os.path.join(a.eval_dir, "db_summary.json"), json.dumps(summ, ensure_ascii=False, indent=1, allow_nan=False))
    s = summ["pc_agree_all"]
    print(f"[triplet] DB 짝 {summ['n_pairs']} (prompt {summ['n_prompts']}, small_margin {summ['n_small_margin']}) | VJS chosen 의 PC 가 더 높음 "
          f"{s['agree']}/{s['n']} (동점 {s['tie']}) = {_p(s['rate_all'])} (동점 뺀 {_p(s['rate'])}), 이항 p {_p(s['binom_p'])}, prompt 안 순열 p {_p(summ['pc_perm_p'])}"
          f" → {a.results_dir}", flush=True)
    return 0


def _p(x):
    return "n/a" if x is None else f"{x:.3g}"


# ---------------------------------------------------------------- table
def read_metric(path, key="u_mag", min_valid=MIN_VALID):
    return read_umag(path, min_valid) if key == "u_mag" else {}


def boot_ci(d, n=2000, seed=0):
    if len(d) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def sign_p(d):
    pos = sum(1 for x in d if x > 0); neg = sum(1 for x in d if x < 0)
    return binom_two_sided(pos, pos + neg) if pos + neg else None


def arm_stats(vp1, vp2, um):
    sa = [v[0] for v in vp1.values() if v[0] is not None]; pc = [v[1] for v in vp1.values() if v[1] is not None]
    s2 = [v[0] for v in vp2.values() if v[0] is not None]; p2 = [v[1] for v in vp2.values() if v[1] is not None]
    rate = lambda xs, t: (float(np.mean([x >= t for x in xs])) if xs else None)
    return {"n_videophy": len(vp1), "SA_raw": _mean(sa), "PC_raw": _mean(pc), "SA": rate(sa, 0.5), "PC": rate(pc, 0.5),
            "n_videophy2": len(vp2), "VP2_SA": _mean(s2), "VP2_PC": _mean(p2), "VP2_SA_ge4": rate(s2, 4), "VP2_PC_ge4": rate(p2, 4),
            "n_umag": len(um), "u_mag": _mean(list(um.values()))}


def paired(ref, arm):
    ks = sorted(set(ref) & set(arm))
    d = [arm[k] - ref[k] for k in ks]
    lo, hi = boot_ci(d)
    return {"n": len(d), "mean_diff": _mean(d), "ci95": [lo, hi], "sign_p": sign_p(d), "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d)}


def cmd_table(a):
    arms = {}
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        p1, p2, m = (rest.split(",") + ["", ""])[:3]
        arms[name] = {"vp1": read_vp(p1), "vp2": read_vp(p2), "um": read_umag(m, a.min_valid), "files": [p1, p2, m]}
        if not arms[name]["vp1"]:
            raise SystemExit(f"[triplet] arm {name}: VideoPhy 점수 없음 ({p1})")
    if a.ref not in arms:
        raise SystemExit(f"[triplet] --ref {a.ref} 가 arm 에 없음")
    n0 = set(arms[a.ref]["vp1"])
    for k, v in arms.items():                            # 모든 arm 이 같은 영상 목록·유효 점수 (Codex r1)
        if a.expect_n and len(v["vp1"]) != a.expect_n:
            raise SystemExit(f"[triplet] arm {k}: VideoPhy 영상 {len(v['vp1'])} ≠ 기대 {a.expect_n}")
        if set(v["vp1"]) != n0:
            raise SystemExit(f"[triplet] arm {k} 의 VideoPhy 영상 목록이 ref 와 다름 ({len(v['vp1'])} vs {len(n0)})")
        if any(x is None for t in v["vp1"].values() for x in t):
            raise SystemExit(f"[triplet] arm {k}: VideoPhy SA·PC 가 빈 영상이 있음")
        if v["vp2"] and (set(v["vp2"]) != n0 or any(x is None for t in v["vp2"].values() for x in t)):
            raise SystemExit(f"[triplet] arm {k}: VideoPhy-2 목록·점수가 VideoPhy 와 다름")
        if a.expect_n and len(v["um"]) < a.expect_n:          # u_mag 결측은 멈추지 않고 수만 경고 (valid_frac < 0.05 인 정지 영상은 정책상 빠짐)
            print(f"[triplet] 경고: arm {k} 의 u_mag 유효 영상 {len(v['um'])} < {a.expect_n} (짝 비교는 공통 영상만)", flush=True)
        if a.need_vp2 and not v["vp2"]:
            raise SystemExit(f"[triplet] arm {k}: VideoPhy-2 결과 없음")
    res = {"ref": a.ref, "arms": {}, "vs_ref": {}}
    R = arms[a.ref]
    for k, v in arms.items():
        res["arms"][k] = arm_stats(v["vp1"], v["vp2"], v["um"])
        res["arms"][k]["files"] = v["files"]
        if k == a.ref:
            continue
        res["vs_ref"][k] = {
            "videophy_SA_raw": paired({s: x[0] for s, x in R["vp1"].items() if x[0] is not None}, {s: x[0] for s, x in v["vp1"].items() if x[0] is not None}),
            "videophy_PC_raw": paired({s: x[1] for s, x in R["vp1"].items() if x[1] is not None}, {s: x[1] for s, x in v["vp1"].items() if x[1] is not None}),
            "videophy2_SA": paired({s: x[0] for s, x in R["vp2"].items() if x[0] is not None}, {s: x[0] for s, x in v["vp2"].items() if x[0] is not None}),
            "videophy2_PC": paired({s: x[1] for s, x in R["vp2"].items() if x[1] is not None}, {s: x[1] for s, x in v["vp2"].items() if x[1] is not None}),
            "u_mag": paired(R["um"], v["um"])}
    os.makedirs(a.out_dir, exist_ok=True)
    _atomic_text(os.path.join(a.out_dir, "table.json"), json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False))
    cols = ["arm", "n_videophy", "SA", "PC", "SA_raw", "PC_raw", "n_videophy2", "VP2_SA", "VP2_PC", "VP2_SA_ge4", "VP2_PC_ge4", "n_umag", "u_mag",
            "dPC_raw", "dPC_raw_ci95", "dPC_sign_p", "dSA_raw", "dSA_raw_ci95", "dVP2_PC", "dVP2_SA", "du_mag"]
    rows = []
    for k, s in res["arms"].items():
        r = {"arm": k, **{c: _fmt(s.get(c)) for c in cols[1:13]}}
        vr = res["vs_ref"].get(k)
        if vr:
            ci = lambda d: "" if d["ci95"][0] is None else f"[{d['ci95'][0]:.4g}, {d['ci95'][1]:.4g}]"
            r.update(dPC_raw=_fmt(vr["videophy_PC_raw"]["mean_diff"]), dPC_raw_ci95=ci(vr["videophy_PC_raw"]), dPC_sign_p=_fmt(vr["videophy_PC_raw"]["sign_p"]),
                     dSA_raw=_fmt(vr["videophy_SA_raw"]["mean_diff"]), dSA_raw_ci95=ci(vr["videophy_SA_raw"]), dVP2_PC=_fmt(vr["videophy2_PC"]["mean_diff"]),
                     dVP2_SA=_fmt(vr["videophy2_SA"]["mean_diff"]), du_mag=_fmt(vr["u_mag"]["mean_diff"]))
        rows.append(r)
    _atomic_csv(os.path.join(a.out_dir, "table.csv"), cols, rows)
    md = ["| arm | SA (≥0.5) | PC (≥0.5) | SA raw | PC raw | VP2 SA | VP2 PC | u_mag | ΔPC raw vs ref [95% CI] (sign p) |", "|" + "---|" * 9]
    for r in rows:
        md.append(f"| {r['arm']} | {r['SA']} | {r['PC']} | {r['SA_raw']} | {r['PC_raw']} | {r['VP2_SA']} | {r['VP2_PC']} | {r['u_mag']} | "
                  f"{r.get('dPC_raw', '')} {r.get('dPC_raw_ci95', '')} ({r.get('dPC_sign_p', '')}) |")
    _atomic_text(os.path.join(a.out_dir, "table.md"), "\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prompts"); s.add_argument("--openvid", required=True); s.add_argument("--n", type=int, default=100)
    s.add_argument("--exclude", action="append", default=[]); s.add_argument("--max_jaccard", type=float, default=0.5)
    s.add_argument("--camera", default=""); s.add_argument("--out", required=True)
    s = sub.add_parser("db"); s.add_argument("--gen_dir", required=True); s.add_argument("--vjs_dir", required=True)
    s.add_argument("--metrics", required=True); s.add_argument("--videophy", default=""); s.add_argument("--need_pc", type=int, default=1)
    s.add_argument("--wan_ckpt", default=""); s.add_argument("--vjepa", default=""); s.add_argument("--exclude", action="append", default=[])
    s.add_argument("--vjs_sign", type=int, default=1, choices=[1, -1]); s.add_argument("--small_frac", type=float, default=0.5)
    s.add_argument("--rand_seed", type=int, default=0); s.add_argument("--n_perm", type=int, default=2000)
    s.add_argument("--min_valid", type=float, default=MIN_VALID); s.add_argument("--allow_missing", type=int, default=0)
    s.add_argument("--expect_pairs", type=int, default=0, help="> 0: 짝 수가 이 값이 아니면 멈춤")
    s.add_argument("--results_dir", required=True); s.add_argument("--eval_dir", required=True); s.add_argument("--record_dir", default="")
    s = sub.add_parser("table"); s.add_argument("--arm", action="append", required=True, help="name=<videophy per_video>,<videophy2 per_video>,<metrics.jsonl>")
    s.add_argument("--ref", default="base"); s.add_argument("--out_dir", required=True); s.add_argument("--min_valid", type=float, default=MIN_VALID)
    s.add_argument("--expect_n", type=int, default=0, help="> 0: arm 마다 VideoPhy 영상 수"); s.add_argument("--need_vp2", type=int, default=0)
    a = ap.parse_args(argv)
    return {"prompts": cmd_prompts, "db": cmd_db, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
