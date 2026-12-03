"""실영상 VJS triplet DB (Something-Something v2, 2026-11-25): caption (SSv2 template) 마다 실제 영상 K 개의 정확 VJS → (caption, pos = 최대, neg = 최소).

  python -m utils_local.physical_aware.vjs_triplet_real extract --chunks <조각 1> [<조각 2> …] --labels_dir datasets/ssv2/labels --out datasets/ssv2/videos
  python -m utils_local.physical_aware.vjs_triplet_real select --labels_dir datasets/ssv2/labels --videos datasets/ssv2/videos --n 100 --k 4 \
      --pool <DB>/record/pool --videos_out <DB>/results/videos
  python -m utils_local.physical_aware.vjs_triplet_real db --pool <DB>/record/pool --vjs_dir <DB>/record/vjs --metrics <DB>/eval/umag/metrics.jsonl \
      --videophy <DB>/eval/videophy/videophy_per_video.csv --results_dir <DB>/results --eval_dir <DB>/eval --expect_pairs 100

extract: SSv2 tar 를 1 GB 로 나눈 조각 (앞에서부터 연속) 을 이어 stream 으로 읽어, 끝까지 들어 있는 .webm 만 --out 에 풂 (마지막에 잘린 member 는 버림).
  이미 같은 크기로 있는 파일은 건너뜀 (이어 하기). 출력 index.csv (id, bytes).
select (미리 정함):
  template 후보 = labels.json 의 174 template 중 (Pretending·camera·Showing 은 빼고) 물리 행동 낱말 (PHYS_WORDS: push·pull·drop·pour·spill·tip·roll·fall·throw·squeeze·tear·bend·fold·…)
  이 든 것. 각 template 의 영상 = train.json·validation.json 에서 그 template 이고 --videos 에 풀린 것. 영상마다 길이 ≥ --min_frames (기본 49: DPO 학습 49 frame·VJS T16 4 fps (12 fps 원본 46 frame) 둘 다 들어감).
  template 은 (물리 낱말 수 내림차순, 영상 수 내림차순, 이름) 순으로 훑어, template 안 영상을 sha256(id) 순으로 보고 길이 ≥ --min_frames 인 앞 K 개
  (짧은 영상은 다음 영상으로 바꿈; K 개가 안 되면 그 template 을 건너뜀), --n 개를 채우면 멈춤. 후보 영상 = extract 의 index.csv (전체 20 조각을 푼 뒤 고름).
  caption = template 의 "[something]" 을 "something" 으로 바꾼 글 (짝의 caption). 영상마다 채운 label (SSv2 의 label) 은 메타·VideoPhy caption
  (VideoPhy PC 질문 "Does this video follow the physical laws?" 은 caption 을 쓰지 않음 → PC 비교는 caption 차이와 무관, SA 만 영상별 label 기준).
  영상 변환: webm (VP9, 240 px, 12 fps) → mp4 (libx264 crf 18, 같은 fps·크기, 홀수 폭·높이는 1 px 잘라 짝수로) → --videos_out/<id>.mp4 (VideoPhy·u_mag
  는 mp4 를 읽음). pool = list.csv (video = videos_out 상대 경로, prompt_id = template 번호, seed = template 안 순번, prompt = 채운 label, template, caption, ssv2_id)
  — jepa_reward.gen 의 list.csv 꼴 (measure·b5_metrics 가 그대로 읽음).
encode (DPO 입력, GPU): triplet 의 pos·neg 영상 → 앞 --T frame (49 = 4k+1, 원본 12 fps 그대로 ≈ 4 s) → 비율 유지 resize (bilinear antialias, H×W 안) +
  가운데 pad (−1 = 검정) → Wan2.2 VAE encode (mode) → (z − mean)/std (생성 latent 와 같은 공간) → <out_dir>/latents/<stem>.pt, caption (template 글) 의
  UMT5 emb → emb/<caption id>.pt, b12_pairs 짝 csv (pairs_vjs.csv, 무작위 라벨 판 pairs_random.csv; 동전 = Random(rand_seed), pair_id 순) → b12_pairs cache.
groups (그룹 상대 학습 입력, CPU): caption 마다 K 개 latent·VJS·emb → group cache (vjs_group_train 입력), --shuffle 1 = 그룹 안 VJS 무작위 (대조).
db: caption 마다 유한 VJS 가 ≥ 2 인 영상 중 최고 = pos, 최저 = neg (동점이면 stem 순). small_margin·PC 일치 (동점 포함 rate_all)·prompt 안 순열 p 는
  vjs_triplet_pref 와 같은 계산. 출력 results/triplets.jsonl (caption, pos, neg + 두 VJS·u_mag·PC·SA·원본 id·label), eval/db_summary.json, eval/db_videos.csv.
출력은 모두 tmp → rename. 같은 입력이면 같은 결과."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tarfile

import numpy as np

from utils_local.physical_aware.b11_pairs import read_vjs, stem
from utils_local.physical_aware.b12_pairs import MIN_VALID, read_umag
from utils_local.physical_aware.vjs_triplet_pref import _atomic_csv, _atomic_text, _fmt, _mean, agree_stats, perm_p, read_vp
from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH
from utils_local.physical_aware.vjs_triplet_progress import bar


def _load_merged(path):
    """json dict = 본 파일 + 지금 있는 모든 shard 조각 (다른 N 으로 끊긴 것까지; 조각이 나중 값)."""
    d = json.load(open(path)) if os.path.exists(path) else {}
    for q in SH.part_paths(path):
        try:
            d.update(json.load(open(q)))
        except (OSError, json.JSONDecodeError):
            pass                                               # 쓰다 끊긴 조각은 tmp → rename 이라 생기지 않지만, 있으면 무시 (그 항목은 다시 함)
    return d


def _merge_parts(path):
    """shard 조각을 본 파일로 합치고 조각을 지움 (worker 가 없을 때만 부름)."""
    parts = SH.part_paths(path)
    if not parts:
        return
    _atomic_text(path, json.dumps(_load_merged(path), indent=0))
    for q in parts:
        os.remove(q)

# DB 를 바꾸는 code 판 (record/cond.txt 의 code=): 고르기·변환·DB·인코딩 결과가 바뀌는 수정 때만 올림. 2026-11-27 의 tqdm·지문 저장 시점 수정은
#   결과가 같아 그대로 (= 그 전 파일 sha256 앞 16; 이미 만든 ssv2100x4·ssv210x4 DB 가 이어지게).
DB_LOGIC_VERSION = "de67064718ec6534"
PHYS_WORDS = ["push", "pull", "drop", "pour", "spill", "tip", "roll", "fall", "throw", "squeez", "tear", "bend", "fold", "stack", "slid", "lift",
              "collid", "hit", "spin", "poke", "twist", "fill", "overflow", "break", "crush", "bounc", "knock", "tilt", "drag", "toss", "stretch",
              "uncover", "pile", "plug", "sprinkl", "scoop", "deflect", "squash", "falls", "lifting",
              "fail", "lay", "bury", "buri", "dig", "balanc", "upside", "slant", "attach", "rotat", "spread", "turn", "put"]   # 2 차 (약한 물리 동사; 순위는 낱말 수로 뒤)
WORD = re.compile(r"[a-z]+")


NOT_PHYS = re.compile(r"pretend|camera|showing", re.I)   # 흉내·카메라 움직임·보여 주기 template 은 물리 사건이 아님


def n_phys(t):
    if NOT_PHYS.search(t):
        return 0
    ws = WORD.findall(t.lower())
    return sum(1 for w in ws if any(w.startswith(p) for p in PHYS_WORDS))


def caption_of(template):
    return re.sub(r"\[(something|some substance|number of)\]", lambda m: m.group(1), template).replace("[", "").replace("]", "")


# ---------------------------------------------------------------- extract
class _Cat(io.RawIOBase):
    """조각 파일들을 이어 읽는 stream."""

    def __init__(self, paths):
        self.paths, self.i, self.f = list(paths), 0, None

    def readable(self):
        return True

    def readinto(self, b):
        while self.i < len(self.paths):
            if self.f is None:
                self.f = open(self.paths[self.i], "rb")
            n = self.f.readinto(b)
            if n:
                return n
            self.f.close(); self.f = None; self.i += 1
        return 0


def cmd_extract(a):
    os.makedirs(a.out, exist_ok=True)
    idx = os.path.join(a.out, "index.csv")
    done = {}
    if os.path.exists(idx):
        done = {r["id"]: int(r["bytes"]) for r in csv.DictReader(open(idx, newline=""))}
    rows, n_new = {}, 0                                    # index = 이번 조각들에서 확인한 영상만 (옛 목록과 합치지 않음; Codex r7)
    pb = bar(sum(os.path.getsize(c) for c in a.chunks) // (1 << 20), 0, "extract", "MiB")
    acc = 0
    tf = tarfile.open(fileobj=io.BufferedReader(_Cat(a.chunks), 1 << 22), mode="r|*")
    try:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".webm")):
                continue
            acc += m.size + 512                                # tar 머리 포함 대략 → MiB 단위로 막대
            if acc >= (1 << 20):
                pb.update(acc >> 20); acc &= (1 << 20) - 1
            vid = os.path.basename(m.name)[:-5]
            out = os.path.join(a.out, f"{vid}.webm")
            try:
                data = tf.extractfile(m).read()
            except (tarfile.ReadError, EOFError, OSError):
                break                                      # 마지막 조각 끝에서 잘린 member
            if len(data) != m.size:
                break
            if done.get(vid) == m.size and os.path.exists(out) and os.path.getsize(out) == m.size and open(out, "rb").read() == data:
                rows[vid] = m.size
                continue                                       # 같은 내용 (크기만이 아니라 bytes 대조; Codex r6)
            with open(out + ".tmp", "wb") as f:
                f.write(data)
            os.replace(out + ".tmp", out)
            rows[vid] = m.size; n_new += 1
    except (tarfile.ReadError, EOFError):
        pass                                               # 잘린 끝
    pb.close()
    _atomic_csv(idx, ["id", "bytes"], [{"id": k, "bytes": v} for k, v in sorted(rows.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 0)])
    _atomic_text(os.path.join(a.out, "index_chunks.json"), json.dumps([[os.path.basename(c), os.path.getsize(c)] for c in a.chunks], indent=0))
    print(f"[real] 풀린 영상 {len(rows)} (새로 {n_new}) → {a.out}", flush=True)
    return 0


# ---------------------------------------------------------------- select
def read_labels(d):
    lab = json.load(open(os.path.join(d, "labels.json")))
    templates = sorted(lab.keys(), key=lambda t: int(lab[t]))
    vids = []
    for fn in ("train.json", "validation.json"):                 # 둘 다 있어야 함 (Codex r4)
        p = os.path.join(d, fn)
        if not os.path.exists(p):
            raise SystemExit(f"[real] {p} 없음")
        vids += [{"id": str(r["id"]), "label": r["label"], "template": r["template"]} for r in json.load(open(p))]
    return templates, vids


def norm_t(t):
    return " ".join(t.replace("[", "").replace("]", "").lower().split())


def choose(templates, vids, have, n, k, nframes=None, min_frames=0):
    """→ [(template 번호, template, [video dict …k])].
    template 순위 = (물리 낱말 수 내림차순, 쓸 수 있는 영상 수 내림차순, 이름). 순위대로 훑으며 template 안 영상을 sha256(id) 순으로 보고
    길이 ≥ min_frames 인 앞 k 개를 고름 (nframes: id → frame 수; 짧은 영상은 건너뛰고 다음 영상, k 개가 안 되면 그 template 을 건너뜀). n 개를 채우면 멈춤."""
    by = {}
    tn = {norm_t(t): i for i, t in enumerate(templates)}
    for v in vids:
        if v["id"] in have:
            i = tn.get(norm_t(v["template"]))
            if i is not None:
                by.setdefault(i, []).append(v)
    cand = [i for i, t in enumerate(templates) if n_phys(t) > 0 and len(by.get(i, [])) >= k]
    cand.sort(key=lambda i: (-n_phys(templates[i]), -len(by[i]), templates[i]))
    out = []
    for i in cand:
        take = []
        for v in sorted(by[i], key=lambda v: hashlib.sha256(v["id"].encode()).hexdigest()):
            if nframes is None or nframes(v["id"]) >= min_frames:
                take.append(v)
            if len(take) == k:
                break
        if len(take) == k:
            out.append((i, templates[i], take))
        if len(out) == n:
            break
    if len(out) < n:
        raise SystemExit(f"[real] 물리 행동 template 중 길이 ≥ {min_frames} 영상 ≥ {k} 인 것 {len(out)} < {n} (조각을 더 풀거나 --n·--k 를 줄이기)")
    return sorted(out)


def webm_to_mp4(src, dst):
    """webm → mp4 (libx264 crf 18, 같은 fps; 홀수 크기는 1 px 잘라 짝수). → frame 수."""
    import av
    with av.open(src) as c:
        s = c.streams.video[0]
        fps = s.average_rate or 12
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
    if not frames:
        raise SystemExit(f"[real] {src}: frame 없음")
    h, w = frames[0].shape[:2]; h2, w2 = h - h % 2, w - w % 2
    tmp = dst + ".tmp.mp4"
    with av.open(tmp, "w") as o:
        st = o.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = w2, h2, "yuv420p"; st.options = {"crf": "18"}
        for fr in frames:
            for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[:h2, :w2]), format="rgb24")):
                o.mux(p)
        for p in st.encode():
            o.mux(p)
    os.replace(tmp, dst)
    return len(frames)


def count_frames(path):
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        return s.frames or sum(1 for _ in c.decode(s))


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def cmd_select(a):
    templates, vids = read_labels(a.labels_dir)
    idx = os.path.join(a.videos, "index.csv")                    # extract 가 푼 목록만 (폴더의 다른 파일은 보지 않음; Codex r4)
    if not os.path.exists(idx):
        raise SystemExit(f"[real] {idx} 없음 (extract 먼저)")
    have = {r["id"] for r in csv.DictReader(open(idx, newline=""))}
    cache = {}

    def nf(i):
        if i not in cache:
            cache[i] = count_frames(os.path.join(a.videos, f"{i}.webm"))
        return cache[i]
    sel = choose(templates, vids, have, a.n, a.k, nf if a.min_frames > 0 else None, a.min_frames)
    os.makedirs(a.videos_out, exist_ok=True); os.makedirs(a.pool, exist_ok=True)
    cp = os.path.join(a.pool, "convert.json")                     # mp4 ← webm 지문 (원본이 바뀌면 다시 변환; Codex r4)
    conv = json.load(open(cp)) if os.path.exists(cp) else {}
    rows = []
    pb = bar(sum(len(vs) for _, _, vs in sel), 0, "convert", "video")
    for ti, t, vs in sel:
        for j, v in enumerate(vs):
            pb.update(1)
            src = os.path.join(a.videos, f"{v['id']}.webm"); dst = os.path.join(a.videos_out, f"{v['id']}.mp4")
            sh = _sha_file(src)
            if not (os.path.exists(dst) and conv.get(v["id"], {}).get("src") == sh and conv[v["id"]].get("dst") == _sha_file(dst)):
                if a.vjs_dir and os.path.isdir(a.vjs_dir):            # VJS 를 잰 뒤에는 어떤 영상도 다시 만들지 않음 (옛 점수가 붙을 수 있음; Codex r6·r7)
                    raise SystemExit(f"[real] {dst} 를 다시 변환해야 하는데 VJS ({a.vjs_dir}) 가 이미 있음 → VJS·VideoPhy·u_mag·enc 폴더를 치우고 다시")
                n = webm_to_mp4(src, dst)
                conv[v["id"]] = {"src": sh, "dst": _sha_file(dst), "frames": n}
                _atomic_text(cp, json.dumps(conv, indent=0))
            rows.append({"video": os.path.relpath(dst, a.pool), "prompt_id": f"s{ti:03d}", "seed": j, "prompt": v["label"], "template": t,
                         "caption": caption_of(t), "ssv2_id": v["id"], "frames": conv[v["id"]]["frames"]})
    pb.close()
    cols = ["video", "prompt_id", "seed", "prompt", "template", "caption", "ssv2_id", "frames"]
    _atomic_csv(os.path.join(a.pool, "list.csv"), cols, rows)
    _atomic_csv(os.path.join(a.pool, "captions.csv"), ["video", "caption"], [{"video": os.path.basename(r["video"]), "caption": r["prompt"]} for r in rows])
    _atomic_text(os.path.join(a.pool, "select.json"), json.dumps({"n": a.n, "k": a.k, "min_frames": a.min_frames, "n_templates_phys": sum(n_phys(t) > 0 for t in templates),
                                                                  "n_have": len(have), "index_sha": _sha_file(idx), "templates": [t for _, t, _ in sel]},
                                                                 ensure_ascii=False, indent=1))
    print(f"[real] caption {len(sel)} × 영상 {a.k} = {len(rows)} (풀린 영상 {len(have)} 기준) → {a.pool}/list.csv", flush=True)
    return 0


# ---------------------------------------------------------------- db
def cmd_db(a):
    rows = list(csv.DictReader(open(os.path.join(a.pool, "list.csv"), newline="")))
    vjs, um, vp = read_vjs(a.vjs_dir), read_umag(a.metrics, a.min_valid), read_vp(a.videophy)
    miss = [stem(r["video"]) for r in rows if stem(r["video"]) not in vjs]
    if miss:
        raise SystemExit(f"[real] 정확 VJS 가 없는 영상 {len(miss)} 개 (예 {miss[:3]})")
    if a.need_pc:
        nv = [stem(r["video"]) for r in rows if vp.get(stem(r["video"]), (None, None))[1] is None]
        if nv:
            raise SystemExit(f"[real] VideoPhy PC 가 없는 영상 {len(nv)} 개 (예 {nv[:3]})")
    g = {}
    for r in rows:
        s = stem(r["video"])
        g.setdefault(r["prompt_id"], []).append({**r, "stem": s, "vjs": vjs[s], "u_mag": um.get(s), "sa": vp.get(s, (None, None))[0],
                                                 "pc": vp.get(s, (None, None))[1]})
    pairs, groups = [], []
    for pid, vs in sorted(g.items()):
        vs = sorted(vs, key=lambda v: (a.vjs_sign * v["vjs"], v["stem"]))
        if len(vs) < 2 or not a.vjs_sign * (vs[-1]["vjs"] - vs[0]["vjs"]) > 0:
            continue
        hi, lo = vs[-1], vs[0]
        pairs.append({"pair_id": f"ssv2__{pid}", "caption": hi["caption"], "template": hi["template"], "pos": hi["stem"], "neg": lo["stem"],
                      "pos_label": hi["prompt"], "neg_label": lo["prompt"], "vjs_pos": hi["vjs"], "vjs_neg": lo["vjs"], "d_vjs": a.vjs_sign * (hi["vjs"] - lo["vjs"]),
                      "u_mag_pos": hi["u_mag"], "u_mag_neg": lo["u_mag"], "pc_pos": hi["pc"], "pc_neg": lo["pc"], "sa_pos": hi["sa"], "sa_neg": lo["sa"],
                      "n_videos": len(vs)})
        if all(v["pc"] is not None for v in vs):
            groups.append(([v["pc"] for v in vs], len(vs) - 1, 0))
    if a.expect_pairs and len(pairs) != a.expect_pairs:
        raise SystemExit(f"[real] 짝 {len(pairs)} ≠ 기대 {a.expect_pairs} (VJS 동점) → 멈춤")
    med = float(np.median([p["d_vjs"] for p in pairs])) if pairs else 0.0
    for p in pairs:
        p["small_margin"] = int(p["d_vjs"] < a.small_frac * med)
    st = lambda sub, k: agree_stats([(p[f"{k}_pos"], p[f"{k}_neg"]) for p in sub])
    summ = {"source": "Something-Something v2", "n_videos": len(rows), "n_captions": len(g), "n_pairs": len(pairs), "vjs_sign": a.vjs_sign,
            "d_vjs_median": med, "small_frac": a.small_frac, "n_small_margin": sum(p["small_margin"] for p in pairs),
            "pc_agree_all": st(pairs, "pc"), "pc_agree_not_small": st([p for p in pairs if not p["small_margin"]], "pc"),
            "sa_agree_all": st(pairs, "sa"), "pc_perm_p": perm_p(groups, a.n_perm), "n_perm": a.n_perm,
            "n_umag_missing": sum(1 for vs in g.values() for v in vs if v["u_mag"] is None),   # u_mag 결측 정책: 기록만 (valid_frac < 0.05 인 정지 영상 등), DB 는 VJS 만으로
            "abs_d_umag_mean": _mean([abs(p["u_mag_pos"] - p["u_mag_neg"]) for p in pairs if p["u_mag_pos"] is not None and p["u_mag_neg"] is not None]),
            "vjs_dir": a.vjs_dir, "metrics": a.metrics, "videophy": a.videophy}
    _atomic_text(os.path.join(a.results_dir, "triplets.jsonl"), "".join(json.dumps(p, ensure_ascii=False, allow_nan=False) + "\n" for p in pairs))
    cols = list(pairs[0].keys()) if pairs else ["pair_id"]
    _atomic_csv(os.path.join(a.results_dir, "triplets.csv"), cols, [{k: _fmt(p.get(k)) for k in cols} for p in pairs])
    _atomic_csv(os.path.join(a.eval_dir, "db_videos.csv"), ["stem", "prompt_id", "ssv2_id", "label", "vjs", "u_mag", "sa", "pc"],
                [{"stem": v["stem"], "prompt_id": v["prompt_id"], "ssv2_id": v["ssv2_id"], "label": v["prompt"], "vjs": _fmt(v["vjs"]), "u_mag": _fmt(v["u_mag"]),
                  "sa": _fmt(v["sa"]), "pc": _fmt(v["pc"])} for vs in g.values() for v in vs])
    _atomic_text(os.path.join(a.eval_dir, "db_summary.json"), json.dumps(summ, ensure_ascii=False, indent=1, allow_nan=False))
    s = summ["pc_agree_all"]
    print(f"[real] DB 짝 {len(pairs)} | VJS pos 의 PC 가 더 높음 {s['agree']}/{s['n']} (동점 {s['tie']}) = {s['rate_all']}, 순열 p {summ['pc_perm_p']}", flush=True)
    return 0


# ---------------------------------------------------------------- encode (DPO 입력: 실영상 → Wan latent)
def fit_pad(x, H, W):
    """x [3, T, h, w] (−1..1) → 비율 유지 resize (bilinear, antialias; H×W 안에 들어가게) + 가운데 pad (값 −1 = 검정) → [3, T, H, W]."""
    import torch.nn.functional as F
    _, T, h, w = x.shape
    s = min(H / h, W / w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    y = F.interpolate(x.permute(1, 0, 2, 3), size=(nh, nw), mode="bilinear", align_corners=False, antialias=True).permute(1, 0, 2, 3)
    top, left = (H - nh) // 2, (W - nw) // 2
    out = x.new_full((3, T, H, W), -1.0)
    out[:, :, top:top + nh, left:left + nw] = y.clamp(-1, 1)
    return out, {"scale": s, "resized": [nh, nw], "pad_top": top, "pad_left": left}


def read_rgb(path, T):
    import av
    import torch
    with av.open(path) as c:
        fr = [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]
    if len(fr) < T:
        raise SystemExit(f"[real] {path}: frame {len(fr)} < {T}")
    x = torch.from_numpy(np.stack(fr[:T])).float().permute(3, 0, 1, 2) / 127.5 - 1.0     # [3, T, h, w]
    return x


def pair_rows(triplets, lat_dir, emb_dir, rand_seed):
    """triplets.csv → (vjs 짝 행, 무작위 짝 행) in b12_pairs 짝 csv 꼴 (caption 하나 = emb 하나)."""
    import random as _r
    from utils_local.physical_aware.b12_pairs import COLS
    rows = []
    for t in sorted(triplets, key=lambda r: r["pair_id"]):
        pid = t["pair_id"].split("__", 1)[1]
        rows.append({"pair_id": t["pair_id"], "pool": "ssv2", "prompt_id": pid, "prompt": t["caption"], "w_stem": t["pos"], "l_stem": t["neg"],
                     "vjs_w": t["vjs_pos"], "vjs_l": t["vjs_neg"], "d_vjs": t["d_vjs"], "u_w": t.get("u_mag_pos", ""), "u_l": t.get("u_mag_neg", ""),
                     "d_umag": "", "n_videos": t["n_videos"], "kept": 1, "reason": "", "w_latent": os.path.join(lat_dir, f"{t['pos']}.pt"),
                     "l_latent": os.path.join(lat_dir, f"{t['neg']}.pt"), "emb": os.path.join(emb_dir, f"{pid}.pt")})
    rng = _r.Random(rand_seed); rnd = []
    for r in rows:
        q = dict(r); flip = rng.random() < 0.5
        if flip:
            q.update(w_stem=r["l_stem"], l_stem=r["w_stem"], vjs_w=r["vjs_l"], vjs_l=r["vjs_w"], u_w=r["u_l"], u_l=r["u_w"], w_latent=r["l_latent"],
                     l_latent=r["w_latent"], d_vjs=str(-float(r["d_vjs"])))
        q["flipped"] = int(flip); rnd.append(q)
    return rows, rnd, COLS


def _encode_parent(a, argv, stems, caps, lat, emb, mfp, mp):
    """--num_gpus N > 1: 조각 정리 → GPU N 장 worker (항목 k → GPU k % N) → 조각 합침. 뒤는 N = 1 경로가 (할 일 0 개로) 마무리."""
    _merge_parts(mfp); _merge_parts(mp)
    total = len(stems) + len(caps)
    done = lambda: sum(os.path.exists(os.path.join(lat, f"{x}.pt")) for x in stems) + sum(os.path.exists(os.path.join(emb, f"{k}.pt")) for k in caps)
    rc = MG.run_on_gpus("utils_local.physical_aware.vjs_triplet_real", argv, a.num_gpus, os.path.join(a.out_dir, "log"), done_fn=done, total=total,
                        desc=f"encode ×{a.num_gpus}gpu")
    _merge_parts(mfp); _merge_parts(mp)                      # 실패·신호여도 끝난 항목의 지문은 남김 (이어 하기)
    return rc


def cmd_encode(a, argv=None):
    import diffusers
    import torch
    from utils_local.jepa_reward import wan
    if a.T % 4 != 1:
        raise SystemExit("[real] --T 는 4k+1 (Wan2.2 VAE 시간 압축 4)")
    if a.batch_size < 1:
        raise SystemExit("[real] --batch_size 는 1 이상 (Codex 261127 r1)")
    trip = list(csv.DictReader(open(a.triplets, newline="")))
    if not trip:
        raise SystemExit("[real] triplets 가 비었음")
    pool = {stem(r["video"]): r for r in csv.DictReader(open(os.path.join(a.pool, "list.csv"), newline=""))}
    lat, emb = os.path.join(a.out_dir, "latents"), os.path.join(a.out_dir, "emb")
    os.makedirs(lat, exist_ok=True); os.makedirs(emb, exist_ok=True)
    conf = {"ckpt_fp": wan.ckpt_fp(a.ckpt, ["vae", "text_encoder", "tokenizer"]), "H": a.H, "W": a.W, "T": a.T, "frames": "first T (원본 fps 그대로)",
            "resize": "keep-aspect bilinear antialias + center pad -1", "norm": "(z-mean)/std (Wan pipeline latent 공간)"}
    cp = os.path.join(a.out_dir, "encode_conf.json")
    if os.path.exists(cp) and json.load(open(cp)) != conf:
        raise SystemExit(f"[real] {cp} 의 조건이 다름 → 섞지 않음 (다른 --out_dir)")
    _atomic_text(cp, json.dumps(conf, ensure_ascii=False, indent=1))
    pids = {t["pair_id"].split("__", 1)[1] for t in trip}
    stems = sorted(s_ for s_, r in pool.items() if r["prompt_id"] in pids)       # 그룹 학습 (K 개 모두) 을 위해 caption 의 영상 전부
    caps = {t["pair_id"].split("__", 1)[1]: t["caption"] for t in trip}
    mfp = os.path.join(a.out_dir, "inputs.json")                 # 항목별 입력 지문 (영상 내용·caption 글): 바뀌면 다시 인코딩 (Codex r5)
    mp = os.path.join(a.out_dir, "resize_meta.json")
    if a.num_gpus > 1 and a.num_shards == 1:                     # 부모: worker N 개 → 합침 → 아래 N = 1 경로로 마무리
        rc = _encode_parent(a, list(argv or []), stems, caps, lat, emb, mfp, mp)
        if rc:
            return rc
    sid, nsh = a.shard_id, a.num_shards
    if nsh == 1:                                                 # N = 1 (또는 부모의 마무리): 남은 조각을 먼저 합침 (옛 조각이 새 지문을 가리지 않게; Codex multigpu r1)
        _merge_parts(mfp); _merge_parts(mp)
    old_in = _load_merged(mfp)                                   # 본 파일 + 조각 (어떤 N 으로 끊겼어도)
    cur_in = {f"v:{s_}": _sha_file(os.path.join(a.pool, pool[s_]["video"])) for s_ in stems}
    cur_in.update({f"c:{k}": hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in caps.items()})
    todo = [s_ for s_ in stems if not os.path.exists(os.path.join(lat, f"{s_}.pt")) or old_in.get(f"v:{s_}") != cur_in[f"v:{s_}"]]
    todo_e = [k for k in caps if not os.path.exists(os.path.join(emb, f"{k}.pt")) or old_in.get(f"c:{k}") != cur_in[f"c:{k}"]]
    if nsh > 1:                                                  # worker: 전체 목록 자리 k % N 의 항목만 (N 과 무관하게 같은 항목 → 같은 결과)
        mine_v, mine_c = set(SH.shard_items(stems, sid, nsh)), set(SH.shard_items(sorted(caps), sid, nsh))
        todo = [x for x in todo if x in mine_v]; todo_e = [k for k in todo_e if k in mine_c]
    mfp_w, mp_w = SH.part_path(mfp, sid, nsh), SH.part_path(mp, sid, nsh)   # N = 1 이면 본 파일
    print(f"[real] encode 영상 {len(stems) - len(todo)} done, {len(todo)} to do; caption emb {len(todo_e)} to do → {a.out_dir}"
          + (f" (shard {sid}/{nsh})" if nsh > 1 else ""), flush=True)
    dev = torch.device(a.device)
    part_in = json.load(open(mfp_w)) if (nsh > 1 and os.path.exists(mfp_w)) else {}
    if todo:
        vae = diffusers.AutoencoderKLWan.from_pretrained(a.ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(dev).eval()
        mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
        meta = (json.load(open(mp_w)) if os.path.exists(mp_w) else {}) if nsh > 1 else (json.load(open(mp)) if os.path.exists(mp) else {})
        tset = set(todo)
        done_in = part_in if nsh > 1 else {k: v for k, v in old_in.items() if not (k.startswith("v:") and k[2:] in tset)}   # 이번에 다시 할 영상의 옛 지문은 뺌
        pb = bar(len(todo), 0, "encode", "video")
        for i in range(0, len(todo), a.batch_size):
            ch = todo[i:i + a.batch_size]
            xs = []
            for s_ in ch:
                x, m = fit_pad(read_rgb(os.path.join(a.pool, pool[s_]["video"]), a.T), a.H, a.W); xs.append(x); meta[s_] = m
            with torch.no_grad():
                z = vae.encode(torch.stack(xs).to(dev)).latent_dist.mode()
                z = (z - mean) / std
            for k, s_ in enumerate(ch):
                if not torch.isfinite(z[k]).all():
                    raise SystemExit(f"[real] {s_}: latent 가 유한하지 않음")
                q = os.path.join(lat, f"{s_}.pt"); torch.save(z[k].to(torch.bfloat16).cpu(), q + ".tmp"); os.replace(q + ".tmp", q)
                done_in[f"v:{s_}"] = cur_in[f"v:{s_}"]
            _atomic_text(mp_w, json.dumps(meta, indent=0))        # resize 메타 먼저, 그 다음 완료 지문 (Codex 261127 r2); worker 는 자기 조각
            _atomic_text(mfp_w, json.dumps(done_in, indent=0))     # batch 마다 지문 (끊겨도 끝난 영상은 다시 인코딩하지 않음)
            pb.update(len(ch))
        pb.close()
        del vae; torch.cuda.empty_cache()
        if nsh > 1:
            part_in = done_in
        else:
            old_in = done_in
    if todo_e:
        from transformers import AutoTokenizer, UMT5EncoderModel
        tok = AutoTokenizer.from_pretrained(a.ckpt, subfolder="tokenizer", local_files_only=True)
        te = UMT5EncoderModel.from_pretrained(a.ckpt, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
        pipe = diffusers.WanPipeline(tokenizer=tok, text_encoder=te, transformer=None, vae=None,
                                     scheduler=diffusers.UniPCMultistepScheduler.from_pretrained(a.ckpt, subfolder="scheduler", local_files_only=True))
        done_in = part_in if nsh > 1 else dict(old_in)
        pb = bar(len(todo_e), 0, "caption emb", "caption")
        for i in range(0, len(todo_e), a.batch_size):           # caption 을 batch 로 (UMT5; 512 token pad 라 batch 와 결과 무관)
            ks = todo_e[i:i + a.batch_size]
            with torch.no_grad():
                e, _ = pipe.encode_prompt([caps[k] for k in ks], do_classifier_free_guidance=False, max_sequence_length=512, device=dev)
            for j, k in enumerate(ks):
                q = os.path.join(emb, f"{k}.pt"); torch.save(e[j].to(torch.bfloat16).cpu(), q + ".tmp"); os.replace(q + ".tmp", q)
                done_in[f"c:{k}"] = cur_in[f"c:{k}"]
            _atomic_text(mfp_w, json.dumps(done_in, indent=0))
            pb.update(len(ks))
        pb.close()
    if nsh > 1:                                                  # worker 는 자기 조각까지만 (합침·짝 csv 는 부모)
        return 0
    _atomic_text(mfp, json.dumps(cur_in, indent=0))
    _atomic_csv(os.path.join(a.out_dir, "prompts.csv"), ["id", "prompt"], [{"id": k, "prompt": caps[k]} for k in sorted(caps)])   # GRPO 학습 prompt (같은 caption 100)
    rows, rnd, cols = pair_rows(trip, lat, emb, a.rand_seed)
    _atomic_csv(os.path.join(a.out_dir, "pairs_vjs.csv"), cols, rows)
    _atomic_csv(os.path.join(a.out_dir, "pairs_random.csv"), cols + ["flipped"], rnd)
    print(f"[real] 짝 csv {len(rows)} (무작위 판 뒤집힘 {sum(r['flipped'] for r in rnd)}) → {a.out_dir}", flush=True)
    return 0


def cmd_groups(a, argv=None):
    """group cache: caption 마다 {"x": [K, …] latent, "vjs": [K], "prompt_embeds", "stems"} → <out>/<id>.pt + manifest. --shuffle = 그룹 안 VJS 무작위 순서 (대조)."""
    import random as _r
    import torch
    rows = list(csv.DictReader(open(os.path.join(a.pool, "list.csv"), newline="")))
    vjs = read_vjs(a.vjs_dir)
    trip = list(csv.DictReader(open(a.triplets, newline="")))
    pids = sorted(t["pair_id"].split("__", 1)[1] for t in trip)
    by = {}
    for r in rows:
        if r["prompt_id"] in pids:
            by.setdefault(r["prompt_id"], []).append(stem(r["video"]))
    os.makedirs(a.out, exist_ok=True)
    rng = _r.Random(a.rand_seed)
    if a.num_gpus > 1 and a.num_shards == 1:                     # 부모: worker N 개가 그룹 파일 → 아래 (할 일 0) 가 manifest
        rc = MG.run_on_gpus("utils_local.physical_aware.vjs_triplet_real", list(argv or []), a.num_gpus, os.path.join(a.out, "log"),
                            desc=f"group cache ×{a.num_gpus}gpu")
        if rc:
            return rc
    mine = set(SH.shard_items(pids, a.shard_id, a.num_shards))   # worker: 자리 k % N 의 caption 만 (N = 1 이면 전부)
    man, src = [], {}
    pb = bar(len(mine), 0, "group cache", "caption")
    for pid in pids:
        st = sorted(by[pid])
        v = [vjs[x] for x in st]
        if a.shuffle:                                          # 모든 caption 에서 같은 순서로 섞음 → N·shard 와 무관 (Codex multigpu r1)
            v = list(v); rng.shuffle(v)
        if pid not in mine:
            continue
        pb.update(1)
        files = [os.path.join(a.enc_dir, "latents", f"{x}.pt") for x in st] + [os.path.join(a.enc_dir, "emb", f"{pid}.pt")]
        fp = hashlib.sha256(json.dumps([v, [_sha_file(f) for f in files]]).encode()).hexdigest()[:16]
        gid = f"ssv2__{pid}"; out = os.path.join(a.out, f"{gid}.pt")
        prev = torch.load(out, map_location="cpu", weights_only=False).get("fp") if os.path.exists(out) else None
        if prev != fp:                                         # 파일 안의 입력 지문으로 판단 (manifest 와 어긋나도 안전; Codex r6)
            x = torch.stack([torch.load(f, map_location="cpu", weights_only=False) for f in files[:-1]])
            e = torch.load(files[-1], map_location="cpu", weights_only=False)
            torch.save({"x": x, "vjs": v, "prompt_embeds": e, "stems": st, "shuffled": bool(a.shuffle), "fp": fp}, out + ".tmp"); os.replace(out + ".tmp", out)
        man.append(gid); src[gid] = fp
    pb.close()
    if a.num_shards > 1:                                         # worker 는 그룹 파일까지 (manifest 는 부모가 전부 확인 뒤)
        return 0
    _atomic_text(os.path.join(a.out, "manifest.json"), json.dumps({"groups": man, "src": src, "shuffle": bool(a.shuffle), "rand_seed": a.rand_seed}, indent=1))
    print(f"[real] group cache {len(man)} (shuffle {bool(a.shuffle)}) → {a.out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extract"); s.add_argument("--chunks", nargs="+", required=True); s.add_argument("--out", required=True)
    s.add_argument("--labels_dir", default="")
    s = sub.add_parser("select"); s.add_argument("--labels_dir", required=True); s.add_argument("--videos", required=True)
    s.add_argument("--n", type=int, default=100); s.add_argument("--k", type=int, default=4); s.add_argument("--min_frames", type=int, default=49)
    s.add_argument("--pool", required=True); s.add_argument("--videos_out", required=True); s.add_argument("--vjs_dir", default="")
    s = sub.add_parser("db"); s.add_argument("--pool", required=True); s.add_argument("--vjs_dir", required=True); s.add_argument("--metrics", required=True)
    s.add_argument("--videophy", default=""); s.add_argument("--need_pc", type=int, default=1); s.add_argument("--vjs_sign", type=int, default=1, choices=[1, -1])
    s.add_argument("--small_frac", type=float, default=0.5); s.add_argument("--n_perm", type=int, default=2000); s.add_argument("--min_valid", type=float, default=MIN_VALID)
    s.add_argument("--expect_pairs", type=int, default=0)
    s.add_argument("--results_dir", required=True); s.add_argument("--eval_dir", required=True)
    s = sub.add_parser("encode"); s.add_argument("--ckpt", required=True); s.add_argument("--triplets", required=True); s.add_argument("--pool", required=True)
    s.add_argument("--out_dir", required=True); s.add_argument("--H", type=int, default=480); s.add_argument("--W", type=int, default=832)
    s.add_argument("--T", type=int, default=49); s.add_argument("--batch_size", type=int, default=1); s.add_argument("--rand_seed", type=int, default=0)
    s.add_argument("--device", default="cuda")
    MG.add_args(s); SH.add_shard_args(s)
    s = sub.add_parser("groups"); s.add_argument("--pool", required=True); s.add_argument("--vjs_dir", required=True); s.add_argument("--triplets", required=True)
    s.add_argument("--enc_dir", required=True); s.add_argument("--out", required=True); s.add_argument("--shuffle", type=int, default=0)
    s.add_argument("--rand_seed", type=int, default=0)
    MG.add_args(s); SH.add_shard_args(s)
    a = ap.parse_args(argv)
    if a.cmd in ("encode", "groups"):
        SH.check_shard(a.shard_id, a.num_shards)
        if a.cmd == "encode":
            MG.check_num_gpus(a.num_gpus)                      # 보이는 GPU 보다 많으면 exit 2
        elif a.num_gpus < 1:
            raise SystemExit(2)
        return {"encode": cmd_encode, "groups": cmd_groups}[a.cmd](a, list(sys.argv[1:] if argv is None else argv))
    return {"extract": cmd_extract, "select": cmd_select, "db": cmd_db}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
