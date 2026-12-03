"""B12: VJS-DPO 선호 짝 만들기 (CPU). 같은 prompt 로 만든 생성 영상 (seed 만 다름) 가운데 Full VJS 최고 = winner, 최저 = loser.

  python -m utils_local.physical_aware.b12_pairs extra  --src videophy.txt --n 8 --exclude <eval prompts> [--eval_limit 8] --exclude_csv <B11 prompts.csv> \
      --out record/pool/extra/prompts.csv
  python -m utils_local.physical_aware.b12_pairs build  --pool b11=<gen_dir>,<vjs_dir>,<metrics.jsonl> [--pool extra=…] \
      --eval_prompts videophy.txt --eval_limit 8 --vjs_sign 1 --margin_q 0.5 --umag_filter median --out_csv record/pairs/pairs.csv --out_json eval/B12_dpo_pairs.json
  python -m utils_local.physical_aware.b12_pairs cache  --pairs record/pairs/pairs.csv --out record/pairs/cache

정의 (미리 정함, run_B12.sh 머리말과 같음)
  pool = 생성 폴더 (jepa_reward.gen 출력: list.csv · latents/<stem>.pt · emb/<pid>.pt) + 정확 VJS (jepa_score.measure scores.jsonl) + u_mag (b5_metrics jsonl).
  평가 prompt 와 본문이 같은 (공백·대소문자 무시) prompt 는 학습 짝에서 뺌 (누설 방지; 평가 = --eval_prompts 의 앞 --eval_limit 개, gen.read_prompts 와 같은 순서).
  후보 = prompt 마다 VJS 가 유한한 영상 ≥ 2: winner = argmax vjs_sign·VJS, loser = argmin (동점이면 stem 순).
  margin: 후보의 ΔVJS (= vjs_sign·(VJS_w − VJS_l)) ≥ thr_m, thr_m = pool 안 모든 같은-prompt 짝 |ΔVJS| 의 --margin_q 분위수 (0 = 0 보다 크기만), 그리고 ΔVJS > 0.
  u_mag (--umag_filter median): |Δu_mag| ≤ pool 안 모든 같은-prompt 짝 |Δu_mag| 의 중앙값 (u_mag 없는 후보는 뺌; none = 거르지 않음).
    u_mag 는 b9_table·b5_compare 와 같은 gate: id 마다 최신 행의 valid_frac 이 유한하고 ≥ --min_valid (기본 0.05) 일 때만 측정값 (아니면 없음; Codex r2).
  latent = 생성 때 pipeline 의 마지막 latent (VAE 정규화 공간 = transformer 공간; mp4 는 이것을 decode 한 것) → VAE 를 다시 거치지 않음.
  pool 지문 (Codex r3; --wan_ckpt·--vjepa 를 주면): <gen_dir>/gen_conf.json 의 ckpt_fp = 지금 Wan 의 wan.ckpt_fp (gen.gen_conf 와 같은 하위 폴더) 이고
    LoRA 없음, <vjs_dir>/source.json 의 model_fingerprint = 지금 V-JEPA 의 measure.model_fingerprint 이어야 pool 을 받음 (아니면 멈춤).
출력은 모두 tmp → rename. 같은 입력이면 같은 결과 (resume: cache 는 내용 지문이 같은 짝 파일을 건너뜀)."""
import argparse
import csv
import hashlib
import json
import os
import re

import numpy as np
import torch

from utils_local.physical_aware.b11_pairs import read_list, read_vjs, stem

NAME_RE = re.compile(r"^[A-Za-z0-9]+$")            # pool 이름 (경로 문자·_ 없음 → pair_id = <pool>__<prompt_id> 가 겹치지 않음)
PID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
COLS = ["pair_id", "pool", "prompt_id", "prompt", "w_stem", "l_stem", "vjs_w", "vjs_l", "d_vjs", "u_w", "u_l", "d_umag", "n_videos", "kept", "reason",
        "w_latent", "l_latent", "emb"]


def norm_text(s):
    return " ".join(str(s).lower().split())


def _atomic_text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def _atomic_csv(path, cols, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    os.replace(path + ".tmp", path)


def eval_texts(path, limit):
    """평가 prompt 본문 집합 (gen.read_prompts 와 같은 읽기·순서, 앞 limit 개; 0 = 전부)."""
    from utils_local.jepa_reward.gen import read_prompts
    ps = read_prompts(path)
    if limit and limit > 0:
        ps = ps[:limit]
    return {norm_text(p) for _, p in ps}


# ---------------------------------------------------------------- extra prompt
def cmd_extra(a):
    excl = eval_texts(a.exclude, a.eval_limit) if a.exclude else set()
    for p in a.exclude_csv or []:
        if p and os.path.exists(p):
            excl |= {norm_text(r["prompt"]) for r in csv.DictReader(open(p, newline=""))}
    if a.src.endswith(".csv"):                                   # 예: VideoPhy-2 videophy2.csv (caption 열)
        rows = list(csv.DictReader(open(a.src, newline="")))
        col = "prompt" if rows and "prompt" in rows[0] else "caption"
        lines = [r[col].strip() for r in rows if (r.get(col) or "").strip()]
    else:
        lines = [l.strip() for l in open(a.src) if l.strip() and not l.strip().startswith("#")]
    seen, uniq = set(), []                                       # 같은 본문은 한 번 (prompt_id 하나 = 본문 하나)
    for l in lines:
        if norm_text(l) not in seen:
            seen.add(norm_text(l)); uniq.append(l)
    lines = uniq
    cand = [(i, l) for i, l in enumerate(lines) if norm_text(l) not in excl]
    if a.n > len(cand):
        raise SystemExit(f"[b12] extra: 남은 prompt {len(cand)} < 요청 {a.n} (--src 를 바꾸기)")
    idx = sorted({int(round(k * len(cand) / a.n)) % len(cand) for k in range(a.n)})
    sel = [cand[k] for k in idx]
    _atomic_csv(a.out, ["id", "prompt", "src_index"], [{"id": f"x{i:03d}", "prompt": l, "src_index": i} for i, l in sel])
    print(f"[b12] extra prompt {len(sel)} 개 (평가·기존 pool {len(excl)} 개 제외) → {a.out}", flush=True)


# ---------------------------------------------------------------- 짝
MIN_VALID = 0.05                                     # b9_table·b5_compare --min_valid 기본값


def _fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def read_umag(path, min_valid=MIN_VALID):
    """b5_metrics jsonl → {stem: u_mag}: id 마다 최신 행 (b5_metrics.read_done 과 같음) 의 u_mag 가 유한하고 valid_frac 이 유한·≥ min_valid 일 때만."""
    last = {}
    if not path or not os.path.exists(path):
        return {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and r.get("id") is not None:
            last[stem(r["id"])] = r
    return {k: float(r["u_mag"]) for k, r in last.items()
            if _fin(r.get("u_mag")) and _fin(r.get("valid_frac")) and r["valid_frac"] >= min_valid}


GEN_SUBS = ["transformer", "vae", "text_encoder", "tokenizer", "scheduler"]      # jepa_reward.gen.gen_conf 의 ckpt_fp 와 같음


def check_pool_source(name, gen_dir, vjs_dir, wan_ckpt="", vjepa=""):
    """pool 의 latent·VJS 가 지금 Wan·V-JEPA 로 만든 것인지 (같은 경로에서 바뀐 가중치와 섞지 않게). 다르거나 지문 파일이 없으면 SystemExit."""
    if wan_ckpt:
        from utils_local.jepa_reward import wan
        gp = os.path.join(gen_dir, "gen_conf.json")
        g = json.load(open(gp)) if os.path.exists(gp) else None
        if not g or g.get("legacy_adopted"):
            raise SystemExit(f"[b12] pool {name}: {gp} 가 없거나 옛 폴더 → 생성 model 을 확인할 수 없음")
        if g.get("lora_sha") is not None:
            raise SystemExit(f"[b12] pool {name}: LoRA 로 만든 영상 ({g.get('lora_sha')}) → 원 모델 pool 이 아님")
        cur = wan.ckpt_fp(wan_ckpt, GEN_SUBS)
        if g.get("ckpt_fp") != cur:
            raise SystemExit(f"[b12] pool {name}: 생성 Wan 지문 {g.get('ckpt_fp')} ≠ 지금 {cur} ({wan_ckpt})")
    if vjepa:
        from utils_local.jepa_score.measure import model_fingerprint
        sp = os.path.join(vjs_dir, "source.json")
        src = json.load(open(sp)) if os.path.exists(sp) else None
        if not src:
            raise SystemExit(f"[b12] pool {name}: {sp} 가 없음 → VJS 측정 model 을 확인할 수 없음")
        cur = model_fingerprint(vjepa)
        if src.get("model_fingerprint") != cur:
            raise SystemExit(f"[b12] pool {name}: VJS V-JEPA 지문이 지금 {vjepa} 와 다름")


def load_pool(name, gen_dir, vjs_dir, metrics, min_valid=MIN_VALID):
    if not NAME_RE.match(name):
        raise SystemExit(f"[b12] pool 이름 {name!r} 은 영숫자만")
    vjs, um = read_vjs(vjs_dir), read_umag(metrics, min_valid)
    out = []
    for s, pid, seed, prompt in read_list(os.path.join(gen_dir, "list.csv")):
        if not PID_RE.match(pid):
            raise SystemExit(f"[b12] prompt_id {pid!r} 에 경로 문자")
        out.append({"pool": name, "stem": s, "prompt_id": pid, "seed": seed, "prompt": prompt, "vjs": vjs.get(s), "u_mag": um.get(s),
                    "latent": os.path.join(gen_dir, "latents", f"{s}.pt"), "emb": os.path.join(gen_dir, "emb", f"{pid}.pt")})
    return out


def build_pairs(videos, eval_set, vjs_sign=1, margin_q=0.5, umag_filter="median"):
    """→ (rows, summary). videos = load_pool 들을 이은 것."""
    groups, n_eval = {}, 0
    for v in videos:
        if norm_text(v["prompt"]) in eval_set:
            n_eval += 1; continue
        groups.setdefault((v["pool"], v["prompt_id"]), []).append(v)
    for k, g in groups.items():                                  # 같은 prompt_id 는 같은 본문이어야 (emb 가 하나)
        if len({norm_text(v["prompt"]) for v in g}) != 1:
            raise SystemExit(f"[b12] {k}: 같은 prompt_id 에 다른 본문")
    dv, du = [], []
    for g in groups.values():
        ok = [v for v in g if v["vjs"] is not None]
        for i in range(len(ok)):
            for j in range(i + 1, len(ok)):
                dv.append(abs(ok[i]["vjs"] - ok[j]["vjs"]))
                if ok[i]["u_mag"] is not None and ok[j]["u_mag"] is not None:
                    du.append(abs(ok[i]["u_mag"] - ok[j]["u_mag"]))
    thr_m = float(np.quantile(dv, margin_q)) if (dv and margin_q > 0) else 0.0
    thr_u = float(np.median(du)) if (du and umag_filter == "median") else None
    if umag_filter == "median" and thr_u is None and dv:     # 후보가 아예 없으면 n_pairs 0 으로 (extra pool 로 이어짐; Codex r1)
        raise SystemExit("[b12] u_mag 가 있는 짝이 없어 u_mag 거르기를 할 수 없음 (--umag_filter none 으로 빼기)")
    rows = []
    for (pool, pid), g in sorted(groups.items()):
        ok = sorted([v for v in g if v["vjs"] is not None], key=lambda v: (vjs_sign * v["vjs"], v["stem"]))
        r = {"pool": pool, "prompt_id": pid, "prompt": g[0]["prompt"], "n_videos": len(ok), "pair_id": f"{pool}__{pid}"}
        if len(ok) < 2:
            rows.append({**r, "kept": 0, "reason": "valid_vjs<2"}); continue
        lo, hi = ok[0], ok[-1]
        d = vjs_sign * (hi["vjs"] - lo["vjs"])
        dum = (hi["u_mag"] - lo["u_mag"]) if (hi["u_mag"] is not None and lo["u_mag"] is not None) else None
        r.update(w_stem=hi["stem"], l_stem=lo["stem"], vjs_w=hi["vjs"], vjs_l=lo["vjs"], d_vjs=d, u_w=hi["u_mag"], u_l=lo["u_mag"], d_umag=dum,
                 w_latent=hi["latent"], l_latent=lo["latent"], emb=hi["emb"])
        if not d > 0 or d < thr_m:
            reason = "margin"
        elif thr_u is not None and (dum is None or abs(dum) > thr_u):
            reason = "umag" if dum is not None else "umag_missing"
        else:
            reason = ""
        rows.append({**r, "kept": int(reason == ""), "reason": reason})
    kept = [r for r in rows if r["kept"]]
    if len({r["pair_id"] for r in rows}) != len(rows):
        raise SystemExit("[b12] pair_id 가 겹침")
    dk = [r["d_umag"] for r in kept if r.get("d_umag") is not None]
    cnt = {}
    for r in rows:
        cnt[r["reason"] or "kept"] = cnt.get(r["reason"] or "kept", 0) + 1
    summ = {"n_videos": len(videos), "n_videos_eval_overlap_dropped": n_eval, "n_prompts": len(groups), "n_pairs": len(kept),
            "reasons": cnt, "margin_q": margin_q, "margin_thr": thr_m, "umag_filter": umag_filter, "umag_thr": thr_u, "vjs_sign": vjs_sign,
            "n_all_pairs_vjs": len(dv), "n_all_pairs_umag": len(du),
            "kept_d_vjs_mean": (float(np.mean([r["d_vjs"] for r in kept])) if kept else None),
            "kept_abs_d_umag_mean": (float(np.mean(np.abs(dk))) if dk else None), "kept_d_umag_mean": (float(np.mean(dk)) if dk else None)}
    return rows, summ


def _fmt(x):
    return "" if x is None else (f"{x:.6g}" if isinstance(x, float) else x)


def cmd_build(a):
    vids = []
    for spec in a.pool:
        name, rest = spec.split("=", 1)
        g, v, m = rest.split(",")
        check_pool_source(name, g, v, a.wan_ckpt, a.vjepa)
        vids += load_pool(name, g, v, m, a.min_valid)
    if not vids:
        raise SystemExit("[b12] pool 이 비었음")
    ev = eval_texts(a.eval_prompts, a.eval_limit) if a.eval_prompts else set()
    rows, summ = build_pairs(vids, ev, a.vjs_sign, a.margin_q, a.umag_filter)
    summ["pools"] = a.pool; summ["eval_prompts"] = a.eval_prompts; summ["eval_limit"] = a.eval_limit; summ["min_pairs"] = a.min_pairs
    summ["min_valid"] = a.min_valid
    summ["wan_ckpt"] = a.wan_ckpt; summ["vjepa"] = a.vjepa
    summ["need_more"] = summ["n_pairs"] < a.min_pairs
    _atomic_csv(a.out_csv, COLS, [{k: _fmt(r.get(k)) for k in COLS} for r in rows])
    _atomic_text(a.out_json, json.dumps(summ, ensure_ascii=False, indent=1, allow_nan=False))
    print(f"[b12] 짝 {summ['n_pairs']} / prompt {summ['n_prompts']} (평가 겹침 영상 {summ['n_videos_eval_overlap_dropped']} 뺌; {summ['reasons']}; "
          f"margin ≥ {thr_s(summ['margin_thr'])}, |Δu_mag| ≤ {thr_s(summ['umag_thr'])}) → {a.out_csv}", flush=True)
    return 0


def thr_s(x):
    return "n/a" if x is None else f"{x:.4g}"


# ---------------------------------------------------------------- latent cache
def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def cmd_cache(a):
    rows = [r for r in csv.DictReader(open(a.pairs, newline="")) if r["kept"] == "1"]
    if not rows:
        raise SystemExit("[b12] 남은 짝이 없음")
    os.makedirs(a.out, exist_ok=True)
    mp = os.path.join(a.out, "manifest.json")
    old = json.load(open(mp)) if os.path.exists(mp) else {}
    src, shape, n_new = {}, None, 0
    if len({r["pair_id"] for r in rows}) != len(rows):
        raise SystemExit("[b12] pair_id 가 겹침")
    for r in rows:
        pid = r["pair_id"]
        if not re.match(r"^[A-Za-z0-9]+__[A-Za-z0-9][A-Za-z0-9_.-]*$", pid):
            raise SystemExit(f"[b12] pair_id {pid!r} 꼴이 아님")
        fp = {"w": _sha(r["w_latent"]), "l": _sha(r["l_latent"]), "emb": _sha(r["emb"])}
        out = os.path.join(a.out, f"{pid}.pt")
        if os.path.exists(out) and (old.get("src") or {}).get(pid) == fp:
            sh = tuple(torch.load(out, map_location="cpu", weights_only=False)["w"].shape)     # 재사용 짝도 꼴 검사 (Codex r1)
            shape = shape or sh
            if sh != shape:
                raise SystemExit(f"[b12] {pid}: latent 꼴 {sh} 이 다른 짝 {shape} 과 다름")
            src[pid] = fp; continue
        w = torch.load(r["w_latent"], map_location="cpu", weights_only=False)
        l = torch.load(r["l_latent"], map_location="cpu", weights_only=False)
        e = torch.load(r["emb"], map_location="cpu", weights_only=False)
        if w.shape != l.shape:
            raise SystemExit(f"[b12] {pid}: winner·loser latent 꼴이 다름 {tuple(w.shape)} {tuple(l.shape)}")
        for x, n in ((w, "w"), (l, "l"), (e, "emb")):
            if not torch.isfinite(x.float()).all():
                raise SystemExit(f"[b12] {pid}: {n} 가 유한하지 않음")
        shape = shape or tuple(w.shape)
        if tuple(w.shape) != shape:
            raise SystemExit(f"[b12] {pid}: latent 꼴 {tuple(w.shape)} 이 다른 짝 {shape} 과 다름")
        torch.save({"w": w, "l": l, "prompt_embeds": e, "prompt": r["prompt"], "w_stem": r["w_stem"], "l_stem": r["l_stem"],
                    "d_vjs": float(r["d_vjs"])}, out + ".tmp")
        os.replace(out + ".tmp", out)
        src[pid] = fp; n_new += 1
    man = {"pairs": [r["pair_id"] for r in rows], "src": src}
    _atomic_text(mp, json.dumps(man, indent=1))
    print(f"[b12] cache 짝 {len(rows)} (새로 {n_new}) → {a.out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extra"); s.add_argument("--src", required=True); s.add_argument("--n", type=int, required=True)
    s.add_argument("--exclude", default=""); s.add_argument("--eval_limit", type=int, default=0)
    s.add_argument("--exclude_csv", action="append", default=[]); s.add_argument("--out", required=True)
    s = sub.add_parser("build"); s.add_argument("--pool", action="append", required=True, help="name=<gen_dir>,<vjs_dir>,<metrics.jsonl>")
    s.add_argument("--eval_prompts", default=""); s.add_argument("--eval_limit", type=int, default=0)
    s.add_argument("--vjs_sign", type=int, default=1, choices=[1, -1]); s.add_argument("--margin_q", type=float, default=0.5)
    s.add_argument("--umag_filter", default="median", choices=["median", "none"]); s.add_argument("--min_pairs", type=int, default=12)
    s.add_argument("--min_valid", type=float, default=MIN_VALID, help="u_mag 를 쓰는 video 의 valid_frac 하한 (b9_table 과 같게)")
    s.add_argument("--wan_ckpt", default="", help="pool gen_conf.json 의 ckpt_fp 와 대조할 Wan (없으면 검사 안 함)")
    s.add_argument("--vjepa", default="", help="pool VJS source.json 의 model_fingerprint 와 대조할 V-JEPA (없으면 검사 안 함)")
    s.add_argument("--out_csv", required=True); s.add_argument("--out_json", required=True)
    s = sub.add_parser("cache"); s.add_argument("--pairs", required=True); s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build" and not (0 <= a.margin_q < 1):
        raise SystemExit("[b12] --margin_q 는 [0, 1)")
    return {"extra": cmd_extra, "build": cmd_build, "cache": cmd_cache}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
