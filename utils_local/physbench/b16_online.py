"""B16 online (CogVideoX-5B LoRA 비교, shells/online/physical_aware/run_B16.sh) 의 CPU 보조 단계 두 개.

  ① reuse_check: 다시 쓰는 B15 행 (CogVideoX-5B·VideoREPA-5B_released, 같은 vp10_seed42_<H>x<W>x<T> 폴더) 의 gen_conf.json 이
     이번 B16 arm 생성 설정과 같은지 (LoRA 항목만 빼고 전부). 다르면 exit 2 (한 표에 섞지 않음).
     python -m utils_local.physbench.b16_online reuse_check --ref <B15 record/<arm>/gen_conf.json> [--lora_path <공개 LoRA 폴더>] \
         -- <vrepa_gen gen 인자 …>   (B16 이 trained arm 에 넘기는 것과 같은 인자; --out_videos·--record_dir 는 아무 값)
     비교 = vrepa_gen.gen_conf(이번 인자) vs ref (lora_sha256·lora_scale 은 ref 쪽 LoRA 기준으로 따로: --lora_path 를 주면 그 파일 sha).
  ①b eval_check: 평가 결과 (videophy·videophy2 per_video csv) 가 caption 목록의 video 전부를 같은 caption·유한 점수로 갖고, record 의
     <bench>_fingerprint.json 의 평가기 지문·video 지문이 지금 평가기·파일과 같은지. 아니면 exit 2.
     caption 목록은 평가 prompt 목록 (--prompts, vrepa_gen 이름 규칙 v<prompt hash>_s<seed>.mp4) 과 정확히 같아야 하고, 점수는 videophy_eval.RANGE 안.
     python -m utils_local.physbench.b16_online eval_check --eval_dir … --record_dir <…/videophy> --videos <mp4 폴더> --captions <csv> --vp1 <ckpt> [--vp2 <ckpt>] \
         --prompts <prompt txt> --seed <eval seed>
  ② train_summary: arm 별 train_log.csv (lora_train.train) → 학습 loss 요약 표 (csv·md, tmp → rename).
     python -m utils_local.physbench.b16_online train_summary --arm "<이름>=<train_log.csv>" … --out <확장자 없는 경로>
     열: arm, steps (기록된 줄), base_first10 / base_last10 (처음·마지막 10 % 평균, 적어도 1 step), aux 이름·aux_first10·aux_last10,
         lambda_mean, sec_per_step (평균), sec_total, peak_vram_mib (최대). 숫자가 아닌 칸은 건너뜀; 줄이 없으면 빈 칸.
"""
import argparse
import csv
import json
import math
import os


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(log):
    """train_log.csv 하나 → dict (없거나 빈 파일이면 steps 0)."""
    rows = []
    if os.path.exists(log):
        with open(log, newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("step") or "").isdigit()]
    n = len(rows)
    k = max(1, round(0.1 * n)) if n else 0
    base = [_f(r.get("base")) for r in rows]
    aux = [_f(r.get("aux")) for r in rows]
    terms = (rows[0].get("terms") or "").split() if rows else []
    sec = [_f(r.get("sec")) for r in rows]
    return {"steps": n, "base_first10": _mean(base[:k]), "base_last10": _mean(base[-k:]) if k else None,
            "aux": terms[1] if len(terms) > 1 else "", "aux_first10": _mean(aux[:k]), "aux_last10": _mean(aux[-k:]) if k else None,
            "lambda_mean": _mean([_f(r.get("lambda")) for r in rows]), "sec_per_step": _mean(sec),
            "sec_total": sum(x for x in sec if x is not None) if rows else None,
            "peak_vram_mib": max([x for x in (_f(r.get("peak_vram_mib")) for r in rows) if x is not None], default=None)}


COLS = ["arm", "steps", "base_first10", "base_last10", "aux", "aux_first10", "aux_last10", "lambda_mean", "sec_per_step", "sec_total", "peak_vram_mib"]


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def cmd_train_summary(a):
    rows = []
    for s in a.arm:
        name, log = s.split("=", 1)
        rows.append(dict(arm=name.strip(), **summarize(log.strip())))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".csv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r[c]) for c in COLS})
    os.replace(a.out + ".csv.tmp", a.out + ".csv")
    with open(a.out + ".md.tmp", "w") as f:
        f.write("| " + " | ".join(COLS) + " |\n|" + "---|" * len(COLS) + "\n")
        for r in rows:
            f.write("| " + " | ".join(_fmt(r[c]) for c in COLS) + " |\n")
    os.replace(a.out + ".md.tmp", a.out + ".md")
    print(open(a.out + ".md").read())
    return 0


LORA_KEYS = ("lora_sha256", "lora_scale")


def compare(ref, cur):
    """ref·cur gen_conf dict 의 다른 key → {key: (ref, cur)} (LoRA 항목 제외)."""
    keys = (set(ref) | set(cur)) - set(LORA_KEYS)
    return {k: (ref.get(k), cur.get(k)) for k in sorted(keys) if ref.get(k) != cur.get(k)}


def cmd_reuse_check(a, gen_argv):
    from utils_local.physbench import vrepa_gen as G
    ref = json.load(open(a.ref))
    ga = argparse.Namespace(**vars(_gen_parser().parse_args(gen_argv)))
    cur = G.gen_conf(ga)
    diff = compare(ref, cur)
    lora = os.path.join(a.lora_path, G.LORA_NAME) if a.lora_path else None
    want = G.sha_file(lora) if lora else None
    if ref.get("lora_sha256") != want:
        diff["lora_sha256"] = (ref.get("lora_sha256"), want)
    scale = (ga.lora_alpha / ga.lora_rank) if lora else None          # 공개 LoRA 의 적용 강도 (alpha/rank) 도 같아야 함 (Codex r1)
    if ref.get("lora_scale") != scale:
        diff["lora_scale"] = (ref.get("lora_scale"), scale)
    if diff:
        print(f"[b16_online] {a.ref} 와 이번 생성 설정이 다름 (한 표에 섞지 않음): {diff}", flush=True)
        return 2
    print(f"[b16_online] reuse ok: {a.ref}", flush=True)
    return 0


def expected_videos(prompts, seed):
    """평가 prompt 목록 → {video 이름: caption} (vrepa_gen.video_file 과 같은 이름; B16 은 기본 --upsampled 1 로 생성)."""
    from utils_local.physbench import vrepa_gen as G
    items = G.load_prompts(prompts, os.path.join(G.OFFICIAL, "videophy.txt"), os.path.join(G.OFFICIAL, "videophy_detailed.txt"), 0)
    return {G.video_file(it, seed): it[1] for it in items}


def check_eval(eval_dir, record_dir, videos, captions, benches, expected=None):
    """다시 쓰는 (또는 표에 넣는) 평가 결과가 완전한지 → 문제 목록 ([] = 통과).
    benches = [(bench, 평가기 ckpt 폴더)]. bench 마다: <eval_dir>/<bench>_per_video.csv 의 video 집합 = captions.csv 의 video 집합, caption 같음,
    sa·pc 유한; <record_dir>/<bench>_fingerprint.json 의 평가기 지문 = 지금 ckpt 의 지문 (videophy_eval.ckpt_id), video 지문 = 지금 파일 (내용 sha256)."""
    from utils_local.physbench import videophy_eval as V
    with open(captions, newline="") as f:
        caps = {r["video"]: r["caption"] for r in csv.DictReader(f)}
    bad = []
    if not caps:
        return [f"{captions}: caption 없음"]
    if expected is not None and caps != expected:
        return [f"{captions}: 평가 prompt 목록 ({len(expected)} 개) 과 다름 (없는 것 {sorted(set(expected) - set(caps))[:3]}, 남는 것 {sorted(set(caps) - set(expected))[:3]})"]
    for bench, ck in benches:
        pv = os.path.join(eval_dir, f"{bench}_per_video.csv")
        if not os.path.exists(pv):
            bad.append(f"{pv} 없음"); continue
        with open(pv, newline="") as f:
            rows = list(csv.DictReader(f))
        got = {r["video"]: r for r in rows}
        if len(got) != len(rows) or set(got) != set(caps):
            bad.append(f"{pv}: video {len(got)} 개 (중복 {len(rows) - len(got)}), caption 목록과 다름 (없는 것 {sorted(set(caps) - set(got))[:3]})")
            continue
        lo, hi = V.RANGE[bench]
        inr = lambda x: x is not None and lo <= x <= hi                      # 점수 범위 (Codex r2)
        for v, r in got.items():
            if r.get("caption") != caps[v] or not inr(_f(r.get("sa"))) or not inr(_f(r.get("pc"))):
                bad.append(f"{pv}: {v} caption·점수가 맞지 않음"); break
        fp = os.path.join(record_dir, f"{bench}_fingerprint.json")
        if not os.path.exists(fp):
            bad.append(f"{fp} 없음"); continue
        old = json.load(open(fp))
        want = {"path": ck, "files": V.ckpt_id(ck), "fp_version": V.FP_VERSION}
        if old.get("ckpt") != want:
            bad.append(f"{fp}: 평가기 지문 {old.get('ckpt')} ≠ 지금 {want}"); continue
        for v, c in caps.items():
            vp = os.path.join(videos, v)
            if not os.path.exists(vp) or old.get("videos", {}).get(vp) != V.video_fp(vp, c):
                bad.append(f"{fp}: {vp} 의 지문이 지금 파일과 다름 (또는 없음)"); break
    return bad


def cmd_eval_check(a):
    benches = [("videophy", a.vp1)] + ([("videophy2", a.vp2)] if a.vp2 else [])
    bad = check_eval(a.eval_dir, a.record_dir, a.videos, a.captions, benches, expected_videos(a.prompts, a.seed))
    if bad:
        print("[b16_online] 평가 결과를 쓸 수 없음:\n  " + "\n  ".join(bad), flush=True)
        return 2
    print(f"[b16_online] eval ok: {a.eval_dir} ({', '.join(b for b, _ in benches)})", flush=True)
    return 0


def _gen_parser():
    """vrepa_gen gen 과 같은 인자 (gen_conf 가 읽는 것만 의미 있음)."""
    from utils_local.physbench import vrepa_gen as G
    p = argparse.ArgumentParser(prog="vrepa_gen gen (b16_online reuse_check)")
    p.add_argument("--prompts", required=True); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--videophy_txt", default=os.path.join(G.OFFICIAL, "videophy.txt"))
    p.add_argument("--detailed_txt", default=os.path.join(G.OFFICIAL, "videophy_detailed.txt"))
    p.add_argument("--model_path", required=True); p.add_argument("--lora_path", default="")
    p.add_argument("--lora_alpha", type=int, default=64); p.add_argument("--lora_rank", type=int, default=128)
    p.add_argument("--out_videos", default=""); p.add_argument("--record_dir", default="")
    p.add_argument("--height", type=int, default=480); p.add_argument("--width", type=int, default=720)
    p.add_argument("--num_frames", type=int, default=49); p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=6.0); p.add_argument("--seed", type=int, default=42); p.add_argument("--fps", type=int, default=8)
    p.add_argument("--upsampled", type=int, default=1)
    p.add_argument("--encoder", default="ffmpeg", choices=["ffmpeg", "cv2"]); p.add_argument("--ffmpeg", default="")
    p.add_argument("--batch_size", type=int, default=1); p.add_argument("--offload", default="model", choices=["model", "sequential", "none"])
    return p


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    gen_argv = []
    if "--" in argv:
        i = argv.index("--"); argv, gen_argv = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("reuse_check"); r.add_argument("--ref", required=True); r.add_argument("--lora_path", default="")
    e = sp.add_parser("eval_check")
    for k in ("--eval_dir", "--record_dir", "--videos", "--captions", "--vp1"):
        e.add_argument(k, required=True)
    e.add_argument("--vp2", default="", help="빈 값 = VideoPhy-2 안 봄")
    e.add_argument("--prompts", required=True, help="평가 prompt 목록 (기대 video·caption 을 여기서 만듦)"); e.add_argument("--seed", type=int, required=True)
    t = sp.add_parser("train_summary"); t.add_argument("--arm", action="append", required=True); t.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "reuse_check":
        return cmd_reuse_check(a, gen_argv)
    if a.cmd == "eval_check":
        return cmd_eval_check(a)
    return cmd_train_summary(a)


if __name__ == "__main__":
    raise SystemExit(main())
