"""생성 video 나란히 보기 (CPU, PyAV + PIL): 같은 prompt·seed 의 arm 들을 가로로 붙이고 위에 라벨 (prompt id · arm · JEPA-SCORE · u_mag).
  출력 (--out_dir, 이름 앞 --name): <name>_<id>.mp4 (짝 하나), <name>_all.mp4 (전체 이어 붙임, 짝 사이 0.5 s 검은 화면 없이 바로),
  <name>_grid.png (행 = 짝, 열 = arm × (첫·가운데·끝 frame), 절반 크기). fps 는 --fps (17 frame video 를 8 fps = 약 2 s 로 천천히).
  arm 지정: --arm 이름=videos폴더[=scores.jsonl] 여러 번 (같은 파일 이름 <id>.mp4 로 짝을 지음). --umag csv (prompt_id, u_mag_<arm>) 선택."""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_video(path):
    import av
    with av.open(path) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def write_video(path, frames, fps):
    import av
    tmp = path + ".tmp.mp4"
    with av.open(tmp, "w") as c:
        s = c.add_stream("libx264", rate=int(fps))
        s.width, s.height, s.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        s.options = {"crf": "20"}
        for fr in frames:
            for p in s.encode(__import__("av").VideoFrame.from_ndarray(fr, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    os.replace(tmp, path)


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def label(frame, text, h=34):
    im = Image.new("RGB", (frame.shape[1], frame.shape[0] + h), "black")
    im.paste(Image.fromarray(frame), (0, h))
    ImageDraw.Draw(im).text((6, 4), text, fill="white", font=font(13))
    return np.asarray(im)


def scores(path):
    out = {}
    if path and os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l)
                out[os.path.splitext(os.path.basename(r["id"]))[0]] = r.get("score")
            except (json.JSONDecodeError, KeyError):
                pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="이름=videos폴더[=scores.jsonl]")
    ap.add_argument("--out_dir", required=True); ap.add_argument("--name", required=True); ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--umag", default="", help="csv: prompt_id 와 u_mag_<arm> 열 (B5 b5_pairs.csv)")
    ap.add_argument("--umag_cols", default="", help="arm=열이름,… (예 base=u_mag_base,vjs_lora=u_mag_lora)")
    ap.add_argument("--prompts", default="", help="csv (id,prompt) 또는 txt (줄 = p00, p01 …) — json 요약에만")
    ap.add_argument("--diff_gain", type=float, default=0, help="> 0: 첫 arm 대비 다른 arm 마다 |차이|×gain 칸을 끝에 더함, 짝별 MAE·PSNR 기록")
    a = ap.parse_args(argv)
    arms = []
    for s in a.arm:
        parts = s.split("=", 2)          # scores 경로에 "=" 가 들어감 (jepa_T=8_stride=2)
        arms.append((parts[0], parts[1], scores(parts[2] if len(parts) > 2 else "")))
    ids = sorted({os.path.splitext(f)[0] for f in os.listdir(arms[0][1]) if f.endswith(".mp4")})
    um = {}
    if a.umag and os.path.exists(a.umag):
        cols = dict(x.split("=") for x in a.umag_cols.split(",")) if a.umag_cols else {}
        for r in csv.DictReader(open(a.umag)):
            for arm, col in cols.items():
                um[(arm, r["prompt_id"])] = float(r[col])
    pr = {}
    if a.prompts and os.path.exists(a.prompts):
        if a.prompts.endswith(".csv"):
            pr = {r["id"]: r["prompt"] for r in csv.DictReader(open(a.prompts))}
        else:
            ls = [l.strip() for l in open(a.prompts) if l.strip() and not l.startswith("#")]
            pr = {f"p{i:02d}": l for i, l in enumerate(ls)}
    os.makedirs(a.out_dir, exist_ok=True)
    allf, rows, summ = [], [], []
    for vid in ids:
        vs, texts = [], []
        for arm, d, sc in arms:
            p = os.path.join(d, vid + ".mp4")
            if not os.path.exists(p):
                break
            vs.append(read_video(p))
            pid = vid.split("_")[0]
            t = f"{vid} | {arm}"
            if sc.get(vid) is not None:
                t += f" | JEPA {sc[vid]:.1f}"
            if (arm, pid) in um:
                t += f" | u_mag {um[(arm, pid)]:.2f}"
            texts.append(t)
        if len(vs) != len(arms):
            continue
        n = min(len(v) for v in vs)
        stats = {}
        if a.diff_gain > 0:
            ref = np.stack(vs[0][:n]).astype(np.float32)
            for (arm, _, _), v in zip(arms[1:], vs[1:]):
                x = np.stack(v[:n]).astype(np.float32)
                mse = float(((x - ref) ** 2).mean())
                stats[arm] = {"mae": float(np.abs(x - ref).mean()), "psnr": float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else None}
            dv = [[np.clip(np.abs(v[i].astype(np.float32) - vs[0][i].astype(np.float32)) * a.diff_gain, 0, 255).astype(np.uint8)
                   for i in range(n)] for v in vs[1:]]
            dt = [f"|{arm} - {arms[0][0]}| x{a.diff_gain:g} | MAE {stats[arm]['mae']:.1f}" for arm, _, _ in arms[1:]]
            vs = vs + dv; texts = texts + dt
        frames = [np.concatenate([label(v[i], t) for v, t in zip(vs, texts)], axis=1) for i in range(n)]
        frames = [f[: f.shape[0] // 2 * 2, : f.shape[1] // 2 * 2] for f in frames]
        write_video(os.path.join(a.out_dir, f"{a.name}_{vid}.mp4"), frames, a.fps)
        allf += frames
        cells = [Image.fromarray(label(v[i], f"{t} | f{i}")) for v, t in zip(vs, texts) for i in (0, n // 2, n - 1)]
        w, h = cells[0].size
        row = Image.new("RGB", (w * len(cells), h))
        for j, c in enumerate(cells):
            row.paste(c, (j * w, 0))
        rows.append(row.resize((row.width // 2, row.height // 2)))
        summ.append({"id": vid, "prompt": pr.get(vid.split("_")[0], ""), "labels": texts,
                     "mp4": f"{a.name}_{vid}.mp4", "diff_vs_first": stats})
        print(f"[compare] {a.name}_{vid}.mp4  ({len(arms)} arm, {n} frame)", flush=True)
    write_video(os.path.join(a.out_dir, f"{a.name}_all.mp4"), allf, a.fps)
    g = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "black")
    y = 0
    for r in rows:
        g.paste(r, (0, y)); y += r.height
    g.save(os.path.join(a.out_dir, f"{a.name}_grid.png"))
    json.dump({"arms": [x[0] for x in arms], "pairs": summ}, open(os.path.join(a.out_dir, f"{a.name}.json"), "w"), ensure_ascii=False, indent=1)
    print(f"[Done] compare -> {a.out_dir}/{a.name}_{{<id>,all}}.mp4, {a.name}_grid.png", flush=True)


if __name__ == "__main__":
    main()
