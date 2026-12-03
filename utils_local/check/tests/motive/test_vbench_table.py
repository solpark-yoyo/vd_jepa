"""[motive] vbench_table CPU 시험: bootstrap 결정성 · 행 순서·'–' · 영상 집합 검사 · Δ 짝."""
import json

import numpy as np
import pytest

from utils_local.motive import vbench_table as VT
from utils_local.motive.vbench_eval import DIMS6


def write(p, vals, src="vbench", caps=None, cond=None, frames=None):
    """가짜 vbench_eval 출력: <p 폴더>/<이름>/{vbench_per_video.jsonl, vbench.json (gen 포함)} + 영상 파일 + manifest
    + arm 메타 (record/selection/selection.json K/N, results/ckpt/conf.json)."""
    from utils_local.motive.common import content_sha
    from utils_local.motive.vbench_eval import gen_fp
    d = p.parent / p.stem; (d / "videos").mkdir(parents=True)
    man = ["video,caption"]; rows = []; vsha = {}; cp = {}
    cond = cond or {k: {"code": "x", "kwargs": {}} for k in DIMS6}
    for i, x in enumerate(vals):
        name = f"v{i:02d}.mp4"; (d / "videos" / name).write_bytes(f"{p.stem}{i}".encode())
        c = (caps or {}).get(i, f"prompt {i}")
        man.append(f"{name},{c}"); vsha[name] = content_sha(str(d / "videos" / name)); cp[name] = c
        rows.append({"video": name, "caption": c, "video_sha256": vsha[name], "n_frames": (frames or {}).get(i, 81),
                     **{k: x for k in DIMS6}, "src": {k: src for k in DIMS6}})
    gen = gen_fp(cond, vsha, cp)
    (d / "captions.csv").write_text("\n".join(man) + "\n")
    (d / "vbench_per_video.jsonl").write_text("\n".join(json.dumps(dict(r, gen=gen)) for r in rows) + "\n")
    (d / "vbench.json").write_text(json.dumps({"cond": cond, "video_sha256": vsha, "captions": cp, "gen": gen,
                                               "manifest": str(d / "captions.csv"), "videos": str(d / "videos")}))
    (d / "record" / "selection").mkdir(parents=True); (d / "results" / "ckpt").mkdir(parents=True)
    (d / "record" / "selection" / "selection.json").write_text(json.dumps({"K": 2, "N": 20}))
    (d / "results" / "ckpt" / "conf.json").write_text(json.dumps({"mode": "lora", "rank": 16}))
    return str(d / "vbench_per_video.jsonl")


def arms(tmp_path):
    rng = np.random.default_rng(1)
    b = rng.uniform(0.8, 1.0, 20)
    return {"base": write(tmp_path / "b.jsonl", b), "motive": write(tmp_path / "m.jsonl", b - 0.05),
            "voe_surprise": write(tmp_path / "o.jsonl", rng.uniform(0.8, 1.0, 20))}


def test_bootstrap_deterministic(tmp_path):
    a = arms(tmp_path)
    r1 = VT.build(a, "base", list(DIMS6), 2000, 0)
    r2 = VT.build(a, "base", list(DIMS6), 2000, 0)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    r3 = VT.build(a, "base", list(DIMS6), 2000, 1)
    assert r3["rows"]["voe_surprise"]["dynamic_degree"]["ci95"] != r1["rows"]["voe_surprise"]["dynamic_degree"]["ci95"]
    d = r1["delta"]["motive"]["aesthetic_quality"]
    assert abs(d["diff"] + 5.0) < 1e-9 and d["ci95"][1] < 0 and d["n_neg"] == 20            # 짝 Δ (%)


def test_main_outputs(tmp_path):
    a = arms(tmp_path)
    out = tmp_path / "t"
    import os
    pr = tmp_path / "videophy.txt"; pr.write_text("".join(f"prompt {i}\n" for i in range(30)))
    args = sum((["--arm", f"{k}={v}", "--arm_dir", f"{k}={os.path.dirname(v)}"] for k, v in a.items()), []) + \
        ["--n_boot", "500", "--res_caption", "352×640×81", "--prompts", str(pr), "--out_dir", str(out)]
    assert VT.main(args) == 0
    md = (out / "vbench_table.md").read_text()
    main = md.split("## 95% CI")[0]
    lines = [l for l in main.splitlines() if l.startswith("| ") and not l.startswith("| Method")]
    assert [l.split(" | ")[0][2:] for l in lines] == ["Base", "Full FT", "Random", "Motion mag.", "V-JEPA", "WMReward",
                                                      "MOTIVE w/o MM", "MOTIVE", "──", "ours (VoE)"]
    assert "Wan2.2-TI2V-5B" in main and "Subj." in main and "Img." in main and "[" not in main.split("| Method")[1].split("값 %")[0]   # 본 표는 숫자만
    assert lines[1].count("–") == 6
    assert "All selection methods use 10% of training data (K=2 of N=20); n=20 videos (first 20 VideoPhy prompts), 352×640×81, LoRA r16." in md
    assert "VideoPhy 앞 20 prompt" in md and "## Δ vs Base" in md and "Differences from MOTIVE" in md
    out2 = tmp_path / "t2"                                                      # 메타가 없으면 unverified
    args2 = sum((["--arm", f"{k}={v}"] for k, v in a.items()), []) + ["--n_boot", "50", "--out_dir", str(out2)]
    assert VT.main(args2) == 0
    md2 = (out2 / "vbench_table.md").read_text()
    assert "Selection size: unverified" in md2 and "prompts: unverified" in md2 and "FT: unverified" in md2 and "resolution unverified" in md2
    for j in range(1, 7):                                                       # 열마다 최고값 굵게 (최소 하나)
        assert any(l.split(" | ")[j].strip(" |").startswith("**") for l in lines)
    tex = (out / "vbench_table.tex").read_text()
    assert r"\toprule" in tex and tex.count(r"\midrule") >= 2 and r"\textbf{" in tex and r"\multicolumn{6}{c}{Wan2.2-TI2V-5B}" in tex
    assert r"ours (VoE)" in tex and r"10\% of training data" in tex
    first = md
    assert VT.main(args) == 0 and (out / "vbench_table.md").read_text() == first          # 다시 돌려도 같은 표
    assert (out / "vbench_table.tex").read_text() == tex


def test_bold_ties():
    res = {"rows": {"a": {"x": {"mean": 90.04}}, "b": {"x": {"mean": 89.96}}, "c": {"x": {"mean": 80.0}}}}
    top = VT.best(res, ["x"])
    b = lambda s: f"**{s}**"
    assert [VT.cell(res, n, "x", top, b) for n in "abc"] == ["**90.0**", "**90.0**", "80.0"]


def test_video_set_mismatch(tmp_path):
    a = arms(tmp_path)
    a["random"] = write(tmp_path / "r.jsonl", [0.9] * 19)
    with pytest.raises(SystemExit):
        VT.build(a, "base", list(DIMS6), 100, 0)


def test_pair_needs_same_caption_cond_and_fresh_videos(tmp_path):
    a = arms(tmp_path)
    b = dict(a, random=write(tmp_path / "r.jsonl", [0.9] * 20, caps={3: "other prompt"}))     # 같은 이름, 다른 caption → 짝 아님
    with pytest.raises(SystemExit):
        VT.build(b, "base", list(DIMS6), 100, 0)
    c = dict(a, random=write(tmp_path / "q.jsonl", [0.9] * 20, cond={k: {"code": "x", "kwargs": {"m": "shorter"}} for k in DIMS6}))
    with pytest.raises(SystemExit):                                                            # 평가 조건이 다름
        VT.build(c, "base", list(DIMS6), 100, 0)
    import os
    vd = os.path.join(os.path.dirname(a["motive"]), "videos", "v05.mp4")
    open(vd, "wb").write(b"changed")                                                           # 채점 뒤 영상이 바뀜
    with pytest.raises(SystemExit):
        VT.build(a, "base", list(DIMS6), 100, 0)


def test_gen_mismatch_and_frame_weighting(tmp_path):
    import os
    a = arms(tmp_path)
    meta = os.path.join(os.path.dirname(a["motive"]), "vbench.json")          # 조건 파일만 바뀜 (점수는 옛 세대) → 멈춤
    m = json.load(open(meta)); m["cond"]["dynamic_degree"]["code"] = "y"; open(meta, "w").write(json.dumps(m))
    with pytest.raises(SystemExit):
        VT.build(a, "base", list(DIMS6), 100, 0)
    b = {"base": write(tmp_path / "fb.jsonl", [1.0, 0.0], frames={0: 3, 1: 5}),
         "motive": write(tmp_path / "fm.jsonl", [0.0, 0.0], frames={0: 3, 1: 5})}
    r = VT.build(b, "base", list(DIMS6), 200, 0)
    assert abs(r["rows"]["base"]["subject_consistency"]["mean"] - 100 * 2 / 6) < 1e-9      # Σ s (n−1) / Σ (n−1)
    assert abs(r["rows"]["base"]["motion_smoothness"]["mean"] - 50.0) < 1e-9              # 다른 차원은 영상 평균
    c = {"base": b["base"], "random": write(tmp_path / "fr.jsonl", [0.0, 0.0], frames={0: 3, 1: 7})}
    with pytest.raises(SystemExit):                                                       # 같은 영상 frame 수가 arm 마다 다름
        VT.build(c, "base", list(DIMS6), 100, 0)
