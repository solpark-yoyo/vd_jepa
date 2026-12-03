"""B15 (vrepa_gen·perprompt) 의 CPU 점검: 모델은 읽지 않음."""
import csv
import json
import os

import pytest

from utils_local.common import video_out as VO
from utils_local.physbench import perprompt as PP
from utils_local.physbench import vrepa_gen as VG


def test_official_names():
    # generate.py:222 와 generate_csv.py:13
    assert VG.official_stem("A blender spins, mixing squeezed juice within it.") == "A_blender_spins,_mixing_squeezed_juice_within_it"
    assert VG.eval_caption("A blender spins, mixing squeezed juice within it.") == "A blender spins, mixing squeezed juice within it"


def test_official_prompt_files_align():
    short = VG.read_lines(os.path.join(VG.OFFICIAL, "videophy.txt"))
    long_ = VG.read_lines(os.path.join(VG.OFFICIAL, "videophy_detailed.txt"))
    assert len(short) == len(long_) == 344


def _files(tmp_path):
    s = tmp_path / "s.txt"; s.write_text("A cat jumps.\nA dog runs.\n")
    d = tmp_path / "d.txt"; d.write_text("Long cat.\nLong dog.\n")
    return str(s), str(d)


def test_load_prompts_maps_detailed(tmp_path):
    s, d = _files(tmp_path)
    p = tmp_path / "p.txt"; p.write_text("A dog runs.\n")
    assert VG.load_prompts(str(p), s, d) == [("A_dog_runs", "A dog runs", "Long dog.")]
    p.write_text("Unknown.\n")
    with pytest.raises(SystemExit):
        VG.load_prompts(str(p), s, d)


def test_load_prompts_limit_and_dup(tmp_path):
    s, d = _files(tmp_path)
    p = tmp_path / "p.txt"; p.write_text("A cat jumps.\nA dog runs.\n")
    assert len(VG.load_prompts(str(p), s, d, limit=1)) == 1
    p.write_text("A cat jumps.\nA cat jumps.\n")
    with pytest.raises(SystemExit):
        VG.load_prompts(str(p), s, d)


def test_check_conf(tmp_path):
    f = str(tmp_path / "c.json")
    VG.check_conf(f, {"a": 1})
    VG.check_conf(f, {"a": 1})
    with pytest.raises(SystemExit):
        VG.check_conf(f, {"a": 2})


def test_captions_cmd(tmp_path):
    s, d = _files(tmp_path)
    p = tmp_path / "p.txt"; p.write_text("A cat jumps.\n")
    out = tmp_path / "c.csv"
    VG.main(["captions", "--prompts", str(p), "--videophy_txt", s, "--detailed_txt", d, "--out", str(out), "--suffix", "_s42"])
    assert list(csv.DictReader(open(out))) == [{"video": "A_cat_jumps_s42.mp4", "caption": "A cat jumps"}]


def _mp4(path, n, w, h):
    import cv2
    import numpy as np
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (w, h))
    for k in range(n):
        vw.write(np.full((h, w, 3), k * 10, np.uint8))
    vw.release()


def test_gen_resume_rules(tmp_path, monkeypatch):
    s, d = _files(tmp_path)
    p = tmp_path / "p.txt"; p.write_text("A cat jumps.\nA dog runs.\n")
    m = tmp_path / "m"; m.mkdir(); (m / "model_index.json").write_text("{}")
    v = tmp_path / "v"; v.mkdir()
    monkeypatch.setattr(VG, "build_pipe", lambda a: (_ for _ in ()).throw(AssertionError("모델을 읽으면 안 됨")))
    args = ["gen", "--prompts", str(p), "--videophy_txt", s, "--detailed_txt", d, "--model_path", str(m), "--out_videos", str(v),
            "--record_dir", str(tmp_path / "r"), "--encoder", "cv2", "--num_frames", "3", "--width", "64", "--height", "32"]
    cat, dog = VO.video_id("Long cat.", 42) + ".mp4", VO.video_id("Long dog.", 42) + ".mp4"
    _mp4(v / cat, 3, 64, 32)
    _mp4(v / dog, 3, 64, 32)
    assert VG.main(args + ["--limit", "2"]) == 0  # 둘 다 끝남 → 모델 안 읽음
    assert list(csv.DictReader(open(tmp_path / "r" / "prompts_used.csv")))[0]["prompt"] == "Long cat."
    assert [r["video"] for r in csv.DictReader(open(tmp_path / "r" / "captions.csv"))] == [cat, dog]
    _mp4(v / dog, 2, 64, 32)                      # frame 수가 다른 (끊긴) 파일 → 멈춤
    with pytest.raises(SystemExit):
        VG.main(args)
    with pytest.raises(SystemExit):              # 설정이 다르면 멈춤
        VG.main(args + ["--guidance", "5"])


def _ns(args):
    import argparse
    ns = argparse.Namespace(lora_path="", lora_alpha=64, lora_rank=128, height=32, width=64, num_frames=3, steps=50, guidance=6.0, seed=42,
                            fps=8, upsampled=1, encoder="cv2")
    ns.model_path = args[args.index("--model_path") + 1]
    ns.videophy_txt = args[args.index("--videophy_txt") + 1]; ns.detailed_txt = args[args.index("--detailed_txt") + 1]
    return ns


def _pv(d, rows, name="videophy_per_video.csv"):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"]); w.writerows(rows)


def test_perprompt(tmp_path):
    a, b, old = str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "old.csv")
    _pv(a, [["x_s42.mp4", "x", 0.6, 0.4]]); _pv(a, [["x_s42.mp4", "x", 4, 3]], "videophy2_per_video.csv")
    _pv(b, [["x.mp4", "x", 0.7, 0.2]])
    with open(old, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"]); w.writerow(["x.mp4", "x", 0.7, 0.25])
    out = str(tmp_path / "o" / "pp")
    PP.main(["--arm", f"A={a}", "--arm", f"B={b}", "--check", f"{b}={old}", "--out", out])
    rows = list(csv.DictReader(open(out + ".csv")))
    assert [r["arm"] for r in rows] == ["A", "B"] and float(rows[0]["VideoPhy-2 SA"]) == 4
    assert json.load(open(out + "_check.json"))[b]["max_abs_diff"] == pytest.approx(0.05)
    _pv(b, [["y.mp4", "y", 0.7, 0.2]])
    with pytest.raises(SystemExit):
        PP.main(["--arm", f"A={a}", "--arm", f"B={b}", "--out", out])
