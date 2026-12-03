"""vrepa_gen: results/<prompt_name>/ 을 prompt 수가 다른 실행이 함께 쓸 때의 이름·이어 하기·조건 확인. CPU, 모델 없음 (가짜 pipeline)."""
import csv
import os
import re
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

from utils_local.common import video_out as VO
from utils_local.physbench import b16_online as B
from utils_local.physbench import vrepa_gen as VG

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
SHORT = ["A cat jumps.", "A dog runs.", "A cup tips."]
LONG = ["Long cat.", "Long dog.", "Long cup."]


def write_mp4(path, n=3, w=64, h=32):
    import cv2
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (w, h))
    for k in range(n):
        vw.write(np.full((h, w, 3), k * 10, np.uint8))
    vw.release()


class Pipe:
    def __init__(self):
        self.made, self.hook = [], None
        self.vae = types.SimpleNamespace(decoder=types.SimpleNamespace(register_forward_hook=lambda f: setattr(self, "hook", f)))

    def __call__(self, prompt, num_frames, height, width, **k):
        p = [prompt] if isinstance(prompt, str) else list(prompt)
        self.made += p
        self.hook(None, None, torch.zeros(1))
        return types.SimpleNamespace(frames=np.zeros((len(p), num_frames, height, width, 3), np.float32))


@pytest.fixture
def pipe(monkeypatch):
    import diffusers.utils
    p = Pipe()
    monkeypatch.setattr(VG, "build_pipe", lambda a: p)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 0)
    monkeypatch.setattr(diffusers.utils, "export_to_video", lambda fr, path, fps=8: write_mp4(path, len(fr)))
    return p


def gen(tmp_path, n, prompts, *extra):
    (tmp_path / "s.txt").write_text("\n".join(SHORT) + "\n"); (tmp_path / "d.txt").write_text("\n".join(LONG) + "\n")
    if not (tmp_path / "m").exists():                                          # model 지문에 mtime 이 들어가므로 한 번만 만듦
        (tmp_path / "m").mkdir(); (tmp_path / "m" / "model_index.json").write_text("{}")
    f = tmp_path / f"p{n}.txt"; f.write_text("\n".join(prompts) + "\n")
    rec, vd = tmp_path / "md" / "record" / "videophy" / n, tmp_path / "md" / "results" / "videophy"
    rc = VG.main(["gen", "--prompts", str(f), "--videophy_txt", str(tmp_path / "s.txt"), "--detailed_txt", str(tmp_path / "d.txt"), "--model_path", str(tmp_path / "m"),
                  "--out_videos", str(vd), "--record_dir", str(rec), "--encoder", "cv2", "--num_frames", "3", "--width", "64", "--height", "32", *extra])
    return rc, rec, vd


def name(prompt, seed=42):
    return VO.video_id(prompt, seed) + ".mp4"


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def test_names_are_hash_of_generation_prompt_and_all_maps_agree(pipe, tmp_path):
    rc, rec, vd = gen(tmp_path, "2", SHORT[:2])
    assert rc == 0 and pipe.made == LONG[:2] and sorted(os.listdir(vd)) == sorted([name("Long cat."), name("Long dog.")])
    assert rows(rec / "captions.csv") == [{"video": name("Long cat."), "caption": "A cat jumps"}, {"video": name("Long dog."), "caption": "A dog runs"}]
    assert [(r["video"], r["prompt"]) for r in rows(rec / "prompts_used.csv")] == [(name("Long cat."), "Long cat."), (name("Long dog."), "Long dog.")]
    assert [r["video"] for r in rows(rec / "timing.csv")] == [name("Long cat."), name("Long dog.")]


def test_short_prompt_run_hashes_the_text_it_generates_from(pipe, tmp_path):
    rc, rec, vd = gen(tmp_path, "1", SHORT[:1], "--upsampled", "0")
    assert rc == 0 and pipe.made == ["A cat jumps"] and os.listdir(vd) == [name("A cat jumps")]


def test_second_run_with_other_prompt_count_continues_and_skips_finished(pipe, tmp_path):
    assert gen(tmp_path, "2", SHORT[:2])[0] == 0
    vd = tmp_path / "md" / "results" / "videophy"; t0 = os.path.getmtime(vd / name("Long dog."))
    pipe.made.clear()
    rc, rec, _ = gen(tmp_path, "first2", [SHORT[1], SHORT[2]])                 # 이 record 폴더에는 gen_conf.json 이 아직 없음, 같은 글은 다른 줄 번호
    assert rc == 0 and pipe.made == ["Long cup."] and os.path.getmtime(vd / name("Long dog.")) == t0
    assert sorted(os.listdir(vd)) == sorted(name(x) for x in LONG) and (rec / "gen_conf.json").exists()
    assert [r["video"] for r in rows(rec / "captions.csv")] == [name("Long dog."), name("Long cup.")]


def test_different_text_at_same_index_gives_two_files(pipe, tmp_path):
    assert gen(tmp_path, "1", [SHORT[0]])[0] == 0 and gen(tmp_path, "first1", [SHORT[1]])[0] == 0
    assert sorted(os.listdir(tmp_path / "md" / "results" / "videophy")) == sorted([name("Long cat."), name("Long dog.")])


def test_other_generation_condition_on_same_video_stops_without_mixing(pipe, tmp_path):
    assert gen(tmp_path, "2", SHORT[:2])[0] == 0
    vd = tmp_path / "md" / "results" / "videophy"; before = {f: os.path.getmtime(vd / f) for f in os.listdir(vd)}
    pipe.made.clear()
    with pytest.raises(SystemExit, match="다른 생성 조건"):
        gen(tmp_path, "1", SHORT[:1], "--guidance", "5")
    assert pipe.made == [] and {f: os.path.getmtime(vd / f) for f in os.listdir(vd)} == before
    assert not (tmp_path / "md" / "record" / "videophy" / "1" / "gen_conf.json").exists()


def test_interrupt_then_same_command_resumes(pipe, tmp_path, monkeypatch):
    real, n = Pipe.__call__, []

    def stop_second(self, *a, **k):
        n.append(1)
        if len(n) == 2:
            raise KeyboardInterrupt()
        return real(self, *a, **k)
    monkeypatch.setattr(Pipe, "__call__", stop_second)
    assert gen(tmp_path, "2", SHORT[:2])[0] == 130
    vd = tmp_path / "md" / "results" / "videophy"
    assert os.listdir(vd) == [name("Long cat.")]
    monkeypatch.setattr(Pipe, "__call__", real); pipe.made.clear()
    assert gen(tmp_path, "2", SHORT[:2])[0] == 0 and pipe.made == ["Long dog."] and not [f for f in os.listdir(vd) if ".tmp" in f]


def test_expected_videos_matches_generator_names(pipe, tmp_path, monkeypatch):
    rc, rec, _ = gen(tmp_path, "2", SHORT[:2])
    monkeypatch.setattr(VG, "OFFICIAL", str(tmp_path / "off")); (tmp_path / "off").mkdir()
    (tmp_path / "off" / "videophy.txt").write_text("\n".join(SHORT) + "\n"); (tmp_path / "off" / "videophy_detailed.txt").write_text("\n".join(LONG) + "\n")
    assert B.expected_videos(str(tmp_path / "p2.txt"), 42) == {r["video"]: r["caption"] for r in rows(rec / "captions.csv")}


def test_b15vp2_caption_snippet_matches_generator_names(pipe, tmp_path):
    rc, rec, _ = gen(tmp_path, "2", SHORT[:2])
    s = open(os.path.join(ROOT, "shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces_videophy2.sh"), encoding="utf-8").read()
    code = re.search(r'-c "(import csv,os,sys\nfrom utils_local\.physbench\.vrepa_gen import .*?)" "\$C/vp2_pick\.txt"', s, re.S).group(1)
    assert "official_stem" not in s and "$" not in code
    out = tmp_path / "cap.csv"
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "p2.txt"), str(tmp_path / "s.txt"), str(tmp_path / "d.txt"), str(out)], check=True, cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT, CUDA_VISIBLE_DEVICES=""))
    assert rows(out) == [{"video": r["video"], "caption": c} for r, c in zip(rows(rec / "captions.csv"), SHORT)]


def test_author_video_captions_keep_official_names(tmp_path):
    (tmp_path / "s.txt").write_text("A cat jumps.\n"); (tmp_path / "d.txt").write_text("Long cat.\n"); (tmp_path / "p.txt").write_text("A cat jumps.\n")
    VG.main(["captions", "--prompts", str(tmp_path / "p.txt"), "--videophy_txt", str(tmp_path / "s.txt"), "--detailed_txt", str(tmp_path / "d.txt"), "--out", str(tmp_path / "c.csv"), "--suffix", ""])
    assert rows(tmp_path / "c.csv") == [{"video": "A_cat_jumps.mp4", "caption": "A cat jumps"}]
