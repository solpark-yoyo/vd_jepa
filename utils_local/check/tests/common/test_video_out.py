"""--videos_dir: 최종 영상은 results 폴더에만, 이름 = prompt 글의 hash. CPU, 가중치 없음 (가짜 pipeline)."""
import csv
import hashlib
import json
import os
import re
import subprocess
import types

import numpy as np
import pytest
import torch

from utils_local.common import video_out as VO
from utils_local.jepa_reward import gen as G
from utils_local.jepa_reward import wan

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
BODIES = ["shells/others/physical_aware/lora_loss_arms_body.sh", "shells/others/physical_aware/motion_loss_lora_body.sh", "shells/others/physical_aware/bench_all.sh", "shells/others/physical_aware/physvid.sh",
          "shells/others/physical_aware/vjs_guidance.sh", "shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh", "shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh.new_layout"]


class Pipe:
    _execution_device = "cpu"

    def __init__(self):
        self.made = []

    def encode_prompt(self, *a, **k):
        return torch.zeros(1, 2, 2), None

    def __call__(self, prompt, callback_on_step_end, **k):
        self.made += list(prompt)
        z = torch.zeros(len(prompt), 4, 2, 2, 2)
        callback_on_step_end(self, 0, 0, {"latents": z})
        return types.SimpleNamespace(frames=np.zeros((len(prompt), 5, 8, 8, 3)))


@pytest.fixture
def pipe(monkeypatch):
    p = Pipe()
    monkeypatch.setattr(wan, "load_pipeline", lambda *a, **k: p)
    monkeypatch.setattr(wan, "ckpt_fp", lambda *a, **k: "fp")

    def write(path, frames, fps):
        with open(path + ".tmp.mp4", "wb") as f:
            f.write(b"mp4")
        os.replace(path + ".tmp.mp4", path)
    monkeypatch.setattr(wan, "write_mp4", write)
    return p


def run(tmp_path, n, prompts, *extra):
    f = tmp_path / f"prompts_{n}.txt"; f.write_text("\n".join(prompts) + "\n")
    out, vd = tmp_path / "m" / "record" / "videophy" / n / "gen", tmp_path / "m" / "results" / "videophy"
    rc = G.main(["--ckpt", str(tmp_path), "--prompts", str(f), "--out", str(out), "--videos_dir", str(vd), "--n_seeds", "1", "--seed0", "42", *extra])
    return rc, out, vd


def name(prompt, seed=42):
    return f"v{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:12]}_s{seed}.mp4"


def test_video_id_is_sha256_of_exact_prompt_text():
    assert VO.video_id("A ball falls.", 42) + ".mp4" == name("A ball falls.")
    assert VO.video_id("A ball falls.", 42) != VO.video_id("A ball falls", 42) and VO.video_id("a", 1) != VO.video_id("a", 2)


def test_nothing_video_like_under_out(pipe, tmp_path):
    rc, out, vd = run(tmp_path, "10", ["a ball falls", "a cup tips"])
    assert rc == 0 and sorted(os.listdir(vd)) == sorted([name("a ball falls"), name("a cup tips")])
    under = [os.path.join(d, x) for d, ds, fs in os.walk(out) for x in ds + fs]
    assert not [p for p in under if p.endswith((".mp4", ".avi", ".webm")) or os.path.basename(p) == "videos"]
    assert (out / "list.csv").exists() and (out / "gen_log.csv").exists() and (out / "gen_conf.json").exists()
    rows = list(csv.DictReader(open(out / "list.csv")))
    assert [os.path.normpath(os.path.join(out, r["video"])) for r in rows] == [str(vd / name("a ball falls")), str(vd / name("a cup tips"))]


def test_same_text_at_other_index_reuses_one_file(pipe, tmp_path):
    assert run(tmp_path, "344", ["first", "shared prompt", "third"])[0] == 0
    before = pipe.made[:]; vd = tmp_path / "m" / "results" / "videophy"
    t0 = os.path.getmtime(vd / name("shared prompt"))
    rc, out, _ = run(tmp_path, "10", ["shared prompt"])                       # 344 목록의 p01 = 10 목록의 p00
    assert rc == 0 and pipe.made == before and len(os.listdir(vd)) == 3 and os.path.getmtime(vd / name("shared prompt")) == t0
    assert [os.path.basename(r["video"]) for r in csv.DictReader(open(out / "list.csv"))] == [name("shared prompt")]


def test_different_text_at_same_index_gives_two_files(pipe, tmp_path):
    assert run(tmp_path, "344", ["alpha", "beta"])[0] == 0
    assert run(tmp_path, "10", ["alpha", "gamma"])[0] == 0                     # p01 의 글이 다름
    vd = tmp_path / "m" / "results" / "videophy"
    assert sorted(os.listdir(vd)) == sorted(name(x) for x in ("alpha", "beta", "gamma")) and pipe.made == ["alpha", "beta", "gamma"]


def test_other_videos_in_folder_are_kept_and_resume_skips(pipe, tmp_path):
    vd = tmp_path / "m" / "results" / "videophy"; vd.mkdir(parents=True)
    (vd / "other_s42.mp4").write_bytes(b"keep")
    (vd / name("done before")).write_bytes(b"done")
    rc, _, _ = run(tmp_path, "10", ["done before", "new one"])
    assert rc == 0 and pipe.made == ["new one"]
    assert (vd / "other_s42.mp4").read_bytes() == b"keep" and (vd / name("done before")).read_bytes() == b"done"
    n = len(pipe.made)
    assert run(tmp_path, "10", ["done before", "new one"])[0] == 0 and len(pipe.made) == n


def test_interrupt_then_same_command_resumes(pipe, tmp_path, monkeypatch):
    """일부러 끊고 같은 명령으로 다시 돌리면 끝난 영상은 건너뛰고 나머지만 만든다 (batch 2)."""
    real, n = wan.write_mp4, []

    def stop_third(path, frames, fps):
        n.append(path)
        if len(n) == 3:
            raise KeyboardInterrupt()
        real(path, frames, fps)
    monkeypatch.setattr(wan, "write_mp4", stop_third)
    prompts = ["one", "two", "three", "four"]
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, "10", prompts, "--batch_size", "2")
    vd = tmp_path / "m" / "results" / "videophy"
    assert sorted(os.listdir(vd)) == sorted([name("one"), name("two")])
    monkeypatch.setattr(wan, "write_mp4", real); pipe.made.clear()
    assert run(tmp_path, "10", prompts, "--batch_size", "2")[0] == 0
    assert pipe.made == ["three", "four"] and sorted(os.listdir(vd)) == sorted(name(x) for x in prompts)


def test_same_video_with_other_generation_condition_stops(pipe, tmp_path):
    assert run(tmp_path, "344", ["alpha"], "--nfe", "20")[0] == 0
    with pytest.raises(SystemExit, match="다른 생성 조건"):
        run(tmp_path, "10", ["alpha"], "--nfe", "10")
    assert run(tmp_path, "first1", ["beta"], "--nfe", "10")[0] == 0             # 이름이 겹치지 않으면 조건이 달라도 멈추지 않음


def test_without_videos_dir_keeps_old_layout(pipe, tmp_path):
    f = tmp_path / "p.txt"; f.write_text("alpha\n")
    assert G.main(["--ckpt", str(tmp_path), "--prompts", str(f), "--out", str(tmp_path / "g"), "--n_seeds", "1", "--seed0", "42"]) == 0
    assert os.listdir(tmp_path / "g" / "videos") == ["p00_s42.mp4"]
    assert [r["video"] for r in csv.DictReader(open(tmp_path / "g" / "list.csv"))] == ["videos/p00_s42.mp4"]


@pytest.mark.parametrize("rel", BODIES)
def test_shell_bodies_write_videos_only_to_results(rel):
    s = open(os.path.join(ROOT, rel), encoding="utf-8").read()
    assert "--videos_dir" in s and "sync_videos" not in s and not re.search(r"finish --out \S+ --results", s) and "/videos/*.mp4" not in s


def test_b9_vjs_reads_results_by_captions():
    s = open(os.path.join(ROOT, "shells/others/physical_aware/lora_loss_arms_body.sh"), encoding="utf-8").read()
    assert '--data_root "${RESULTS_DIR}" --list "${RECORD_DIR}/captions.csv"' in s


def test_physvid_vpfirst_filter_matches_read_prompts(tmp_path):
    s = open(os.path.join(ROOT, "shells/others/physical_aware/physvid.sh"), encoding="utf-8").read()
    prog = re.search(r"awk -v n=\"\$\{EVAL_SET#vpfirst\}\" '(.*?)' \"\$\{EP\}\"", s).group(1)
    assert "| head" not in s
    f = tmp_path / "p.txt"; f.write_text("a\n\n   \n  # note\n#x\n  b  \nc\nd\n")
    out = subprocess.run(["awk", "-v", "n=3", prog, str(f)], capture_output=True, text=True, check=True).stdout
    g = tmp_path / "q.txt"; g.write_text(out)
    assert [p for _, p in G.read_prompts(str(g))] == [p for _, p in G.read_prompts(str(f))][:3] == ["a", "b", "c"]


def test_bench_all_skips_only_dedicated_generators():
    s = open(os.path.join(ROOT, "shells/others/physical_aware/bench_all.sh"), encoding="utf-8").read()
    assert 'case "${m}" in wmreward|vjs_guidance) echo' in s and "vjs_draft" not in s


def test_check_shared_ignores_peers_writing_to_another_videos_dir(tmp_path):
    import csv, json
    from utils_local.common import video_out as VO
    rec = tmp_path / "rec"
    for arm, vd, nfe in (("a", "res_a", 20), ("b", "res_b", 30)):
        g = rec / arm / "gen"; g.mkdir(parents=True); (tmp_path / vd).mkdir()
        (g / "gen_conf.json").write_text(json.dumps({"nfe": nfe}))
        with open(g / "list.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video"]); w.writerow([os.path.relpath(tmp_path / vd / "v1_s42.mp4", g)])
    VO.check_shared(str(rec / "b" / "gen"), str(tmp_path / "res_b"), ["v1_s42"], {"nfe": 30}, "t")      # 다른 폴더: 멈추지 않음
    import pytest
    with pytest.raises(SystemExit):
        VO.check_shared(str(rec / "b" / "gen"), str(tmp_path / "res_a"), ["v1_s42"], {"nfe": 30}, "t")  # 같은 폴더·다른 조건: 멈춤
