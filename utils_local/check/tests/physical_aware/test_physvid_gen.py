"""PhysVid wrapper 시험. CPU, 가중치·공식 model 없음."""
import csv
import json
import os

import pytest

from utils_local.physical_aware import physvid_gen as P


class VLM:
    def __init__(self, bad=0):
        self.bad, self.calls = bad, 0

    def create_local_prompts(self, text, negative=False):
        self.calls += 1
        if self.bad > 0:
            self.bad -= 1
            return None
        return "A falls. B rises." if negative else [f"A falls. c{i}." for i in range(P.NUM_BLOCKS)]


def test_official_settings_match_config():
    y = open(os.path.join(P.OFFICIAL, "configs", "generate_config.yaml"), encoding="utf-8").read()
    for k, v in (("num_inference_steps", P.NFE), ("guidance_scale", P.CFG), ("num_blocks", P.NUM_BLOCKS), ("num_frame_per_block", P.FRAMES_PER_BLOCK)):
        assert f"{k}: {v}" in y
    assert "- 81\n- 3\n- 480\n- 832" in y and "- 21\n- 16\n- 60\n- 104" in y and P.official_negative().startswith("Unrealistic colors")


def test_negative_removes_sentences_shared_with_positive():
    assert P.negative_of("A falls. C.", "A falls. B rises.") == "B rises."
    assert P.negative_of("A falls.", "A falls.") == ""


def test_physicist_retries_bad_vlm_answers_and_stops():
    pos, neg, k = P.physicist(VLM(bad=2), "cap")
    assert k == 3 and len(pos) == len(neg) == P.NUM_BLOCKS and neg[0] == "B rises."
    with pytest.raises(SystemExit):
        P.physicist(VLM(bad=10 ** 6), "cap", tries=3)
    assert P.physicist(VLM(), "  ") == ([""] * P.NUM_BLOCKS, [""] * P.NUM_BLOCKS, 0)


def test_jsonl_drops_partial_last_line(tmp_path):
    f = tmp_path / "a.jsonl"; f.write_text('{"id": "p00", "caption": "x"}\n{"id": "p01", "cap')
    P.trim_partial(str(f)); assert f.read_text().count("\n") == 1 and list(P.read_jsonl(str(f))) == ["p00"]


def test_conf_mismatch_stops(tmp_path):
    p = str(tmp_path / "c.json"); P.check_conf(p, {"a": 1}); P.check_conf(p, {"a": 1})
    with pytest.raises(SystemExit):
        P.check_conf(p, {"a": 2})


def test_prompt_ids_follow_gen_rule(tmp_path):
    f = tmp_path / "p.txt"; f.write_text("# c\nfirst\n\nsecond\n")
    assert P.read_prompts(str(f)) == [("p00", "first"), ("p01", "second")]


def test_finish_copies_videos_and_writes_captions(tmp_path):
    g = tmp_path / "gen"; (g / "videos").mkdir(parents=True); (g / "videos" / "p00_s42.mp4").write_bytes(b"v")
    with open(g / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"]); w.writerow(["videos/p00_s42.mp4", "p00", 42, "cap, one"])
    a = P.parser().parse_args(["finish", "--out", str(g), "--results", str(tmp_path / "r"), "--captions", str(tmp_path / "rec" / "captions.csv")])
    assert P.cmd_finish(a) == 0 and (tmp_path / "r" / "p00_s42.mp4").read_bytes() == b"v"
    assert list(csv.reader(open(tmp_path / "rec" / "captions.csv"))) == [["video", "caption"], ["p00_s42.mp4", "cap, one"]]


def test_finish_stops_when_video_is_missing(tmp_path):
    g = tmp_path / "gen"; g.mkdir()
    (g / "list.csv").write_text("video,prompt_id,seed,prompt\nvideos/x.mp4,p00,42,c\n")
    a = P.parser().parse_args(["finish", "--out", str(g), "--results", str(tmp_path / "r"), "--captions", str(tmp_path / "c.csv")])
    with pytest.raises(SystemExit):
        P.cmd_finish(a)


def test_workspace_links_official_files(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path)); (tmp_path / "ours" / P.WAN_NAME).mkdir(parents=True)
    ws = P.workspace(str(tmp_path / "ours"))
    assert os.path.isfile(os.path.join(ws, "physvid", "models", "prompt_novideo.txt")) and os.path.isdir(os.path.join(ws, "wan_models", P.WAN_NAME))


def test_small_sizes_keep_official_frame_structure():
    assert P.latent_shape(480, 832) == (21, 16, 60, 104) and P.latent_shape(256, 448) == (21, 16, 32, 56)
    with pytest.raises(SystemExit):
        P.latent_shape(250, 448)


def test_videophy2_caption_ends_with_one_period(tmp_path):
    g = tmp_path / "gen"; (g / "videos").mkdir(parents=True); (g / "videos" / "a.mp4").write_bytes(b"v")
    (g / "list.csv").write_text("video,prompt_id,seed,prompt\nvideos/a.mp4,a,42,A ball falls.\n")
    a = P.parser().parse_args(["finish", "--out", str(g), "--results", str(tmp_path / "r"), "--captions", str(tmp_path / "c.csv"), "--caption_period", "1"])
    P.cmd_finish(a); assert list(csv.reader(open(tmp_path / "c.csv")))[1] == ["a.mp4", "A ball falls."]


def test_bench_prompts_use_own_official_captions(tmp_path):
    from utils_local.physical_aware import bench_plan as B
    A = os.path.join(P.ROOT, "examples", "assets", "physical_aware")
    p2 = B.write_prompts(os.path.join(A, "videophy2", "full.csv"), 590, str(tmp_path / "v")); pg = B.write_prompts(os.path.join(A, "phygenbench", "full.csv"), 160, str(tmp_path / "g"))
    r2, rg = list(csv.DictReader(open(p2))), list(csv.DictReader(open(pg)))
    assert len(r2) == 590 and r2[0]["id"].startswith("vp2_") and len(rg) == 160 and rg[0]["id"].startswith("pgb_")
    ev = list(csv.DictReader(open(tmp_path / "v" / "eval_captions.csv"))); assert len(ev) == 590 and ev[0]["id"] == r2[0]["id"]
    B.write_prompts(os.path.join(A, "videophy2", "online10.csv"), 2, str(tmp_path / "u"), "upsampled_caption")      # 긴 prompt 로 생성해도 평가 caption 은 공식 caption
    u, e = list(csv.DictReader(open(tmp_path / "u" / "prompts.csv"))), list(csv.DictReader(open(tmp_path / "u" / "eval_captions.csv")))
    assert len(u[0]["prompt"]) > len(e[0]["caption"])
    with pytest.raises(SystemExit):
        B.write_prompts(os.path.join(A, "videophy2", "online10.csv"), 11, str(tmp_path / "x"))
    with pytest.raises(SystemExit):                                           # 같은 폴더에 다른 prompt 를 섞지 않음
        B.write_prompts(os.path.join(A, "phygenbench", "online10.csv"), 10, str(tmp_path / "v"))


def test_finish_with_videos_dir_reads_only_current_list(tmp_path):
    g = tmp_path / "rec" / "10" / "gen"; g.mkdir(parents=True); r = tmp_path / "results"; r.mkdir()
    for n in ("va_s42.mp4", "vb_s42.mp4", "vother_s42.mp4"):
        (r / n).write_bytes(b"v")
    (g / "list.csv").write_text("video,prompt_id,seed,prompt\n../../../results/va_s42.mp4,p00,42,A\n../../../results/vb_s42.mp4,p01,42,B\n")
    assert P.main(["finish", "--out", str(g), "--videos_dir", str(r), "--captions", str(tmp_path / "c.csv")]) == 0
    assert list(csv.reader(open(tmp_path / "c.csv"))) == [["video", "caption"], ["va_s42.mp4", "A"], ["vb_s42.mp4", "B"]]
    assert sorted(os.listdir(r)) == ["va_s42.mp4", "vb_s42.mp4", "vother_s42.mp4"] and not (g / "videos").exists()
    (r / "vb_s42.mp4").unlink()
    with pytest.raises(SystemExit):
        P.main(["finish", "--out", str(g), "--videos_dir", str(r), "--captions", str(tmp_path / "c.csv")])


def test_finish_needs_videos_dir_or_results(tmp_path):
    (tmp_path / "list.csv").write_text("video,prompt_id,seed,prompt\n")
    with pytest.raises(SystemExit):
        P.main(["finish", "--out", str(tmp_path), "--captions", str(tmp_path / "c.csv")])


def test_gen_with_videos_dir_skips_finished_hash_names_and_keeps_out_clean(tmp_path, monkeypatch):
    from utils_local.common import video_out as VO
    monkeypatch.setattr(P, "gen_conf", lambda *a: {"nfe": 50, "prompts_fp": "x"}); monkeypatch.setattr(P, "official_negative", lambda *a: "neg")
    (tmp_path / "p.txt").write_text("A ball falls.\nA cup tips.\n")
    g = tmp_path / "rec" / "10" / "gen"; g.mkdir(parents=True); r = tmp_path / "results"; r.mkdir()
    with open(g / "local_prompts.jsonl", "w") as f:
        for i, c in enumerate(("A ball falls.", "A cup tips.")):
            f.write(json.dumps({"id": f"p{i:02d}", "caption": c, "pos": [], "neg": []}) + "\n")
    names = [VO.video_id(c, 42) + ".mp4" for c in ("A ball falls.", "A cup tips.")]
    for n in names + ["other_s42.mp4"]:
        (r / n).write_bytes(b"v")
    assert P.main(["gen", "--prompts", str(tmp_path / "p.txt"), "--ckpt", str(tmp_path / "x.pt"), "--wan_root", str(tmp_path), "--out", str(g), "--videos_dir", str(r)]) == 0
    assert not (g / "videos").exists() and [os.path.basename(x["video"]) for x in csv.DictReader(open(g / "list.csv"))] == names
    assert sorted(os.listdir(r)) == sorted(names + ["other_s42.mp4"])
