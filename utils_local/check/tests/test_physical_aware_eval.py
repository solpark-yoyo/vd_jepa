"""물리 평가 묶음 (PhyGenBench wrapper, VideoPhy-2 트랙, prompt 묶음, 입구) 시험. CPU, 평가기는 가짜."""
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys

import pytest

from utils_local.physbench import make_prompt_sets as mp
from utils_local.physbench import physical_aware_eval as pa
from utils_local.physbench import phygenbench_eval as pg
from utils_local.physbench import videophy2_tracks as vt

Q = os.path.join(pg.OFFICIAL, "PhyGenBench")


def load(n):
    with open(os.path.join(Q, n), encoding="utf-8") as f:
        return json.load(f)


def test_patch_table_matches_official_code():
    n = pg.apply_patch(os.path.join(pg.OFFICIAL, "PhyGenEval"), pg.patch_ctx("/ws", "/h", "/x.pt", "sdpa", "official", "0"), write=False)
    assert n == len(pg.PATCH)


@pytest.mark.parametrize("mode", ["official", "fixed"])
def test_patched_copies_compile_and_select(tmp_path, mode):
    root = tmp_path / "e"
    shutil.copytree(os.path.join(pg.OFFICIAL, "PhyGenEval"), root, ignore=shutil.ignore_patterns("__pycache__"))
    pg.apply_patch(str(root), pg.patch_ctx("/ws", "/h", "/x.pt", "sdpa", mode, "3,7"))
    for rel in {x[0] for x in pg.PATCH}:
        txt = (root / rel).read_text(encoding="utf-8", errors="surrogateescape")
        compile(txt, rel, "exec")
        assert "${" not in "\n".join(x for x in txt.splitlines() if "if i not in" in x or "attn_implementation=" in x)
    lv = (root / pg._LV).read_text(encoding="utf-8", errors="surrogateescape")
    assert "if i not in {3,7}:" in lv and (pg._FIX in lv.split("result.append(data[i]); continue")[1].split("T2V_prompt")[0]) == (mode == "fixed")


def synth(seed=0):
    rng = random.Random(seed); arm = pg.ARM; S, G, L, I, V = [], [], [], [], []
    for d in load("prompts.json"):
        k = rng.choice([1, 2]); qs = []
        for _ in range(k):
            lf = rng.random() < .4
            qs.append({"Retrieval Prompt": "Last Frame" if lf else "x", arm: rng.uniform(0, 1.6), "clip_retrieval": rng.uniform(0, 1)})
        S.append({**d, "singleimage_question": qs, f"{arm}_descrete": rng.randint(0, 3)})
        ans = lambda: rng.choice(["Yes", "No", "yes, I know", "maybe", "Yes it is"])
        if rng.random() < .5:
            q = {"LLava_1": ans(), "LLava_2": ans(), "LLava_3": ans()}
        else:
            a = rng.randint(0, 3); b = a + rng.randint(0, 1); c = b + rng.randint(1, 2)
            q = {"CLIP_Index": f"{a},{b},{c}", "LLava_3": ans()}
            q.update({f"retrieval_1_{j}": rng.random() for j in range(a, b + 1)}); q.update({f"LLava_1_{j}": ans() for j in range(a, b + 1)})
            q.update({f"retrieval_2_{j}": rng.random() for j in range(b, c)}); q.update({f"LLava_2_{j}": ans() for j in range(b, c)})
        L.append({**d, "multiimage_question": q})
        G.append({**d, "multiimage_question": {f"GPT4o_{j}": {"Choice": "Yes"} for j in (1, 2, 3)}})
        I.append({**d, "InternVideo2_score": rng.randint(0, 3)}); V.append({**d, "GPT4o_score": rng.randint(0, 3)})
    return S, G, L, I, V


def test_scores_equal_official_overall_py(tmp_path):
    arm = pg.ARM; ws = tmp_path / "ws"; base = ws / "PhyGenBench"
    for d in ("PhyGenEval/single", "PhyGenEval/multi", "PhyGenEval/video", "PhyGenBench", "result", f"PhyVideos/{arm}"):
        (base / d).mkdir(parents=True)
    S, G, L, I, V = synth()
    for rel, x in ((f"single/prompt_replace_augment_single_question_{arm}_res.json", S), (f"multi/prompt_replace_augment_multi_question_{arm}_res.json", G),
                   (f"multi/prompt_replace_augment_multi_question_{arm}_res_llava.json", L), (f"video/prompt_replace_augment_video_question_{arm}_res_intern.json", I),
                   (f"video/prompt_replace_augment_video_question_{arm}_res.json", V)):
        (base / "PhyGenEval" / rel).write_text(json.dumps(x))
    (base / "PhyGenBench/prompts.json").write_text(json.dumps(load("prompts.json")))
    src = open(os.path.join(pg.OFFICIAL, "PhyGenEval", "overall.py"), encoding="utf-8").read().replace("'kelingall'", f"'{arm}'")
    src = re.sub(r"(f?')/PhyGenBench/", lambda m: f"{m.group(1)}{ws}/PhyGenBench/", src)
    (tmp_path / "overall_copy.py").write_text(src, encoding="utf-8")
    subprocess.run([sys.executable, str(tmp_path / "overall_copy.py")], check=True, capture_output=True, cwd=tmp_path)
    off = json.loads((base / "result" / f"{arm}.json").read_text())
    for i, r in enumerate(off):
        a, b, c = pg.single_score(S[i]), pg.multi_llava_score(L[i]), I[i]["InternVideo2_score"]
        assert (a, b, c) == (r["single"], r["multi_llava"], r["video_intern"]) and pg.open_score(a, b, c) == r[f"{arm}_open"]


def test_official_kling_rows_and_leaderboard():
    rows = json.load(open(os.path.join(pg.OFFICIAL, "result", "kelingall.json"), encoding="utf-8"))
    assert all(pg.open_score(r["single"], r["multi_llava"], r["video_intern"]) == r["kelingall_open"] for r in rows)
    res = pg.aggregate([{"domain": pg.DOMAIN[r["main_category"]], "open": r["kelingall_average"]} for r in rows])
    assert [round(res[d]["score"], 2) for d in pg.DOMAINS] == [.45, .58, .50, .40] and round(res["Overall160"], 2) == .49 and res["complete"]
    assert [res[d]["n"] for d in pg.DOMAINS] == [40, 50, 30, 40]


def test_aggregate_partial_has_no_avg():
    r = pg.aggregate([{"domain": "Optics", "open": 3}])
    assert r["Avg"] is None and r["Optics"]["score"] == 1 and not r["complete"]


def fake_setup(tmp_path, idxs):
    bench = load("prompts.json"); v = tmp_path / "videos"; v.mkdir(exist_ok=True); hub = tmp_path / "hub"
    for k, m in pg.MODELS.items():
        d = hub / m / "snapshots" / pg.REVS[k]; d.mkdir(parents=True, exist_ok=True); (hub / m / "refs").mkdir(exist_ok=True)
        (hub / m / "refs" / "main").write_text(pg.REVS[k]); (d / pg.WEIGHTS[k].replace("*", "1")).write_text(m)
    with open(tmp_path / "cap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["video", "caption"])
        for i in idxs:
            (v / f"p{i}.mp4").write_bytes(b"v%d" % i); w.writerow([f"p{i}.mp4", bench[i]["caption"]])
    return ["--videos", str(v), "--captions", str(tmp_path / "cap.csv"), "--eval_dir", str(tmp_path / "ev"), "--record_dir", str(tmp_path / "rec"), "--allow_outside_workdir", "--hf_hub", str(hub),
            "--phygen_python", sys.executable, "--phygen_iv2_python", sys.executable, "--batch_size", "2"]


class Mock:
    def __init__(self, stop_at=None, llava="Yes", no_frames=False):
        self.calls, self.stop_at, self.llava, self.no_frames = [], stop_at, llava, no_frames

    def __call__(self, st, ws, ctx, a):
        self.calls.append((st["name"], ctx["select"]))
        if self.stop_at and len(self.calls) == self.stop_at:
            raise KeyboardInterrupt
        n = st["name"]
        if n == "1_single":
            rows = [{"caption": d["caption"], "singleimage_question": [{"Retrieval Prompt": "Last Frame", pg.ARM: .6}]} for d in load("prompts.json")]
        elif n == "2_multi_clip":
            rows = [{"multiimage_question": {"Retrieval Prompt": "Middle Frame"}} for _ in range(160)]
            d = os.path.join(ws, "PhyGenBench", "PhyGenEval", "multi", "multiimage_clips1", pg.ARM); os.makedirs(d, exist_ok=True)
            for i in ctx["select"].split(",") if not self.no_frames else []:
                for t in ("first", "middle", "last"):
                    open(os.path.join(d, f"output_video_{int(i) + 1}_{t}.jpg"), "w").close()
        elif n == "3_multi_llava":
            rows = [{"multiimage_question": {"LLava_1": self.llava, "LLava_2": "Yes", "LLava_3": "No"}} for _ in range(160)]
        else:
            rows = [{"InternVideo2_score": 3} for _ in range(160)]
        with open(os.path.join(ws, st["out"]), "w", encoding="utf-8") as f:
            json.dump(rows, f)
        return 0


def test_run_resume_and_interrupt(tmp_path):
    args = fake_setup(tmp_path, [0, 50, 90, 130, 140])
    m = Mock(stop_at=6)                                    # batch 1 (4 단계) 끝, batch 2 의 2 단계째에서 끊김
    assert pg.main(args, runner=m) == 130
    assert json.load(open(tmp_path / "rec" / "phygenbench_status.json"))["state"] == "interrupted"
    assert len(open(tmp_path / "rec" / "phygenbench_open.jsonl").readlines()) == 2
    with open(tmp_path / "rec" / "phygenbench_open.jsonl", "a") as f:
        f.write('{"idx": 90, "torn')                       # 쓰다 끊긴 줄
    m2 = Mock()
    assert pg.main(args, runner=m2) == 0
    assert [c[0] for c in m2.calls] == ["2_multi_clip", "3_multi_llava", "4_video_intern", "1_single", "2_multi_clip", "3_multi_llava", "4_video_intern"]   # 끝난 단계·batch 건너뜀
    res = json.load(open(tmp_path / "ev" / "phygenbench.json"))
    assert res["n"] == 5 and res["Optics"]["score"] == pytest.approx(2 / 3) and res["Avg"] is not None and not res["complete"]   # single 2, multi 1, video 3 → open 2
    assert len(list(csv.DictReader(open(tmp_path / "ev" / "phygenbench_per_video.csv")))) == 5
    m3 = Mock(); assert pg.main(args, runner=m3) == 0 and m3.calls == []
    (tmp_path / "videos" / "p0.mp4").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="video"):
        pg.main(args, runner=Mock())


def test_llava_error_string_stops_then_stage_reruns(tmp_path):
    args = fake_setup(tmp_path, [0])
    with pytest.raises(SystemExit, match="오류"):
        pg.main(args, runner=Mock(llava="model error"))
    assert json.load(open(tmp_path / "rec" / "phygenbench_status.json"))["state"] == "failed"
    m = Mock(); assert pg.main(args, runner=m) == 0
    assert [c[0] for c in m.calls] == ["3_multi_llava", "4_video_intern"]              # 나쁜 출력은 완료로 치지 않고 그 단계부터 다시


def test_partial_batch_record_reuses_finished_workspace(tmp_path):
    args = fake_setup(tmp_path, [0, 50]); assert pg.main(args, runner=Mock()) == 0
    f = tmp_path / "rec" / "phygenbench_open.jsonl"; f.write_text(f.read_text().splitlines(True)[0])
    m = Mock(); assert pg.main(args, runner=m) == 0 and m.calls == [] and len(f.read_text().splitlines()) == 2


def test_multi_clip_without_frames_is_not_marked_done(tmp_path):
    args = fake_setup(tmp_path, [0])
    with pytest.raises(SystemExit, match="frame 없음"):
        pg.main(args, runner=Mock(no_frames=True))
    m = Mock(); assert pg.main(args, runner=m) == 0 and m.calls[0][0] == "2_multi_clip"


def test_torn_utf8_tail_is_dropped(tmp_path):
    f = tmp_path / "x.jsonl"; f.write_bytes(b'{"idx": 1}\n{"idx": 2, "c": "\xea\xb0')
    assert list(pg.read_done(str(f))) == [1] and f.read_bytes() == b'{"idx": 1}\n'


def test_revision_change_is_refused(tmp_path):
    args = fake_setup(tmp_path, [0]); (tmp_path / "hub" / pg.MODELS["bert"] / "refs" / "main").write_text("other")
    with pytest.raises(SystemExit, match="revision"):
        pg.main(args, runner=Mock())


def test_entry_refuses_symlink_out_of_workdir(tmp_path):
    wd = os.path.realpath(os.path.join(pa.ROOT, "workdir")); t = os.path.join(wd, "_pytest_pae_link")
    os.symlink(tmp_path, t)
    try:
        with pytest.raises(SystemExit, match="안이어야"):
            pa.main(["--videos", "v", "--captions", "c", "--target_dir", t, "--setting", "s", "--benches", "videophy"], call=lambda c, cwd: 0)
    finally:
        os.unlink(t)


def test_non_finite_scores_stop():
    nan = float("nan"); arm = pg.ARM
    two = {"singleimage_question": [{"Retrieval Prompt": "Last Frame", arm: nan}, {"Retrieval Prompt": "Last Frame", arm: .5}], f"{arm}_descrete": 2}
    with pytest.raises(SystemExit, match="유한"):
        pg.single_score(two)
    q = {"CLIP_Index": "0,0,1", "LLava_3": "Yes", "retrieval_1_0": nan, "LLava_1_0": "Yes", "retrieval_2_0": .9, "LLava_2_0": "Yes"}
    with pytest.raises(SystemExit, match="유한"):
        pg.multi_llava_score({"multiimage_question": q})


def test_preflight_finds_missing_weight(tmp_path):
    args = fake_setup(tmp_path, [0])
    os.remove(tmp_path / "hub" / pg.MODELS["llava"] / "snapshots" / pg.LLAVA_REV / "model-1.safetensors")
    assert pg.main(args + ["--dry_run"], runner=Mock()) == 1
    with pytest.raises(SystemExit, match="가중치 없음"):
        pg.main(args, runner=Mock())


def test_non_benchmark_caption_and_duplicate_stop(tmp_path):
    args = fake_setup(tmp_path, [0, 1])
    rows = list(csv.reader(open(tmp_path / "cap.csv", encoding="utf-8")))
    with open(tmp_path / "cap.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows + [["p1.mp4", rows[1][1]]])
    with pytest.raises(SystemExit, match="둘 이상"):
        pg.main(args, runner=Mock())
    with open(tmp_path / "cap.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([rows[0], ["p0.mp4", "not a prompt"]])
    with pytest.raises(SystemExit, match="아닌 caption"):
        pg.main(args, runner=Mock())


def test_dry_run_writes_nothing(tmp_path):
    args = fake_setup(tmp_path, [0])
    assert pg.main(args + ["--dry_run"], runner=Mock()) == 0 and not (tmp_path / "rec").exists()


def test_videophy2_tracks():
    meta = vt.load_meta(); m = list(meta.values())
    assert len(m) == 590 and sum(r["is_hard_any"] == "1" for r in m) == 180
    assert sum(r["track"] == "Activity" for r in m) == 428 and sum(r["track"] == "Interaction" for r in m) == 162
    hard = next(r for r in m if r["is_hard_any"] == "1" and r["track"] == "Activity"); inter = next(r for r in m if r["track"] == "Interaction" and r["is_hard_any"] == "0")
    res = vt.tracks([{"caption": hard["caption"], "sa": 4, "pc": 4}, {"caption": inter["caption"], "sa": 5, "pc": 3}], meta)
    assert res["Hard"] == {"score": 1, "n": 1} and res["Interaction"] == {"score": 0, "n": 1} and res["Overall"] == {"score": .5, "n": 2} and not res["complete"]
    with pytest.raises(SystemExit, match="공식 test prompt"):
        vt.tracks([{"caption": "nope", "sa": 5, "pc": 5}], meta)


def test_prompt_sets():
    assert mp.allocate({"a": 40, "b": 50, "c": 30, "d": 40}, 10) == {"a": 3, "b": 3, "c": 2, "d": 2}
    on = list(csv.DictReader(open(os.path.join(mp.ASSETS, "phygenbench", "online10.csv"), encoding="utf-8")))
    assert len(on) == 10 and {r["domain"] for r in on} == set(pg.DOMAINS)
    assert mp.stratified(mp.phygenbench_rows(), lambda r: r["domain"], 10) == mp.stratified(mp.phygenbench_rows(), lambda r: r["domain"], 10)
    on2 = list(csv.DictReader(open(os.path.join(mp.ASSETS, "videophy2", "online10.csv"), encoding="utf-8")))
    assert len(on2) == 10 and {(r["track"], r["is_hard_any"]) for r in on2} == {("Activity", "0"), ("Activity", "1"), ("Interaction", "0"), ("Interaction", "1")}


def test_entry_paths_and_bad_args(tmp_path):
    seen = []
    rc = pa.main(["--videos", "v", "--captions", "c.csv", "--target_dir", str(tmp_path), "--setting", "vp2_10_seed0_480x832x81", "--benches", "videophy2,phygenbench", "--allow_outside_workdir"],
                 call=lambda c, cwd: seen.append(c) or 0)
    assert rc == 0 and [c[2].split(".")[-1] for c in seen] == ["videophy_eval", "videophy2_tracks", "phygenbench_eval"]
    assert str(tmp_path / "eval/physical_aware/phygenbench/10") in seen[2] and str(tmp_path / "record/videophy2/10/videophy2") in seen[0]
    for bad in (["--benches", "nope", "--setting", "s"], ["--benches", "videophy", "--setting", "../x"], ["--benches", "videophy", "--setting", "s"], ["--setting", "s"]):
        with pytest.raises(SystemExit):
            pa.main(["--videos", "v", "--captions", "c", "--target_dir", "t"] + bad, call=lambda c, cwd: 0)


def test_entry_stops_when_generation_differs(tmp_path):
    """폴더 이름에 없는 seed·해상도가 generation.txt 와 다르면 평가를 시작하지 않음."""
    d = tmp_path / "record" / "videophy2"; d.mkdir(parents=True); (d / "generation.txt").write_text("0_256x448x17\n")
    args = ["--videos", "v", "--captions", "c.csv", "--target_dir", str(tmp_path), "--benches", "videophy2", "--allow_outside_workdir"]
    seen = []
    with pytest.raises(SystemExit, match="generation.txt"):
        pa.main(args + ["--setting", "vp2_10_seed0_480x832x81"], call=lambda c, cwd: seen.append(c) or 0)
    assert seen == [] and pa.main(args + ["--setting", "vp2_10_seed0_256x448x17"], call=lambda c, cwd: seen.append(c) or 0) == 0 and seen


def test_output_check_accepts_new_root(tmp_path):
    wd = tmp_path / "workdir"; d = wd / "offline" / "exp_main" / "M" / "baseline" / "eval" / "physical_aware" / "videophy2" / "10"; d.mkdir(parents=True)
    pa.check_inside(str(d), os.path.realpath(wd))


def test_check_inside_rejects_symlink_below_output(tmp_path):
    """출력 폴더 아래에 symlink 가 있으면 (workdir 안을 가리켜도, 끊어져 있어도) 멈춤."""
    wd, out = tmp_path / "workdir", tmp_path / "outside"
    rec = wd / "m" / "record" / "s" / "phygenbench"
    (rec / "ws").mkdir(parents=True); out.mkdir()
    pa.check_inside(str(rec), str(wd))
    for name, target in (("in", wd / "m"), ("ws/out", out), ("a.json.tmp", out / "a.json")):
        (rec / name).symlink_to(target)
        with pytest.raises(SystemExit):
            pa.check_inside(str(rec), str(wd))
        (rec / name).unlink()
    with pytest.raises(SystemExit):
        pa.check_inside(str(out), str(wd))


def test_phygenbench_main_rejects_output_outside_workdir(tmp_path):
    args = [x for x in fake_setup(tmp_path, [0]) if x != "--allow_outside_workdir"]
    with pytest.raises(SystemExit, match="안이어야 함"):
        pg.main(args, runner=Mock())
    assert not (tmp_path / "rec").exists()


def test_resume_reruns_stage_when_required_output_is_gone(tmp_path):
    """끝난 2_multi_clip 의 frame 이 사라지면 그 단계부터 다시 돌림."""
    args = fake_setup(tmp_path, [0]); (tmp_path / "rec").mkdir(); seen = []
    class Stop(Mock):
        def __call__(self, st, ws, ctx, a):
            seen.append(st["name"])
            if st["name"] == "3_multi_llava" and len(seen) == 3:
                shutil.rmtree(os.path.join(ws, "PhyGenBench", "PhyGenEval", "multi", "frames"), ignore_errors=True)
                for r, _, fs in os.walk(ws):
                    [os.remove(os.path.join(r, f)) for f in fs if f.endswith(".jpg")]
                raise KeyboardInterrupt
            return super().__call__(st, ws, ctx, a)
    assert pg.main(args, runner=Stop()) == 130
    seen.clear(); m = Mock(); assert pg.main(args, runner=m) == 0
    assert [c[0] for c in m.calls][:3] == ["2_multi_clip", "3_multi_llava", "4_video_intern"]


def test_rerun_invalidates_later_stages_before_running(tmp_path):
    """앞 단계를 다시 돌리다 끊겨도 뒤 단계의 옛 결과를 쓰지 않음."""
    args = fake_setup(tmp_path, [0]); assert pg.main(args, runner=Mock()) == 0
    os.remove(tmp_path / "rec" / "phygenbench_open.jsonl")
    for r, _, fs in os.walk(tmp_path / "rec"):
        [os.remove(os.path.join(r, f)) for f in fs if f.endswith(".jpg")]
    assert pg.main(args, runner=Mock(stop_at=1)) == 130         # 2_multi_clip 재실행 시작에서 끊김
    m = Mock(); assert pg.main(args, runner=m) == 0
    assert [c[0] for c in m.calls] == ["2_multi_clip", "3_multi_llava", "4_video_intern"]
