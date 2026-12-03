"""[motive] vp2_retry CPU 시험 (가짜 평가기): 파싱 실패 (0) 영상만 record 에서 지우고 다시 평가 · 최대 횟수 · 남은 목록 기록."""
import csv
import json
import os

from utils_local.motive import vp2_retry as VR

FAKE = "utils_local.check.tests.motive.vp2_fake_eval"


def setup(tmp_path, names):
    v = tmp_path / "videos"; v.mkdir()
    for n in names:
        (v / n).write_bytes(b"x")
    cap = tmp_path / "captions.csv"
    with open(cap, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption"]); w.writerows([[n, "c"] for n in names])
    ev, rec = tmp_path / "eval", tmp_path / "rec"
    args = ["--bench", "videophy2", "--videos", str(v), "--captions", str(cap), "--ckpt", "x", "--eval_dir", str(ev), "--record_dir", str(rec)]
    return ev, rec, args


def test_retry_fixes_flaky_and_reports_hard(tmp_path):
    ev, rec, args = setup(tmp_path, ["ok_s0.mp4", "flaky_s0.mp4", "hard_s0.mp4"])
    assert VR.main(["--max_retry", "2", "--eval_module", FAKE, "--"] + args) == 0
    bad = VR.bad_videos(str(ev / "videophy2_per_video.csv"))
    assert bad == {"sa": {"hard_s0.mp4"}, "pc": {"hard_s0.mp4"}}                  # flaky 는 다시 평가해 고쳐짐
    calls = json.load(open(rec / "fake_calls.json"))
    assert calls[f"sa:{tmp_path / 'videos' / 'ok_s0.mp4'}"] == 1                    # 성한 영상은 다시 재지 않음
    assert calls[f"sa:{tmp_path / 'videos' / 'hard_s0.mp4'}"] == 3                  # 1 + 2 번 다시
    j = json.load(open(rec / "videophy2_retry.json"))
    assert j["still_bad"] == ["hard_s0.mp4"] and len(j["history"]) == 3
    removed = list(csv.reader(open(rec / "videophy2_retry_removed.csv")))
    assert {os.path.basename(r[3]) for r in removed} == {"flaky_s0.mp4", "hard_s0.mp4"}


def test_no_failure_single_call(tmp_path):
    ev, rec, args = setup(tmp_path, ["ok_s0.mp4"])
    assert VR.main(["--eval_module", FAKE, "--"] + args) == 0
    assert json.load(open(rec / "videophy2_retry.json"))["still_bad"] == []
    assert not (rec / "videophy2_retry_removed.csv").exists()


def test_old_valid_rows_removed(tmp_path):
    """sa 는 유효 (4) 이고 pc 만 실패한 줄 + 같은 영상의 옛 유효 pc 줄이 남아 있어도, 실패 task 의 줄을 모두 지우고 다시 잼."""
    ev, rec, args = setup(tmp_path, ["flaky_s0.mp4"])
    rec.mkdir()
    vp = str(tmp_path / "videos" / "flaky_s0.mp4")
    with open(rec / "videophy2_pc.csv", "w", newline="") as f:             # 옛 유효 줄 뒤에 실패 줄 (videophy_eval 은 0 도 유효로 봄)
        csv.writer(f).writerows([["", "videopath", "caption", "score"], ["0", vp, "c", "3.0"], ["1", vp, "c", "0.0"]])
    ev.mkdir()
    with open(ev / "videophy2_per_video.csv", "w", newline="") as f:
        csv.writer(f).writerows([["video", "caption", "sa", "pc"], ["flaky_s0.mp4", "c", "4", "0"]])
    n = VR.invalidate(str(rec), {"sa": set(), "pc": {"flaky_s0.mp4"}})
    assert n == 2 and list(csv.reader(open(rec / "videophy2_pc.csv"))) == [["", "videopath", "caption", "score"]]
