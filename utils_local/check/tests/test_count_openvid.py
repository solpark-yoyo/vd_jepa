"""OpenVid clip 세기 시험."""
from utils_local.check import count_openvid as C


def test_counts_only_clips_with_captions(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "a" / "x.mp4").write_bytes(b"v"); (tmp_path / "y.mp4").write_bytes(b"v")
    (tmp_path / "OpenVid-1M.csv").write_text('video,caption\nx.mp4,"a, b"\nz.mp4,c\n')
    vids = C.find_mp4(str(tmp_path))
    assert sorted(vids) == ["x.mp4", "y.mp4"] and C.count_captioned(str(tmp_path / "OpenVid-1M.csv"), set(vids)) == 1 and C.summary(2, 1)[1].endswith("1 개")


def test_select_filters_short_clips_and_is_repeatable(tmp_path):
    (tmp_path / "OpenVid-1M.csv").write_text("video,caption,frame\na.mp4,x,100\nb.mp4,y,40\nc.mp4,z,90\n")
    vids = {n: str(tmp_path / n) for n in ("a.mp4", "b.mp4", "c.mp4")}
    r1, r2 = C.select(str(tmp_path / "OpenVid-1M.csv"), vids, 81, 10), C.select(str(tmp_path / "OpenVid-1M.csv"), vids, 81, 10)
    assert r1 == r2 and sorted(v for v, _ in r1) == ["a.mp4", "c.mp4"] and len(C.select(str(tmp_path / "OpenVid-1M.csv"), vids, 81, 1)) == 1


def test_merge_scores_joins_any_shard_count(tmp_path):
    import json
    from utils_local.jepa_score import merge_scores as M
    (tmp_path / "scores_s0of2.jsonl").write_text(json.dumps({"id": "a", "score": 1.0}) + "\n" + '{"id": "bro')
    (tmp_path / "scores_s1of4.jsonl").write_text(json.dumps({"id": "b", "score": 2.0}) + "\n" + json.dumps({"id": "c", "score": None}) + "\n")
    (tmp_path / "l.csv").write_text("video\na\nb\n")
    assert M.main(["--dir", str(tmp_path), "--list", str(tmp_path / "l.csv")]) == 0
    assert [json.loads(x)["id"] for x in (tmp_path / "scores.jsonl").read_text().splitlines()] == ["a", "b"]
    (tmp_path / "l.csv").write_text("video\na\nb\nc\n")
    import pytest
    with pytest.raises(SystemExit):
        M.main(["--dir", str(tmp_path), "--list", str(tmp_path / "l.csv")])
