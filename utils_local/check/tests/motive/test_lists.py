"""motive.lists: 가짜 OpenVid csv + 빈 mp4 (있는지만 봄) → keyword 배정, query 를 pool 에서 뺌, 결정적 순서, 모자란 type 은 오류."""
import csv
import hashlib
import json

import pytest

from utils_local.motive import lists as LS

HEAD = ["video", "caption", "aesthetic score", "motion score", "temporal consistency score", "camera motion", "frame", "fps", "seconds"]
ROWS = [
    ("b1.mp4", "A red ball bounces on the floor.", 6),
    ("b2.mp4", "Kids bouncing on a trampoline.", 6),
    ("b3.mp4", "A rubber ball BOUNCED twice.", 6),
    ("s1.mp4", "A top is spinning on a table.", 6),
    ("s2.mp4", "The wheel rotates slowly.", 6),
    ("s3.mp4", "Fresh spinach in a bowl.", 6),               # spinach 는 spin 이 아님
    ("x1.mp4", "A ball bouncing and spinning.", 6),          # 두 type 에 맞음 → 앞 type 에서 쓰이면 뒤에서 못 씀
    ("short.mp4", "A ball bounces.", 3),                     # 짧음
    ("gone.mp4", "A ball bounces.", 6),                      # 파일 없음
    ("h1.mp4", "Rolling hills under the sky.", 6),           # roll 아님 (전치사 없음)
    ("p1.mp4", "A man talks in a room.", 6),
    ("p2.mp4", "A cat sleeps.", 6),
    ("p3.mp4", "A car on the road.", 6),
]


def _make(tmp, rows=ROWS):
    vr = tmp / "vids"; vr.mkdir(exist_ok=True)
    for v, _, _ in rows:
        if v != "gone.mp4":
            (vr / v).write_bytes(b"")
    cp = tmp / "ov.csv"
    with open(cp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEAD)
        for v, c, s in rows:
            w.writerow([v, c, 5, 1, 0.9, "static", s * 16, 16, s])
    return cp, vr


def _run(cp, vr, out, k=2, n_pool=0, types="bounce,spin", extra=()):
    return LS.main(["--csv", str(cp), "--video_root", str(vr), "--n_pool", str(n_pool), "--n_per_type", str(k), "--types", types,
                    "--min_seconds", "5.0625", "--out_dir", str(out)] + list(extra))


def _rows(p):
    return list(csv.DictReader(open(p)))


def test_keywords():
    assert LS.match("It bounced off", "bounce") == "bounced"
    assert LS.match("fresh spinach", "spin") is None and LS.match("it spun", "spin") == "spun"
    assert LS.match("rolling hills", "roll") is None and LS.match("a ball rolls down the ramp", "roll") == "rolls down"
    assert LS.match("in the fall season", "free_fall") is None and LS.match("leaves falling from a tree", "free_fall") == "falling from"
    assert LS.match("a balloon floating", "float") == "floating"
    assert set(LS.KEYWORDS) == {"compress", "bounce", "roll", "explode", "float", "free_fall", "slide", "spin", "stretch", "swing"}


def test_assign_exclude_deterministic(tmp_path):
    cp, vr = _make(tmp_path)
    assert _run(cp, vr, tmp_path / "o") == 0
    q = _rows(tmp_path / "o" / "queries.csv"); p = _rows(tmp_path / "o" / "pool.csv")
    key = lambda v: hashlib.sha256(v.encode()).hexdigest()
    bounce = sorted(["b1.mp4", "b2.mp4", "b3.mp4", "x1.mp4"], key=key)[:2]
    assert [r["video"] for r in q if r["motion_type"] == "bounce"] == bounce
    used = set(bounce)
    spin = [v for v in sorted(["s1.mp4", "s2.mp4", "x1.mp4"], key=key) if v not in used][:2]
    assert [r["video"] for r in q if r["motion_type"] == "spin"] == spin
    assert all(r["id"] == r["video"][:-4] for r in q + p)
    qv = {r["video"] for r in q}
    pv = [r["video"] for r in p]
    assert not qv & set(pv) and "short.mp4" not in pv and "gone.mp4" not in pv
    elig = {v for v, _, s in ROWS if s >= 5.0625 and v != "gone.mp4"}
    assert pv == sorted(elig - qv, key=key)                                   # pool = 나머지 전부 (sha 순서)
    js = json.load(open(tmp_path / "o" / "lists.json"))
    assert js["counts"]["queries"] == 4 and js["counts"]["pool"] == len(pv) and len(js["csv_sha256"]) == 64
    # 다시 = 아무것도 안 함; 다른 폴더에 돌려도 같은 내용
    m0 = (tmp_path / "o" / "pool.csv").stat().st_mtime_ns
    assert _run(cp, vr, tmp_path / "o") == 0 and (tmp_path / "o" / "pool.csv").stat().st_mtime_ns == m0
    assert _run(cp, vr, tmp_path / "o2") == 0
    assert (tmp_path / "o2" / "queries.csv").read_bytes() == (tmp_path / "o" / "queries.csv").read_bytes()
    with pytest.raises(SystemExit):                                           # 설정이 다름 → 멈춤
        _run(cp, vr, tmp_path / "o", n_pool=2)
    assert _run(cp, vr, tmp_path / "o3", n_pool=2) == 0
    assert [r["video"] for r in _rows(tmp_path / "o3" / "pool.csv")] == pv[:2]


def test_short_type(tmp_path):
    cp, vr = _make(tmp_path)
    with pytest.raises(SystemExit):
        _run(cp, vr, tmp_path / "o", k=4, types="bounce,spin")               # bounce 4 는 되지만 spin 이 모자람
    assert not (tmp_path / "o" / "lists.json").exists()
    assert _run(cp, vr, tmp_path / "o", k=4, types="bounce,spin", extra=["--allow_short", "1"]) == 0
    js = json.load(open(tmp_path / "o" / "lists.json"))
    assert js["short"] == {"spin": 2} and js["counts"]["per_type"] == {"bounce": 4, "spin": 2}
    with pytest.raises(SystemExit):
        _run(cp, vr, tmp_path / "p", k=1, n_pool=100, types="bounce")          # pool 모자람


def test_dup_stem(tmp_path):
    rows = ROWS[:3] + [("sub/b1.mp4", "A ball bounces.", 6)]
    vr = tmp_path / "vids"; (vr / "sub").mkdir(parents=True)
    cp, vr = _make(tmp_path, rows)
    with pytest.raises(SystemExit):
        _run(cp, vr, tmp_path / "o", k=1, types="bounce")


def test_review_md_and_query_fixed(tmp_path):
    cp, vr = _make(tmp_path)
    assert _run(cp, vr, tmp_path / "o") == 0
    md = (tmp_path / "o" / "queries_review.md").read_text()
    assert "## bounce (2)" in md and "## spin (2)" in md and "**" in md and "Veo-3" in md
    js = json.load(open(tmp_path / "o" / "lists.json"))
    assert js["query_source"].startswith("keyword") and "미검수" in js["query_source"]
    # 사람이 검수한 목록: keyword 와 무관한 clip 도 쓰고, pool 에서 뺌
    fx = tmp_path / "fixed.csv"
    with open(fx, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "video", "motion_type"])
        w.writerows([["s1", "s1.mp4", "spin"], ["p1", "p1.mp4", "bounce"], ["b1", "b1.mp4", "bounce"], ["s2", "s2.mp4", "spin"]])
    assert _run(cp, vr, tmp_path / "f", extra=["--query_fixed", str(fx)]) == 0
    q = _rows(tmp_path / "f" / "queries.csv"); p = _rows(tmp_path / "f" / "pool.csv")
    assert [(r["id"], r["motion_type"]) for r in q] == [("p1", "bounce"), ("b1", "bounce"), ("s1", "spin"), ("s2", "spin")]   # --types 순서, 안은 csv 순서
    assert [r["keyword"] for r in q] == ["fixed", "bounces", "spinning", "rotates"]
    assert not {r["id"] for r in q} & {r["id"] for r in p} and "b2" in {r["id"] for r in p}
    assert json.load(open(tmp_path / "f" / "lists.json"))["query_source"].startswith("fixed")
    with pytest.raises(SystemExit):                                          # 다른 query 목록으로 같은 폴더 → 멈춤
        _run(cp, vr, tmp_path / "o", extra=["--query_fixed", str(fx)])
    bad = tmp_path / "bad.csv"
    with open(bad, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "video", "motion_type"]); w.writerows([["s1", "s1.mp4", "roll"]])
    with pytest.raises(SystemExit):                                          # --types 밖 유형
        _run(cp, vr, tmp_path / "g", extra=["--query_fixed", str(bad)])
    with pytest.raises(SystemExit):                                          # 유형별 수 모자람 (allow_short 0)
        _run(cp, vr, tmp_path / "h", k=3, extra=["--query_fixed", str(fx)])


def test_outputs_sha_edit_stops(tmp_path):
    """lists.json 에 산출물 sha256 → 다시 돌릴 때 목록을 편집·손상했으면 멈춤 (Codex r2)."""
    cp, vr = _make(tmp_path)
    assert _run(cp, vr, tmp_path / "o") == 0
    js = json.load(open(tmp_path / "o" / "lists.json"))
    assert set(js["outputs"]) == {"queries.csv", "pool.csv", "queries_review.md"}
    with open(tmp_path / "o" / "pool.csv", "a") as f:
        f.write("zz,zz.mp4,x\n")
    with pytest.raises(SystemExit):
        _run(cp, vr, tmp_path / "o")
    (tmp_path / "o" / "queries_review.md").unlink()
    with pytest.raises(SystemExit):
        _run(cp, vr, tmp_path / "o")


def test_out_path_restricted(tmp_path, monkeypatch):
    cp, vr = _make(tmp_path)
    monkeypatch.setenv("MOTIVE_ALLOW_OUT", str(tmp_path / "ok"))
    with pytest.raises(SystemExit, match="밖"):
        _run(cp, vr, tmp_path / "o")
    assert _run(cp, vr, tmp_path / "ok" / "o") == 0
