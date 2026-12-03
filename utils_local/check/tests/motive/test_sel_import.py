"""[motive] sel_import CPU 시험: 복사 (원본 불변·byte 동일·이어 하기·다른 선택 멈춤)·확인 (rule·window·sha·pool)·합집합."""
import csv
import json
import os

import pytest

from utils_local.motive import sel_import as SI

COLS = ["id", "video", "caption"]


def wcsv(p, head, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        csv.writer(f).writerows([head] + rows)
    return str(p)


def sel(tmp_path, arm, ids, pool, **kw):
    d = tmp_path / "src" / arm; cs = wcsv(d / "selected.csv", ["id", "rank"], [[i, k] for k, i in enumerate(ids)])
    rule, name = SI.RULES[arm]
    rec = {"rule": rule, "name": name, "K": len(ids), "inputs": {"pool_list": SI.sha(pool)}, "fingerprint": "f", "outputs": {"selected.csv": SI.sha(cs)}, **kw}
    if arm.endswith("_ftwin") and "window" not in rec:
        rec["window"] = {"name": "ft"}
    (d / "selection.json").write_text(json.dumps(rec)); return str(d)


def setup(tmp_path):
    (tmp_path / "v").mkdir(); (tmp_path / "meta").mkdir()
    for i in range(8):
        (tmp_path / "v" / f"p{i}.mp4").write_bytes(b"v%d" % i)
        (tmp_path / "meta" / f"p{i}.json").write_text(json.dumps({"id": f"p{i}", "video": f"p{i}.mp4", "src": {"sha256": SI.sha(tmp_path / "v" / f"p{i}.mp4")}}))
    return wcsv(tmp_path / "pool_valid.csv", COLS, [[f"p{i}", f"p{i}.mp4", f"c {i}, x"] for i in range(8)])


def copy(arm, src, pool, out):
    return SI.main(["copy", "--arm", arm, "--src", src, "--pool_list", pool, "--out_dir", str(out),
                    "--video_root", os.path.join(os.path.dirname(pool), "v"), "--ref_meta", os.path.join(os.path.dirname(pool), "meta")])


def test_copy_and_union(tmp_path):
    pool = setup(tmp_path); r, m = sel(tmp_path, "random", ["p5", "p1"], pool), sel(tmp_path, "motive", ["p1", "p3"], pool)
    before = {f: (open(os.path.join(r, f), "rb").read(), os.stat(os.path.join(r, f)).st_mtime_ns) for f in os.listdir(r)}
    o = tmp_path / "new" / "random"
    assert copy("random", r, pool, o) == 0 and copy("motive", m, pool, tmp_path / "new" / "motive") == 0
    assert all((o / f).read_bytes() == b for f, (b, _) in before.items())
    assert {f: (open(os.path.join(r, f), "rb").read(), os.stat(os.path.join(r, f)).st_mtime_ns) for f in os.listdir(r)} == before   # 원본 불변
    j = json.load(open(o / "sel_import.json")); assert j["src"] == os.path.realpath(r) and j["res_dependent"] is False
    assert json.load(open(tmp_path / "new" / "motive" / "sel_import.json"))["res_dependent"] is True
    assert copy("random", r, pool, o) == 0                                                  # 이어 하기
    u = tmp_path / "u" / "union.csv"
    ua = ["union", "--sel", str(o), "--sel", str(tmp_path / "new" / "motive"), "--pool_list", pool, "--out", str(u)]
    assert SI.main(ua) == 0
    rows = list(csv.DictReader(open(u))); assert [x["id"] for x in rows] == ["p1", "p3", "p5"] and rows[0]["caption"] == "c 1, x"   # pool 순서·열 그대로
    (o / "selected.csv").write_text("id\np2\n")
    for bad in (lambda: copy("random", r, pool, o), lambda: SI.main(ua), lambda: copy("random", r, pool, r)):
        with pytest.raises(SystemExit):
            bad()


def test_copy_checks(tmp_path):
    pool = setup(tmp_path); out = tmp_path / "o"
    ok = sel(tmp_path, "voe_ftwin", ["p1"], pool)
    for arm, src in (("full_ft", ok), ("voe_surprise", ok), ("motive", ok), ("random", str(tmp_path / "none"))):
        with pytest.raises(SystemExit):
            copy(arm, src, pool, out)
    for kw in ({"window": {"name": "center"}}, {"inputs": {"pool_list": "x"}}, {"K": 2}, {"outputs": {"selected.csv": "x"}}):
        with pytest.raises(SystemExit):
            copy("voe_ftwin", sel(tmp_path, "voe_ftwin", ["p1"], pool, **kw), pool, out)
    for ids in (["zz"], ["p1", "p1"], []):
        with pytest.raises(SystemExit):
            copy("random", sel(tmp_path, "random", ids, pool), pool, out)
    assert not out.exists()
    out.mkdir(); (out / "selection.json").write_text("{}")                                   # 이 key 에서 직접 고른 선택을 덮지 않음
    with pytest.raises(SystemExit, match="다른 선택"):
        copy("random", sel(tmp_path, "random", ["p1"], pool), pool, out)


def test_content_check(tmp_path):
    pool = setup(tmp_path); r = sel(tmp_path, "random", ["p1"], pool); v, m = tmp_path / "v" / "p7.mp4", tmp_path / "meta" / "p7.json"
    keep = v.read_bytes(), m.read_text()
    for f, x in ((v, b"changed"), (m, b"{}"), (m, json.dumps({"id": "p6", "video": "p6.mp4", "src": {"sha256": SI.sha(v)}}).encode())):   # 고르지 않은 pool clip 이라도
        f.write_bytes(x)
        with pytest.raises(SystemExit, match="확인 실패"):
            copy("random", r, pool, tmp_path / "o")
        v.write_bytes(keep[0]); m.write_text(keep[1])
    for f in (v, m):
        f.rename(str(f) + ".x")
        with pytest.raises(SystemExit, match="확인 실패"):
            copy("random", r, pool, tmp_path / "o")
        os.rename(str(f) + ".x", f)
    assert not (tmp_path / "o").exists() and copy("random", r, pool, tmp_path / "o") == 0
    assert json.load(open(tmp_path / "o" / "sel_import.json"))["content_ref"]["n"] == 8


def test_interrupted_copy_recovers(tmp_path, monkeypatch):
    pool = setup(tmp_path); r = sel(tmp_path, "random", ["p1"], pool); out = tmp_path / "n" / "selection"; real, n = SI.put, []

    def boom(p, d):
        n.append(p)
        if len(n) == 2:
            raise KeyboardInterrupt
        real(p, d)
    monkeypatch.setattr(SI, "put", boom)
    with pytest.raises(KeyboardInterrupt):
        copy("random", r, pool, out)
    assert not out.exists()                                                                  # 부분 복사가 보이지 않음
    monkeypatch.setattr(SI, "put", real)
    assert copy("random", r, pool, out) == 0 and sorted(os.listdir(out)) == ["sel_import.json", "selected.csv", "selection.json"]
    assert os.listdir(out.parent) == ["selection"]
