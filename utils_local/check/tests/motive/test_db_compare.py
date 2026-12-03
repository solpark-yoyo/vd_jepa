"""[motive] db_compare·run_check CPU 시험: Jaccard · flow 크기·OpenVid 점수 평균 + CI · pool 밖 id 멈춤 · lists.json 출처 확인."""
import argparse
import csv
import json
import os

import numpy as np
import pytest

from utils_local.motive import db_compare as DB
from utils_local.motive import run_check as RC
from utils_local.phyco import arm_eval as AE


def wcsv(path, head, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    return str(path)


def lists_meta(tmp_path, videos, min_seconds=5.0):
    """pool 옆 lists.json (args.video_root·min_seconds; db_compare 가 lists 와 같은 행 고르기에 씀) + 빈 영상 파일 (part C, Codex r3)."""
    vr = tmp_path / "vids"
    for v in videos:
        (vr / v).parent.mkdir(parents=True, exist_ok=True); (vr / v).write_bytes(b"")
    json.dump({"args": {"video_root": str(vr), "min_seconds": min_seconds}}, open(tmp_path / "lists.json", "w"))


def setup(tmp_path):
    ids = [f"c{i}" for i in range(6)]
    pool = wcsv(tmp_path / "pool_valid.csv", ["id", "video", "caption"], [[i, f"{i}.mp4", "x"] for i in ids])
    ov = wcsv(tmp_path / "ov.csv", ["video", "caption", "aesthetic score", "motion score", "seconds"],
              [[f"{i}.mp4", "x", 4 + k * 0.1, k, 6] for k, i in enumerate(ids)] + [["c0.mp4", "dup", 99, 99, 6], ["zz.mp4", "y", 1, 1, 6]])
    lists_meta(tmp_path, [f"{i}.mp4" for i in ids] + ["zz.mp4"])
    fd = tmp_path / "flow"; fd.mkdir()
    for k, i in enumerate(ids[:5]):                                              # c5 는 flow 없음
        np.savez(fd / f"{i}.npz", mag_mean=np.float32(k * 2.0))
    a = wcsv(tmp_path / "a.csv", ["id", "rank"], [["c0", 1], ["c1", 2], ["c2", 3]])
    b = wcsv(tmp_path / "b.csv", ["id", "rank"], [["c2", 1], ["c3", 2], ["c5", 3]])
    return pool, ov, str(fd), a, b


def test_db_compare(tmp_path):
    pool, ov, fd, a, b = setup(tmp_path)
    out = tmp_path / "o"
    assert DB.main(["--sel", f"motive={a}", "--sel", f"voe_surprise={b}", "--pool_list", pool, "--csv", ov, "--flow_dir", fd,
                    "--n_boot", "200", "--out_dir", str(out)]) == 0
    r = json.load(open(out / "db_compare.json"))
    j = r["jaccard"]["motive|voe_surprise"]
    assert j["inter"] == 1 and j["jaccard"] == pytest.approx(1 / 5)
    m, v, p = r["arms"]["motive"], r["arms"]["voe_surprise"], r["arms"]["pool"]
    assert m["motion_score"]["mean"] == pytest.approx(1.0) and m["motion_score"]["ci95"] == AE.boot([0, 1, 2], 200, 0)   # 같은 video 의 첫 줄
    assert m["aesthetic_score"]["mean"] == pytest.approx(4.1)
    assert m["flow_mag_mean"]["mean"] == pytest.approx(2.0) and v["flow_mag_mean"]["n_missing"] == 1 and v["flow_mag_mean"]["mean"] == pytest.approx(5.0)
    assert p["n"] == 6 and p["motion_score"]["mean"] == pytest.approx(2.5)
    assert "Jaccard" in open(out / "db_compare.md").read()


def test_db_compare_errors(tmp_path):
    pool, ov, fd, a, _ = setup(tmp_path)
    bad = wcsv(tmp_path / "bad.csv", ["id"], [["nope"]])
    with pytest.raises(SystemExit, match="pool 에 없는"):
        DB.main(["--sel", f"x={bad}", "--pool_list", pool, "--csv", ov, "--out_dir", str(tmp_path / "o")])
    with pytest.raises(SystemExit):
        DB.main(["--sel", f"pool={a}", "--pool_list", pool, "--csv", ov, "--out_dir", str(tmp_path / "o")])


def _lists_setup(tmp_path, query_fixed=None):
    from utils_local.motive.lists import KEYWORDS
    d = tmp_path / "lists"; d.mkdir(exist_ok=True)
    vr = tmp_path / "vids"; vr.mkdir(exist_ok=True)
    for v in ("a.mp4", "b.mp4"):
        (vr / v).write_bytes(b"x")
    ov = wcsv(tmp_path / "ov.csv", ["video", "caption", "seconds"], [["a.mp4", "x", 6], ["b.mp4", "y", 6], ["c.mp4", "z", 6]])
    for f in ("queries.csv", "pool.csv"):
        (d / f).write_text("id\n")
    args = {"n_pool": 4, "n_per_type": 1, "types": ["roll", "spin"], "min_seconds": 1.0625, "seed": 0, "video_root": os.path.abspath(str(vr)),
            "allow_short": 0, "query_fixed": os.path.abspath(query_fixed) if query_fixed else ""}
    base = ["lists", "--lists_dir", str(d), "--csv", ov, "--video_root", str(vr), "--n_pool", "4", "--n_per_type", "1", "--types", "roll,spin",
            "--min_seconds", "1.0625"] + (["--query_fixed", query_fixed] if query_fixed else [])
    a = argparse.Namespace(csv=ov, video_root=str(vr), min_seconds=1.0625, n_pool=4, n_per_type=1, types="roll,spin", seed=0,
                                                   allow_short=0, query_fixed=query_fixed or "")
    elig, fp = RC.eligible_fp(a, {})
    rec = {"args": args, "csv_sha256": RC.file_sha(ov), "keywords": json.loads(json.dumps(KEYWORDS)), "fingerprint": fp,
           "query_fixed_sha256": RC.file_sha(query_fixed) if query_fixed else None,
           "outputs": {f: RC.file_sha(str(d / f)) for f in ("queries.csv", "pool.csv")}}
    (d / "lists.json").write_text(json.dumps(rec))
    return d, vr, ov, base, rec, elig


def test_run_check_lists(tmp_path, capsys):
    d, vr, ov, base, rec, elig = _lists_setup(tmp_path)
    assert RC.main(base) == 0 and "[warn]" not in capsys.readouterr().err
    assert RC.main([x if x != "roll,spin" else "spin,roll" for x in base]) == 2      # type 입력 순서도 설정
    assert RC.main(base + ["--allow_short", "1"]) == 2
    assert RC.main(base + ["--query_fixed", str(ov)]) == 2
    (vr / "c.mp4").write_bytes(b"x")                                                # 적격 집합이 바뀜: 새 key 없으면 경고만
    assert RC.main(base) == 0 and "[warn]" in capsys.readouterr().err
    (d / "lists.json").write_text(json.dumps(dict(rec, eligible_sha256=elig)))       # 새 key 가 있으면 멈춤
    assert RC.main(base) == 2
    os.unlink(vr / "c.mp4")
    assert RC.main(base) == 0
    (d / "lists.json").write_text(json.dumps(rec))
    (d / "pool.csv").write_text("id\nx\n")                                         # 산출물을 손으로 고침
    assert RC.main(base) == 2
    (d / "pool.csv").write_text("id\n")
    (d / "lists.json").write_text(json.dumps(dict(rec, keywords={"roll": ["x"]})))   # keyword 정의가 바뀜
    assert RC.main(base) == 2
    (d / "lists.json").write_text(json.dumps({k: v for k, v in rec.items() if k != "outputs"}))   # 옛 판 (산출물 sha 없음)
    assert RC.main(base) == 2
    (d / "lists.json").write_text(json.dumps(rec))
    open(ov, "a").write("d.mp4,w,6\n")
    assert RC.main(base) == 2                                                    # csv 가 바뀜


def test_run_check_query_fixed(tmp_path):
    qf = wcsv(tmp_path / "qf.csv", ["id", "video", "motion_type"], [["a", "a.mp4", "roll"]])
    d, vr, ov, base, rec, _ = _lists_setup(tmp_path, qf)
    assert RC.main(base) == 0
    (d / "lists.json").write_text(json.dumps(dict(rec, query_fixed_sha256=None)))    # sha 가 없는 옛 판 → 멈춤
    assert RC.main(base) == 2
    (d / "lists.json").write_text(json.dumps(rec))
    open(qf, "a").write("b,b.mp4,spin\n")                                       # 검수 목록이 바뀜
    assert RC.main(base) == 2


def test_gen_ready(tmp_path):
    v = tmp_path / "v"; v.mkdir()
    cap = wcsv(tmp_path / "captions.csv", ["video", "caption"], [["a.mp4", "x, y"], ["b.mp4", "z"]])
    args = ["gen_ready", "--captions", cap, "--videos", str(v)]
    assert RC.main(["gen_ready", "--captions", str(tmp_path / "none.csv"), "--videos", str(v)]) == 1
    (v / "a.mp4").write_bytes(b"x")
    assert RC.main(args) == 1
    (v / "b.mp4").write_bytes(b"x")
    assert RC.main(args) == 0


def test_valid_check(tmp_path, capsys):
    d = tmp_path / "lists"; d.mkdir()
    wcsv(d / "pool.csv", ["id", "video", "caption"], [[f"p{i}", f"p{i}.mp4", "x"] for i in range(10)])
    wcsv(d / "pool_valid.csv", ["id", "video", "caption"], [[f"p{i}", f"p{i}.mp4", "x"] for i in range(9)])
    q = [["q0", "q0.mp4", "x", "roll", "roll"], ["q1", "q1.mp4", "x", "spin", "spin"]]
    head = ["id", "video", "caption", "motion_type", "keyword"]
    wcsv(d / "queries.csv", head, q); wcsv(d / "queries_valid.csv", head, q)
    base = ["valid", "--lists_dir", str(d), "--n_pool", "10", "--frac", "0.1"]
    assert RC.main(base) == 0 and "[warn]" in capsys.readouterr().err               # pool 9 < 10: 경고만
    r = json.load(open(d / "valid_check.json"))
    assert r["n_pool_valid"] == 9 and r["K"] == 1 and r["query_lost"] == {}
    wcsv(d / "queries_valid.csv", head, q[:1])                                       # spin query 하나 빠짐 → 멈춤
    assert RC.main(base) == 2
    assert json.load(open(d / "valid_check.json"))["query_lost"] == {"spin": 1}
    assert RC.main(base + ["--allow_query_loss", "1"]) == 0
    os.unlink(d / "pool_valid.csv")
    assert RC.main(base) == 2                                                        # valid 전


def test_sel_seed(tmp_path):
    p = tmp_path / "selection.json"; args = ["sel_seed", "--selection", str(p), "--seed", "0"]
    assert RC.main(args) == 2
    p.write_text(json.dumps({"rule": "random", "seed": 0})); assert RC.main(args) == 0
    p.write_text(json.dumps({"rule": "random", "seed": 1})); assert RC.main(args) == 2
