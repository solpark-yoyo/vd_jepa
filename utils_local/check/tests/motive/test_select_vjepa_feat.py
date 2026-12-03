"""select vjepa_feat (V-JEPA embedding baseline arm; part C 2026-11-30): feat window·tubelet 평균 → L2 → cos → query 별 τ 표 → majority vote,
centroid 모드, 원자료 누락·조건 다름 → 멈춤, 같은 입력 재실행 no-op."""
import csv
import json
import os

import numpy as np
import pytest

from utils_local.motive import select as S
from utils_local.physical_aware.vjepa_proxy import extract as EX

COND = {"raw_ver": "v2", "pool_root": "videos", "center_sec": 4.0, "perts": "", "configs": [["s4f_c8_24", 4, False, ["causal", 8]]], "code_ver": "x"}


def _raw(tmp, name, items, root):
    raw = tmp / name / "vjepa_raw_v2"; raw.mkdir(parents=True)
    for v, feat in items:
        (root / v).write_bytes(v.encode())
        np.savez(EX.raw_path(str(raw), v), feat_s4f=feat.astype(np.float16), feat_s3f=feat[:1].astype(np.float16))
    json.dump(COND, open(raw / "condition.json", "w"))
    return raw


def _csv(p, head, rows):
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    return p


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(EX, "raw_ok", lambda p, sha=None, ver=None: os.path.exists(p))
    root = tmp_path / "videos"; root.mkdir()
    rng = np.random.default_rng(0)
    pf = {f"p{k}": rng.normal(size=(3, 8, 16)) for k in range(10)}
    qf = {f"q{k}": rng.normal(size=(3, 8, 16)) for k in range(4)}
    praw = _raw(tmp_path, "pool", [(f"{i}.mp4", f) for i, f in pf.items()], root)
    qraw = _raw(tmp_path, "query", [(f"{i}.mp4", f) for i, f in qf.items()], root)
    pl = _csv(tmp_path / "pool.csv", ["id", "video", "caption"], [[i, f"{i}.mp4", "c"] for i in pf])
    ql = _csv(tmp_path / "queries_valid.csv", ["id", "video", "caption", "motion_type", "keyword"],
              [[i, f"{i}.mp4", "c", "bounce" if k < 2 else "spin", "k"] for k, i in enumerate(qf)])
    return tmp_path, root, praw, qraw, pl, ql, pf, qf


def _emb(f):
    e = f.astype(np.float16).astype(np.float64).mean(axis=(0, 1))
    return e / np.linalg.norm(e)


def test_query_mode(setup):
    tmp, root, praw, qraw, pl, ql, pf, qf = setup
    out = tmp / "sel"
    args = ["vjepa_feat", "--pool_list", str(pl), "--query_list", str(ql), "--pool_raw", str(praw), "--query_raw", str(qraw),
            "--video_root", str(root), "--frac", "0.3", "--out_dir", str(out)]
    assert S.main(args) == 0
    pid = list(pf); Ep = np.stack([_emb(pf[i]) for i in pid]); Eq = np.stack([_emb(qf[i]) for i in qf])
    C = Ep @ Eq.T; tau = np.percentile(C, 90, axis=0); votes = (C > tau).sum(1); mean = C.mean(1)
    want = sorted(range(10), key=lambda n: (-votes[n], -mean[n], pid[n]))[:3]
    assert [r["id"] for r in csv.DictReader(open(out / "selected.csv"))] == [pid[n] for n in want]
    assert np.allclose(np.load(out / "cos.npy"), C, atol=1e-6)
    js = json.load(open(out / "selection.json"))
    assert js["feat_key"] == "feat_s4f" and js["Q"] == 4 and js["K"] == 3
    m0 = (out / "selected.csv").stat().st_mtime_ns
    assert S.main(args) == 0 and (out / "selected.csv").stat().st_mtime_ns == m0
    os.unlink(EX.raw_path(str(qraw), "q1.mp4"))                                      # query 원자료 누락 → 멈춤
    with pytest.raises(SystemExit):
        S.main(args[:-1] + [str(tmp / "s2")])


def test_centroid_and_checks(setup):
    tmp, root, praw, qraw, pl, ql, pf, qf = setup
    out = tmp / "c"
    assert S.main(["vjepa_feat", "--pool_list", str(pl), "--pool_raw", str(praw), "--video_root", str(root), "--mode", "centroid",
                   "--frac", "0.2", "--out_dir", str(out)]) == 0
    pid = list(pf); Ep = np.stack([_emb(pf[i]) for i in pid]); c = Ep.mean(0); c /= np.linalg.norm(c)
    want = sorted(range(10), key=lambda n: (-(Ep[n] @ c), pid[n]))[:2]
    assert [r["id"] for r in csv.DictReader(open(out / "selected.csv"))] == [pid[n] for n in want]
    with pytest.raises(SystemExit):                                                  # 없는 feat key
        S.main(["vjepa_feat", "--pool_list", str(pl), "--pool_raw", str(praw), "--video_root", str(root), "--mode", "centroid",
                "--feat_key", "feat_s5f", "--out_dir", str(tmp / "c2")])
    c2 = dict(COND, code_ver="y"); json.dump(c2, open(qraw / "condition.json", "w"))  # pool·query 원자료 조건 다름
    with pytest.raises(SystemExit):
        S.main(["vjepa_feat", "--pool_list", str(pl), "--query_list", str(ql), "--pool_raw", str(praw), "--query_raw", str(qraw),
                "--video_root", str(root), "--out_dir", str(tmp / "c3")])
    with pytest.raises(SystemExit):                                                  # query 모드인데 query 인자 없음
        S.main(["vjepa_feat", "--pool_list", str(pl), "--pool_raw", str(praw), "--video_root", str(root), "--out_dir", str(tmp / "c4")])


def test_min_seconds_and_missing_cond(setup):
    tmp, root, praw, qraw, pl, ql, pf, qf = setup
    args = ["vjepa_feat", "--pool_list", str(pl), "--pool_raw", str(praw), "--video_root", str(root), "--mode", "centroid", "--out_dir", str(tmp / "m")]
    json.dump({"args": {"min_seconds": 2.0}}, open(tmp / "lists.json", "w"))            # pool 최소 2 초 < 원자료 4 초 → 멈춤
    with pytest.raises(SystemExit, match="min_seconds"):
        S.main(args)
    os.unlink(tmp / "lists.json"); os.unlink(praw / "condition.json")                     # condition.json 없음 → 멈춤
    with pytest.raises(SystemExit, match="condition"):
        S.main(args)
