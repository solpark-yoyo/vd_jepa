"""motive.select: majority vote (τ = query 마다 percentile), 동점 처리, K 반올림, random·motion_mag·full, 다시 돌리기 = 아무것도 안 함, 입력이 바뀌면 멈춤."""
import csv
import json
import os

import numpy as np
import pytest

from utils_local.motive import select as S


def _pool(tmp, ids):
    p = tmp / "pool.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "video", "caption"]); w.writerows([[i, i + ".mp4", "c"] for i in ids])
    return p


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _npz(p, ids, G, hp="hp0"):
    kw = {} if hp is None else {"hp_fp": np.array(hp)}
    np.savez(p, ids=np.array(ids), G=np.asarray(G, dtype=np.float32), **kw)
    return p


def _queries(tmp, types, name="queries.csv", lists_k=None):
    """types: [(id, motion_type)]. lists_k 를 주면 옆에 lists.json (n_per_type, types, short 없음)."""
    d = tmp / name.replace(".csv", "_d"); d.mkdir(exist_ok=True)
    p = d / "queries.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "video", "caption", "motion_type", "keyword"]); w.writerows([[i, i + ".mp4", "c", t, "k"] for i, t in types])
    if lists_k:
        json.dump({"args": {"n_per_type": lists_k, "types": sorted({t for _, t in types})}, "short": {}}, open(d / "lists.json", "w"))
    return p


def _valid(queries_csv, keep, name="queries_valid.csv"):
    """queries.csv 옆에 keep 만 남긴 queries_valid.csv (latents valid 단계 흉내)."""
    rows = [r for r in csv.DictReader(open(queries_csv)) if r["id"] in keep]
    p = queries_csv.parent / name
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    return p


def _sel(d):
    return list(csv.DictReader(open(d / "selected.csv")))


def test_rank_hand_built():
    # I 를 직접: 5 pool × 2 query. τ_q (50 pct) = 열의 중앙값.
    ids = ["e", "d", "c", "b", "a"]
    I = np.array([[0.9, 0.1], [0.8, 0.8], [0.1, 0.9], [0.2, 0.2], [0.8, 0.8]])
    order, votes, mean_inf, tau = S.motive_rank(ids, I, 50)
    assert np.allclose(tau, [0.8, 0.8])
    assert votes.tolist() == [1, 0, 1, 0, 0]                              # > τ (같으면 표 없음)
    # votes 1: e (mean 0.5), c (mean 0.5) → 같은 mean → id 순 (c, e); votes 0: d, a (mean 0.8) → a, d; 그 다음 b
    assert [ids[n] for n in order] == ["c", "e", "a", "d", "b"]
    # query 마다 τ 가 다름
    I2 = np.array([[0.1, 10.0], [0.2, 20.0], [0.3, 30.0], [0.4, 40.0]])
    _, v2, _, t2 = S.motive_rank(list("wxyz"), I2, 50)
    assert np.allclose(t2, [np.percentile(I2[:, 0], 50), np.percentile(I2[:, 1], 50)]) and v2.tolist() == [0, 0, 2, 2]


def test_k_rounding():
    assert S.n_select(0.1, 25) == 3 and S.n_select(0.1, 15) == 2 and S.n_select(0.1, 5) == 1   # 2.5 → 3, 1.5 → 2, 0.5 → 1
    assert S.n_select(0.01, 3) == 1 and S.n_select(1.0, 7) == 7
    with pytest.raises(SystemExit):
        S.n_select(0, 10)


def test_motive_cli_rerun_and_change(tmp_path):
    rng = np.random.default_rng(0)
    pid = [f"p{k:02d}" for k in range(20)]
    Gp, Gq = _unit(rng.normal(size=(20, 16))), _unit(rng.normal(size=(4, 16)))
    perm = rng.permutation(20)                                            # npz 순서 ≠ pool.csv 순서 → id 로 맞춤
    pg = _npz(tmp_path / "pool.npz", [pid[k] for k in perm], Gp[perm])
    qg = _npz(tmp_path / "q.npz", ["q0", "q1", "q2", "q3"], Gq)
    pl = _pool(tmp_path, pid); out = tmp_path / "sel"
    ql = _queries(tmp_path, [("q0", "bounce"), ("q1", "bounce"), ("q2", "spin"), ("q3", "spin")], lists_k=2)
    args = ["motive", "--pool_grads", str(pg), "--query_grads", str(qg), "--pool_list", str(pl), "--query_list", str(ql),
            "--tau_pct", "90", "--frac", "0.1", "--out_dir", str(out)]
    assert S.main(args) == 0
    I = Gp.astype(np.float32).astype(np.float64) @ Gq.astype(np.float32).astype(np.float64).T
    tau = np.percentile(I, 90, axis=0); votes = (I > tau).sum(1); mean = I.mean(1)
    want = sorted(range(20), key=lambda n: (-votes[n], -mean[n], pid[n]))[:2]
    rows = _sel(out)
    assert [r["id"] for r in rows] == [pid[n] for n in want] and [int(r["rank"]) for r in rows] == [1, 2]
    assert np.allclose(np.load(out / "influence.npy"), I, atol=1e-6)
    js = json.load(open(out / "selection.json"))
    assert js["K"] == 2 and js["N"] == 20 and js["Q"] == 4 and js["name"] == "motive"
    assert js["hp_fp"] == "hp0" and js["query_types"] == {"bounce": 2, "spin": 2}
    assert len(list(csv.DictReader(open(out / "votes.csv")))) == 20
    m0 = (out / "selected.csv").stat().st_mtime_ns
    assert S.main(args) == 0 and (out / "selected.csv").stat().st_mtime_ns == m0      # 같은 입력 → 아무것도 안 함
    _npz(qg, ["q0", "q1", "q2", "q3"], Gq[::-1])                                         # 입력이 바뀜 → 멈춤
    with pytest.raises(SystemExit):
        S.main(args)
    with pytest.raises(SystemExit):                                                      # 설정이 바뀜 → 멈춤
        S.main(args[:-4] + ["--frac", "0.2", "--out_dir", str(out)])


def test_motive_checks(tmp_path):
    pid = ["a", "b", "c"]
    pl = _pool(tmp_path, pid)
    good = _npz(tmp_path / "p.npz", pid, _unit(np.eye(3)))
    bad = _npz(tmp_path / "bad.npz", pid, np.eye(3) * 2)                                # 정규화 안 됨
    miss = _npz(tmp_path / "m.npz", ["a", "b"], _unit(np.eye(3)[:2]))
    ovl = _npz(tmp_path / "o.npz", ["a"], _unit(np.eye(3)[:1]))                          # query 가 pool 안에
    q = _npz(tmp_path / "q.npz", ["q"], _unit(np.ones((1, 3))))
    q_hp1 = _npz(tmp_path / "qh1.npz", ["q"], _unit(np.ones((1, 3))), hp="hp1")      # 다른 gradient 조건
    q_nohp = _npz(tmp_path / "qnh.npz", ["q"], _unit(np.ones((1, 3))), hp=None)      # hp_fp 없음
    q2 = _npz(tmp_path / "q2.npz", ["q", "r"], _unit(np.ones((2, 3))))
    ql = _queries(tmp_path, [("q", "bounce")])
    ql_a = _queries(tmp_path, [("a", "bounce")], name="qa.csv")
    ql_more = _queries(tmp_path, [("q", "bounce"), ("r", "spin"), ("s", "spin")], name="qm.csv")   # query 하나가 merge 에서 빠진 경우
    ql_cnt = _queries(tmp_path, [("q", "bounce"), ("r", "spin"), ("s", "spin")], name="qc.csv")
    ql_cnt = _valid(ql_cnt, ["q", "r"])                                                            # valid 에서 spin 하나가 빠짐
    def run(pg, qg, qlist, name):
        return S.main(["motive", "--pool_grads", str(pg), "--query_grads", str(qg), "--pool_list", str(pl), "--query_list", str(qlist),
                       "--out_dir", str(tmp_path / name)])
    for pg, qg, qlist, name in [(bad, q, ql, "1"), (miss, q, ql, "2"), (good, ovl, ql_a, "3"), (good, q_hp1, ql, "4"), (good, q_nohp, ql, "5"),
                                (good, q2, ql_more, "6"), (good, q, ql_more, "7"), (good, q2, ql_cnt, "8")]:
        with pytest.raises(SystemExit):
            run(pg, qg, qlist, name)
    assert run(good, q, ql, "ok") == 0


def test_random_motion_mag_full(tmp_path):
    pid = [f"v{k}" for k in range(10)]
    pl = _pool(tmp_path, pid)
    assert S.main(["random", "--pool_list", str(pl), "--frac", "0.3", "--seed", "5", "--out_dir", str(tmp_path / "r")]) == 0
    want = [pid[k] for k in np.random.default_rng(5).permutation(10)[:3]]
    assert [r["id"] for r in _sel(tmp_path / "r")] == want
    assert S.main(["random", "--pool_list", str(pl), "--frac", "0.3", "--seed", "5", "--out_dir", str(tmp_path / "r")]) == 0
    with pytest.raises(SystemExit):
        S.main(["random", "--pool_list", str(pl), "--frac", "0.3", "--seed", "6", "--out_dir", str(tmp_path / "r")])
    fd = tmp_path / "flow"; fd.mkdir()
    mags = [0.5, 2.0, 1.0, 2.0, 0.1, 3.0, 0.0, 1.0, 0.2, 0.3]
    for i, m in zip(pid, mags):
        np.savez(fd / f"{i}.npz", mag_mean=np.float32(m), mask=np.zeros((2, 2, 2), np.float16))
    assert S.main(["motion_mag", "--pool_list", str(pl), "--flow_dir", str(fd), "--frac", "0.4", "--out_dir", str(tmp_path / "m")]) == 0
    assert [r["id"] for r in _sel(tmp_path / "m")] == ["v5", "v1", "v3", "v2"]          # 2.0 동점 → id 순, 1.0 동점 → v2 < v7
    np.savez(fd / "v6.npz", mag_mean=np.float32(9.0))                                     # flow 가 바뀜 → 멈춤
    with pytest.raises(SystemExit):
        S.main(["motion_mag", "--pool_list", str(pl), "--flow_dir", str(fd), "--frac", "0.4", "--out_dir", str(tmp_path / "m")])
    assert S.main(["full", "--pool_list", str(pl), "--out_dir", str(tmp_path / "f")]) == 0
    assert [r["id"] for r in _sel(tmp_path / "f")] == pid
    assert json.load(open(tmp_path / "f" / "selection.json"))["K"] == 10


def test_zero_rows_and_required_outputs(tmp_path):
    """영 벡터 행 허용 (influence 0, zero_ids 와 일치 확인), 필수 산출물이 빠지거나 바뀌면 다시 계산 (Codex r2)."""
    rng = np.random.default_rng(1)
    pid = [f"p{k}" for k in range(6)]
    Gp = _unit(rng.normal(size=(6, 8))); Gp[2] = 0
    Gq = _unit(rng.normal(size=(2, 8)))
    pl = _pool(tmp_path, pid)
    pg = tmp_path / "pz.npz"
    np.savez(pg, ids=np.array(pid), G=Gp.astype(np.float32), hp_fp=np.array("h"), zero_ids=np.array(["p2"]))
    qg = _npz(tmp_path / "q.npz", ["q0", "q1"], Gq, hp="h")
    ql = _queries(tmp_path, [("q0", "bounce"), ("q1", "spin")])
    out = tmp_path / "z"
    args = ["motive", "--pool_grads", str(pg), "--query_grads", str(qg), "--pool_list", str(pl), "--query_list", str(ql), "--frac", "0.5", "--out_dir", str(out)]
    assert S.main(args) == 0
    I = np.load(out / "influence.npy"); js = json.load(open(out / "selection.json"))
    assert np.all(I[2] == 0) and js["zero_pool"] == 1 and js["zero_pool_ids"] == ["p2"] and js["zero_query"] == 0 and js["query_source"].startswith("unknown")
    vt = {r["id"]: r for r in csv.DictReader(open(out / "votes.csv"))}
    assert vt["p2"]["votes"] == "-1" and vt["p2"]["selected"] == "0" and vt["p2"]["mean_inf"] == "" and vt["p2"]["rank"] == "6"   # 제외 = 순위 맨 뒤
    assert "p2" not in [r["id"] for r in _sel(out)] and len(_sel(out)) == 3
    assert set(js["outputs"]) == {"selected.csv", "votes.csv", "influence.npy", "influence_ids.json"}
    for f in ("votes.csv", "influence.npy"):                                  # 빠짐 → 다시 계산해서 복구
        (out / f).unlink()
        assert S.main(args) == 0 and (out / f).exists()
    (out / "selected.csv").write_text("id,rank\nzz,1\n")                       # 바뀜 → 다시 계산
    assert S.main(args) == 0 and "zz" not in (out / "selected.csv").read_text()
    m0 = (out / "selected.csv").stat().st_mtime_ns
    assert S.main(args) == 0 and (out / "selected.csv").stat().st_mtime_ns == m0
    np.savez(pg, ids=np.array(pid), G=Gp.astype(np.float32), hp_fp=np.array("h"), zero_ids=np.array(["p3"]))   # zero_ids 가 실제와 다름
    with pytest.raises(SystemExit):
        S.main(args[:-1] + [str(tmp_path / "z2")])
    Gp2 = Gp.copy(); Gp2[2] = 0.5 / np.sqrt(8)                                  # 0 도 1 도 아닌 norm → 멈춤
    np.savez(pg, ids=np.array(pid), G=Gp2.astype(np.float32), hp_fp=np.array("h"))
    with pytest.raises(SystemExit):
        S.main(args[:-1] + [str(tmp_path / "z3")])



def test_zero_query_and_query_loss(tmp_path):
    """query 영 gradient → 멈춤; valid 에서 query 가 빠지면 멈춤 (--allow_query_loss 1 = 경고+기록); 유효 pool 이 K 보다 적으면 멈춤;
    pool npz 의 목록 밖 행은 zero_ids 셈에서 뺌 (Codex r3)."""
    rng = np.random.default_rng(2)
    pid = [f"p{k}" for k in range(4)]
    Gp = _unit(rng.normal(size=(5, 8))); Gp[4] = 0                                       # 목록 밖 'x' 행이 영 벡터
    pg = tmp_path / "p.npz"
    np.savez(pg, ids=np.array(pid + ["x"]), G=Gp.astype(np.float32), hp_fp=np.array("h"), zero_ids=np.array(["x"]))
    pl = _pool(tmp_path, pid)
    q3 = _queries(tmp_path, [("q0", "bounce"), ("q1", "spin"), ("q2", "spin")])
    qv = _valid(q3, ["q0", "q1"])
    Gq = _unit(rng.normal(size=(3, 8)))
    qg2 = _npz(tmp_path / "q2.npz", ["q0", "q1"], Gq[:2], hp="h")
    run = lambda qg, ql, out, *x: S.main(["motive", "--pool_grads", str(pg), "--query_grads", str(qg), "--pool_list", str(pl), "--query_list", str(ql),
                                          "--frac", "0.5", "--out_dir", str(tmp_path / out)] + list(x))
    with pytest.raises(SystemExit):
        run(qg2, qv, "a")                                                               # spin 하나 빠짐 → 멈춤
    assert run(qg2, qv, "b", "--allow_query_loss", "1") == 0
    js = json.load(open(tmp_path / "b" / "selection.json"))
    assert js["query_loss"] == {"spin": 1} and js["zero_pool"] == 0                     # 목록 밖 영 행은 세지 않음
    qg3 = _npz(tmp_path / "q3.npz", ["q0", "q1", "q2"], np.vstack([Gq[:2], np.zeros((1, 8))]), hp="h")
    with pytest.raises(SystemExit):
        run(qg3, q3, "c")                                                               # 영 query → 멈춤
    Gp3 = Gp.copy(); Gp3[1:4] = 0                                                       # 유효 pool 1 < K 2 → 멈춤
    np.savez(pg, ids=np.array(pid + ["x"]), G=Gp3.astype(np.float32), hp_fp=np.array("h"))
    qg4 = _npz(tmp_path / "q4.npz", ["q0", "q1", "q2"], Gq, hp="h")
    with pytest.raises(SystemExit):
        run(qg4, q3, "d")


def test_out_path_restricted(tmp_path, monkeypatch):
    pl = _pool(tmp_path, ["a", "b"])
    monkeypatch.setenv("MOTIVE_ALLOW_OUT", str(tmp_path / "ok"))
    with pytest.raises(SystemExit, match="밖"):
        S.main(["full", "--pool_list", str(pl), "--out_dir", str(tmp_path / "no")])
    (tmp_path / "ok").mkdir(); os.symlink(tmp_path / "no2", tmp_path / "ok" / "link")      # symlink 로 밖을 가리킴 → realpath 로 잡음
    with pytest.raises(SystemExit, match="밖"):
        S.main(["full", "--pool_list", str(pl), "--out_dir", str(tmp_path / "ok" / "link" / "s")])
    assert S.main(["full", "--pool_list", str(pl), "--out_dir", str(tmp_path / "ok" / "s")]) == 0


def test_query_type_mapping(tmp_path):
    """queries_valid.csv 의 id → motion_type 이 queries.csv 와 다르면 (수가 같아도) 멈춤 (Codex r2)."""
    q = _queries(tmp_path, [("q0", "bounce"), ("q1", "spin")])
    v = q.parent / "queries_valid.csv"
    with open(v, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "video", "caption", "motion_type", "keyword"]); w.writerows([["q0", "q0.mp4", "c", "spin", "k"], ["q1", "q1.mp4", "c", "bounce", "k"]])
    _, types, cnt = S.read_queries(v)
    with pytest.raises(SystemExit, match="유형이 다른"):
        S.query_loss(v, cnt, 0, types)
    assert S.query_loss(q.parent / "queries.csv", cnt, 0, types) == {}
