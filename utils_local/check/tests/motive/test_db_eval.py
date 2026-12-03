"""[motive] db_eval CPU 시험: db 명령 파싱·출력 자리 · clip (가짜 loader → 실제 mp4, 지문 이어 하기, arm 공유) · captions · 표 (비율·CI·unpaired
bootstrap·permutation p·겹침) · 파싱 실패·빠진 clip 멈춤 · 보조 표 (flow·OpenVid·keyword)."""
import csv
import json
import os
import glob
import shlex

import numpy as np
import pytest
import torch

from utils_local.motive import db_eval as DE
from utils_local.phyco import arm_eval as AE

DKEY = "cfg=x/data=openvid-aa/pool=8/q=1x1-bb/res=32x48x5/fps=16"


@pytest.fixture(autouse=True)
def _fake_counter(monkeypatch):
    monkeypatch.setattr(DE, "vp2_counter_hook", lambda c: 150 + len(c.split()))    # 가짜 token 수 (실제 tokenizer 없이)


def wcsv(path, head, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    return str(path)


def setup(tmp_path):
    mw = tmp_path / "motive"; data = mw / "_data" / DKEY / "record"
    vr = tmp_path / "vids"; vr.mkdir()
    ids = [f"c{i}" for i in range(8)]
    caps = {i: ("a ball rolls down the ramp" if k % 2 == 0 else "a man talks") for k, i in enumerate(ids)}
    for k, i in enumerate(ids):
        (vr / f"{i}.mp4").write_bytes(bytes([k]) * 100)
    pool = wcsv(data / "lists" / "pool_valid.csv", ["id", "video", "caption"], [[i, f"{i}.mp4", caps[i]] for i in ids])
    (data / "lists" / "lists.json").write_text(json.dumps({"args": {"video_root": str(vr), "min_seconds": 1.0}}))
    ov = wcsv(tmp_path / "ov.csv", ["video", "caption", "aesthetic score", "motion score", "seconds"],
              [[f"{i}.mp4", caps[i], 4 + k * 0.1, k, 6 + k] for k, i in enumerate(ids)])
    (data / "flow" / "pair").mkdir(parents=True)
    for k, i in enumerate(ids):
        np.savez(data / "flow" / "pair" / f"{i}.npz", mag_mean=np.float32(k))
    sel = {"motive": ids[:4], "random": ids[2:6]}
    sp = {a: wcsv(mw / a / DKEY / "seed=0" / "record" / "selection" / "selected.csv", ["id", "rank"], [[i, n] for n, i in enumerate(v)]) for a, v in sel.items()}
    cmd = "+ python -m utils_local.motive.db_compare " + " ".join(f"--sel {a}={shlex.quote(p)}" for a, p in sp.items()) + \
          f" --pool_list {shlex.quote(pool)} --csv {shlex.quote(ov)} --flow_dir {shlex.quote(str(data / 'flow' / 'pair'))} --n_boot 10 --seed 0 --out_dir y"
    base = ["--db_cmd", cmd, "--video_root", str(vr), "--H", "32", "--W", "48", "--T", "5", "--fps", "16"]
    return mw, data, vr, ids, base


def fake_loader(calls):
    def f(path, T, fps, H, W):
        calls.append(os.path.basename(path))
        torch.manual_seed(len(calls))
        return (torch.rand(T, 3, H, W) * 255).to(torch.uint8)
    return f


def test_parse_and_paths(tmp_path, capsys):
    mw, data, vr, ids, base = setup(tmp_path)
    db = DE.parse_db_cmd(base[1])
    assert set(db["sel"]) == {"motive", "random"} and db["pool_list"].endswith("pool_valid.csv")
    assert DE.main(["paths"] + base) == 0
    out = dict(l.split("=", 1) for l in capsys.readouterr().out.strip().splitlines())
    assert out["OUT"] == str(mw / "_db_eval" / DKEY) and out["VIDEOS"].endswith("record/clips/ft_32x48x5_fps16")
    assert out["EVAL_VP2"].endswith("eval/ft_32x48x5_fps16/videophy2")
    assert DE.main(["paths"] + base + ["--clip_mode", "orig"]) == 0
    assert dict(l.split("=", 1) for l in capsys.readouterr().out.strip().splitlines())["VIDEOS"] == str(vr)
    with pytest.raises(SystemExit):
        DE.parse_db_cmd("python -m something")


def test_clips_shared_resume_captions(tmp_path):
    mw, data, vr, ids, base = setup(tmp_path)
    calls = []
    assert DE.main(["clips"] + base + ["--batch_size", "2"], loader=fake_loader(calls)) == 0
    clip_dir = mw / "_db_eval" / DKEY / "record" / "clips" / "ft_32x48x5_fps16"
    assert sorted(calls) == sorted(f"{i}.mp4" for i in ids[:6])                     # motive ∪ random = c0..c5, 겹친 c2·c3 은 한 번
    import av
    with av.open(str(clip_dir / "c0.mp4")) as c:
        st = c.streams.video[0]
        assert (st.width, st.height) == (48, 32) and sum(1 for _ in c.decode(st)) == 5
    caps = list(csv.DictReader(open(mw / "_db_eval" / DKEY / "record" / "ft_32x48x5_fps16" / "captions.csv")))
    assert [r["video"] for r in caps] == [f"{i}.mp4" for i in ids[:6]] and caps[0]["caption"] == "a ball rolls down the ramp"
    assert DE.main(["clips"] + base, loader=fake_loader(calls)) == 0 and len(calls) == 6    # 이어 하기: 다시 만들지 않음
    (vr / "c1.mp4").write_bytes(b"changed")                                           # 원본이 바뀌면 그 clip 만 다시
    assert DE.main(["clips"] + base, loader=fake_loader(calls)) == 0 and calls[6:] == ["c1.mp4"]
    assert DE.main(["clips"] + base + ["--arms", "pool"], loader=fake_loader(calls)) == 0 and sorted(calls[7:]) == ["c6.mp4", "c7.mp4"]


def write_scores(mw, ids, vp, vp2, mode="ft_32x48x5_fps16"):
    e = mw / "_db_eval" / DKEY / "eval" / mode
    wcsv(e / "videophy" / "videophy_per_video.csv", ["video", "caption", "sa", "pc"], [[f"{i}.mp4", "c", *vp[i]] for i in ids])
    wcsv(e / "videophy2" / "videophy2_per_video.csv", ["video", "caption", "sa", "pc"], [[f"{i}.mp4", "c", *vp2[i]] for i in ids])
    return e


def test_table_unpaired_and_aux(tmp_path):
    mw, data, vr, ids, base = setup(tmp_path)
    vp = {i: (0.6, 0.2 if k < 2 else 0.8) for k, i in enumerate(ids)}
    vp2 = {i: (4, 2 if k < 4 else 5) for k, i in enumerate(ids)}                     # PC≥4: motive (c0..c3) 0, random (c2..c5) 0.5
    e = write_scores(mw, ids, vp, vp2)
    assert DE.main(["table"] + base + ["--n_boot", "200", "--n_perm", "500", "--check_fp", "0"]) == 0
    jf = glob.glob(str(e / "db_eval_motive+random_*.json")); assert len(jf) == 1                # 이름 = arms + 선택·설정 hash
    r = json.load(open(jf[0]))
    assert r["arms"]["motive"]["vp2_pc4"] == 0.0 and r["arms"]["random"]["vp2_pc4"] == 0.5 and r["arms"]["motive"]["vp_pc"] == 0.5
    assert r["arms"]["random"]["vp2_pc4_ci95"] == AE.boot([0, 0, 1, 1], 200, 0)
    pr = r["pairs"][0]
    assert (pr["a"], pr["b"], pr["overlap"], pr["n_a_only"], pr["n_b_only"]) == ("motive", "random", 2, 2, 2)
    m = pr["metrics"]["vp2_pc4"]                                                        # 주 = 전체 선택 DB: 0 − 0.5
    assert m["diff"] == -0.5 and m["n_union"] == 6 and m["ci95"] == DE.union_boot({i: float(k >= 4) for k, i in enumerate(ids[:6])}, ids[:4], ids[2:6], 200, 0)["ci95"]
    assert m["ci95"][1] <= 0 and m["p_perm_disjoint"] == pr["metrics_disjoint"]["vp2_pc4"]["p_perm"]
    assert pr["metrics_disjoint"]["vp2_pc4"]["diff"] == -1.0 and pr["metrics_disjoint"]["vp2_pc4"]["ci95"] == [-1.0, -1.0]   # 보조: c0,c1 vs c4,c5
    assert pr["metrics"]["vp2_sa4"]["diff"] == 0.0 and pr["metrics"]["vp2_sa4"]["p_perm_disjoint"] == 1.0
    md = open(jf[0][:-5] + ".md").read()
    assert "| motive − random (전체 선택 DB, 주) | 2 | 4·4 |" in md and "| ↳ 보조: 차집합끼리 (겹침 뺌) | 2 | 2·2 |" in md and "차집합 기준" in md and "crf 18" in md
    ax = json.load(open(glob.glob(str(mw / "_db_eval" / DKEY / "record" / "ft_32x48x5_fps16" / "db_aux_motive+random_*.json"))[0]))["arms"]
    assert ax["motive"]["flow_mag_mean"]["mean"] == pytest.approx(1.5) and ax["random"]["motion_score"]["mean"] == pytest.approx(3.5)
    assert ax["motive"]["kw_any"]["mean"] == pytest.approx(0.5) and ax["motive"]["kw_roll"]["mean"] == pytest.approx(0.5)
    assert ax["motive"]["seconds"]["mean"] == pytest.approx(7.5) and ax["motive"]["caption_words"]["mean"] == pytest.approx(4.5)


def test_permutation_p_strong():
    x, y = [1.0] * 30, [0.0] * 30
    u = DE.unpaired(x, y, 100, 999, 0)
    assert u["diff"] == 1.0 and u["p_perm"] == pytest.approx(1 / 1000) and u["ci95"] == [1.0, 1.0]


def test_table_stops_on_parse_fail_and_missing(tmp_path):
    mw, data, vr, ids, base = setup(tmp_path)
    vp = {i: (0.6, 0.6) for i in ids}
    vp2 = {i: (4, 4) for i in ids}; vp2["c3"] = (0, 4)                              # 파싱 실패 0
    write_scores(mw, ids, vp, vp2)
    with pytest.raises(SystemExit, match="범위 밖"):
        DE.main(["table"] + base + ["--n_boot", "10", "--n_perm", "10", "--check_fp", "0"])
    write_scores(mw, ids[:5], vp, {i: (4, 4) for i in ids})                          # c5 점수 없음
    with pytest.raises(SystemExit, match="점수 없는"):
        DE.main(["table"] + base + ["--n_boot", "10", "--n_perm", "10", "--check_fp", "0"])


def test_bad_arm(tmp_path):
    mw, data, vr, ids, base = setup(tmp_path)
    with pytest.raises(SystemExit, match="selected.csv"):
        DE.main(["clips"] + base + ["--arms", "motive,voe_surprise"], loader=fake_loader([]))


def test_res_from_data_key_and_flow_mode(tmp_path, capsys):
    mw, data, vr, ids, base = setup(tmp_path)
    nores = [x for k, x in enumerate(base) if k < 4]                              # --db_cmd·--video_root 만
    assert DE.main(["paths"] + nores) == 0
    assert "clips/ft_32x48x5_fps16" in capsys.readouterr().out                       # data key res=32x48x5/fps=16
    vp = {i: (0.6, 0.6) for i in ids}; write_scores(mw, ids, vp, {i: (4, 4) for i in ids})
    with pytest.raises(SystemExit, match="flow_dir"):                               # db 명령의 --flow_dir (flow/pair) 와 다름
        DE.main(["table"] + base + ["--n_boot", "5", "--n_perm", "5", "--check_fp", "0", "--flow_mode", "track0"])


def test_fingerprint_check(tmp_path):
    from utils_local.physbench import videophy_eval as VE
    mw, data, vr, ids, base = setup(tmp_path)
    assert DE.main(["clips"] + base, loader=fake_loader([])) == 0
    mode = "ft_32x48x5_fps16"; out = mw / "_db_eval" / DKEY
    ck = tmp_path / "ck"; ck.mkdir(); (ck / "w.bin").write_bytes(b"w")
    assert DE.main(["vp2caps"] + base) == 0
    for b, cf, rd in (("videophy", "captions.csv", "videophy"), ("videophy2", "captions_vp2.csv", "videophy2_firstsent")):
        caps = {r["video"]: r["caption"] for r in csv.DictReader(open(out / "record" / mode / cf))}
        rec = out / "record" / mode / rd; rec.mkdir(parents=True, exist_ok=True)
        vids = {str(out / "record" / "clips" / mode / v): VE.video_fp(str(out / "record" / "clips" / mode / v), c) for v, c in caps.items()}
        (rec / f"{b}_fingerprint.json").write_text(json.dumps({"ckpt": {"files": VE.ckpt_id(str(ck))}, "code": VE.code_id(b), "videos": vids}))
    write_scores(mw, ids, {i: (0.6, 0.6) for i in ids}, {i: (4, 4) for i in ids})
    args = ["table"] + base + ["--n_boot", "5", "--n_perm", "5", "--vp1_ckpt", str(ck), "--vp2_ckpt", str(ck)]
    assert DE.main(args) == 0
    (ck / "w2.bin").write_bytes(b"x")                                               # 평가기가 바뀜
    with pytest.raises(SystemExit, match="ckpt"):
        DE.main(args)
    os.unlink(ck / "w2.bin")
    with open(out / "record" / "clips" / mode / "c0.mp4", "ab") as f:              # clip 이 바뀜 (점수 기록과 다름)
        f.write(b"x")
    with pytest.raises(SystemExit, match="맞지 않음"):
        DE.main(args)


def test_union_boot_keeps_overlap():
    val = {"a": 1.0, "b": 0.0, "s": 1.0}
    u = DE.union_boot(val, ["a", "s"], ["b", "s"], 300, 0)
    assert u["diff"] == pytest.approx(0.5) and u["n_union"] == 3 and -1e-9 <= u["ci95"][0] <= u["ci95"][1] <= 1.0   # 겹친 s 는 두 쪽에 같은 값


def test_caption_and_symlink_checks(tmp_path):
    from utils_local.physbench import videophy_eval as VE
    mw, data, vr, ids, base = setup(tmp_path)
    assert DE.main(["clips"] + base, loader=fake_loader([])) == 0
    mode = "ft_32x48x5_fps16"; out = mw / "_db_eval" / DKEY
    capf = out / "record" / mode / "captions.csv"
    rows = list(csv.reader(open(capf))); rows[1][1] = "edited caption"; csv.writer(open(capf, "w", newline="")).writerows(rows)
    for b, rd in (("videophy", "videophy"), ("videophy2", "videophy2_firstsent")):
        rec = out / "record" / mode / rd; rec.mkdir(parents=True, exist_ok=True)
        (rec / f"{b}_fingerprint.json").write_text(json.dumps({"ckpt": {}, "code": VE.code_id(b), "videos": {}}))
    write_scores(mw, ids, {i: (0.6, 0.6) for i in ids}, {i: (4, 4) for i in ids})
    with pytest.raises(SystemExit, match="caption:videophy:c0.mp4"):
        DE.main(["table"] + base + ["--n_boot", "5", "--n_perm", "5", "--vp2_ckpt", ""])
    ev = out / "eval"; other = tmp_path / "elsewhere"; other.mkdir()
    import shutil
    shutil.rmtree(ev); os.symlink(other, ev)                                       # eval 이 밖을 가리킴
    with pytest.raises(SystemExit, match="symlink"):
        DE.main(["paths"] + base)


def test_vp2_caption_rule(tmp_path):
    cnt = lambda c: 150 + len(c.split())
    assert DE.first_sentence("A ball rolls.  Then it stops. More") == "A ball rolls."
    assert DE.first_sentence(" ".join(["w"] * 50)) == " ".join(["w"] * 40)         # 문장 끝이 없으면 앞 40 낱말
    assert DE.vp2_caption("A ball rolls. More", cnt) == ("A ball rolls.", 153)            # 한도 안이면 첫 문장 그대로
    cnt.encode = lambda c: list(c); cnt.decode = lambda t: "".join(t)                    # 가짜 tokenizer: token = 글자
    c, n = DE.vp2_caption("x " * 60 + "end.", cnt)                                     # 첫 문장 61 낱말 → 192 − 150 = 42 낱말까지
    assert len(c.split()) == 42 and n == 192
    one = lambda c: 150 + len(c); one.encode, one.decode = cnt.encode, cnt.decode
    assert DE.vp2_caption("y" * 100, one) == ("y" * 42, 192)                            # 낱말 하나여도 token 단위로 자름
    over = lambda c: 999; over.encode, over.decode = cnt.encode, cnt.decode
    for bad in ("long text.", ""):
        with pytest.raises(SystemExit, match="만들 수 없음"):
            DE.vp2_caption(bad, over)
    mw, data, vr, ids, base = setup(tmp_path)
    assert DE.main(["vp2caps"] + base) == 0
    d = mw / "_db_eval" / DKEY / "record" / "ft_32x48x5_fps16"
    rows = list(csv.DictReader(open(d / "captions_vp2.csv")))
    assert [r["video"] for r in rows] == [f"{i}.mp4" for i in ids[:6]] and rows[0]["caption"] == "a ball rolls down the ramp"
    j = json.load(open(d / "captions_vp2.json")); assert j["max_length"] == 256 and j["margin"] == 64 and j["max_tokens"] <= 192


def test_captions_keep_order_and_append(tmp_path, capsys):
    mw, data, vr, ids, base = setup(tmp_path); L = []
    d = mw / "_db_eval" / DKEY / "record" / "ft_32x48x5_fps16"
    names = lambda f: [r["video"] for r in csv.DictReader(open(d / f))]
    assert DE.main(["clips"] + base + ["--arms", "random"], loader=fake_loader(L)) == 0 and DE.main(["vp2caps"] + base + ["--arms", "random"]) == 0
    first = names("captions.csv"); assert first == ["c2.mp4", "c3.mp4", "c4.mp4", "c5.mp4"]
    old = (d / "captions.csv").read_bytes(); assert DE.main(["clips"] + base + ["--arms", "random"], loader=fake_loader(L)) == 0 and (d / "captions.csv").read_bytes() == old
    capsys.readouterr()
    assert DE.main(["clips"] + base + ["--arms", "motive,random", "--vp_batch", "3"], loader=fake_loader(L)) == 0 and DE.main(["vp2caps"] + base) == 0
    assert names("captions.csv") == names("captions_vp2.csv") == first + ["c0.mp4", "c1.mp4"] and "[warn]" in capsys.readouterr().out
    assert DE.main(["clips"] + base + ["--arms", "motive"], loader=fake_loader(L)) == 0 and len(names("captions.csv")) == 6   # 줄을 빼지 않음
    assert len(L) == 6                                                                                             # clip 은 id 마다 한 번


def test_videophy_eval_rescoring(tmp_path, monkeypatch):
    """공용 videophy_eval 의 실제 이어 하기: 뒤에 붙이면 새 영상만, 사이에 끼우면 옛 영상도 다시 잼. 줄이 늘어도 지문이 옛 점수를 거부하지 않음."""
    from utils_local.physbench import videophy_eval as VE
    vd, ck = tmp_path / "v", tmp_path / "ck"; vd.mkdir(); ck.mkdir(); (ck / "w").write_bytes(b"w"); seen = []
    for n in "abcdefghij":
        (vd / f"{n}.mp4").write_bytes(n.encode())

    def fake(a, todos, rec):
        seen.append(sorted({os.path.basename(v)[0] for t in todos.values() for v, _ in t}))
        for t, items in todos.items():
            with open(os.path.join(rec, f"videophy_{t}.csv"), "a", newline="") as f:
                csv.writer(f).writerows([[v, c, 0.6] for v, c in items])
    monkeypatch.setattr(VE, "videophy1", fake)

    def go(order, rec):
        cap = wcsv(tmp_path / "cap.csv", ["video", "caption"], [[f"{n}.mp4", "c"] for n in order])
        assert VE.main(["--bench", "videophy", "--videos", str(vd), "--captions", cap, "--ckpt", str(ck), "--eval_dir", str(tmp_path / "e"), "--record_dir", str(tmp_path / rec),
                        "--batch_size", "4", "--num_gpus", "1", "--shard_id", "0", "--num_shards", "1"]) == 0
    go("bcdefghi", "r1"); go("bcdefghi" + "aj", "r1")
    assert seen[1] == ["a", "j"]
    go("bcdefghi", "r2"); go("abcdefghij", "r2")
    assert seen[3] == list("abcdij")                                             # 사이에 끼우면 옛 b·c·d·i 도 다시
    assert len(list(csv.DictReader(open(tmp_path / "e" / "videophy_per_video.csv")))) == 10


def test_unsafe_ids_empty_and_inner_symlink(tmp_path):
    mw, data, vr, ids, base = setup(tmp_path); P = data / "lists" / "pool_valid.csv"; good = P.read_bytes()
    for bad in ("../x", "/abs", "a/b", "", ".hid", "a..b", "a\n"):
        wcsv(P, ["id", "video", "caption"], [[bad, "c0.mp4", "x"]])
        with pytest.raises(SystemExit, match="id"):
            DE.main(["clips"] + base, loader=fake_loader([]))
    P.write_bytes(good); assert DE.SAFE_ID.match("--_iRTHryQ_13_0to241")
    sel = DE.parse_db_cmd(base[1])["sel"]["motive"]; keep = open(sel).read(); open(sel, "w").write("id,rank\n")
    with pytest.raises(SystemExit, match="비었음"):
        DE.main(["clips"] + base, loader=fake_loader([]))
    open(sel, "w").write(keep)
    assert DE.main(["clips"] + base, loader=fake_loader([])) == 0
    rec = mw / "_db_eval" / DKEY / "record" / "ft_32x48x5_fps16" / "videophy"; rec.mkdir(parents=True); (tmp_path / "victim").write_text("v")
    os.symlink(tmp_path / "victim", rec / "videophy_sa.csv")
    for c in ("paths", "clips", "table"):
        with pytest.raises(SystemExit, match="symlink"):
            DE.main([c] + base)
    with pytest.raises(SystemExit, match="유한"):
        DE.dumps({"x": float("nan")})
