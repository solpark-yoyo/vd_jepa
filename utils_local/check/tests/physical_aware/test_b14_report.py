"""B14 보고 (CPU): 새 workdir 꼴 (2026-11-18, method 설정 폴더 + 평가 설정) 의 표·같은 조건 확인이 옛 꼴 (eval/<arm>) 과 같은 값인지."""
import csv
import json
import os

import pytest

from utils_local.common import wd_layout as W
from utils_local.physical_aware import b14_report as R

S = "vp10_seed42_256x448x17"
GEN = {"ckpt_fp": "a", "H": 256, "W": 448, "T": 17, "nfe": 20, "guidance": 5.0, "fps": 24, "negative_sha": "n", "max_sequence_length": 512}


def _write(ev, rec, scores, vp2=True, gen=GEN):
    for b in ("videophy",) + (("videophy2",) if vp2 else ()):
        d = ev[b]; os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{b}_per_video.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
            for v, (sa, pc) in scores.items():
                w.writerow([v, f"cap {v}", sa * (5 if b == "videophy2" else 1), pc * (5 if b == "videophy2" else 1)])
        os.makedirs(os.path.join(rec, "videophy"), exist_ok=True)
        json.dump({"ckpt": {"path": f"/ck/{b}", "files": "f"}}, open(os.path.join(rec, "videophy", f"{b}_fingerprint.json"), "w"))
    os.makedirs(os.path.join(rec, "gen"), exist_ok=True)
    json.dump(gen, open(os.path.join(rec, "gen", "gen_conf.json"), "w"))


def _new(root, method, kv, scores, **k):
    m = W.method_dir(str(root), "Wan", method, kv)
    _write({b: W.eval_dir(m, b, S) for b in ("videophy", "videophy2")}, W.record_dir(m, S), scores, **k)
    return m


def _old(root, arm, scores, **k):
    ev = os.path.join(root, "B14", "eval", arm)
    _write({"videophy": ev, "videophy2": ev}, os.path.join(root, "B14", "record", arm), scores, **k)
    return ev


SC = {"p00_s42.mp4": (0.6, 0.4), "p01_s42.mp4": (0.7, 0.9)}
KV = {"res": "256x448x17", "clips": "8", "steps": "40", "lr": "1e-4", "rank": "16", "lam_mode": "sched", "lam": "0.1", "batch": "1", "seed": "0"}


def test_table_new_equals_old(tmp_path):
    m = _new(tmp_path, "pgml_loss", KV, SC)
    assert "/pgml/res=256x448x17/clips=8/steps=40/lr=1e-4/rank=16/lam=0.1/batch=1/seed=0" in m
    o = _old(tmp_path, "pgml_loss_t1", SC)
    b = _new(tmp_path, "baseline", {}, SC)
    rn = R.table([("PGML", m), ("baseline", b)], str(tmp_path / "t_new"), S)
    ro = R.table([("PGML", o)], str(tmp_path / "t_old"))
    assert rn[0] == ro[0] and rn[0]["VideoPhy SA ↑"] == 100.0 and rn[0]["VideoPhy PC ↑"] == 50.0
    rows = list(csv.DictReader(open(tmp_path / "t_new.csv")))
    assert [r["arm"] for r in rows] == ["PGML", "baseline"] and rows[0]["VideoPhy-2 SA ↑"] == "0.0" and rows[0]["VideoPhy-2 PC ↑"] == "50.0"   # VP2 = ×5
    R.same_cond([m, b], True, S)
    with pytest.raises(SystemExit):
        R.table([("x", str(tmp_path / "none"))], str(tmp_path / "t3"), S)


def test_same_cond_detects_gen_diff(tmp_path):
    m = _new(tmp_path, "pgml_loss", KV, SC)
    b = _new(tmp_path, "baseline", {}, SC, gen=dict(GEN, nfe=50))
    with pytest.raises(SystemExit):
        R.same_cond([m, b], True, S)


def test_cli_label_with_equals_in_path(tmp_path):
    m = _new(tmp_path, "ours_trans_loss", KV, SC)
    assert R.main(["table", "--setting", S, "--arm", f"ours (lpmc_trans)={m}", "--out", str(tmp_path / "t")]) == 0
    assert list(csv.DictReader(open(tmp_path / "t.csv")))[0]["arm"] == "ours (lpmc_trans)"


@pytest.mark.parametrize("bad", ["nan", "inf", "1.5", "-0.1"])
def test_table_rejects_bad_videophy_score(tmp_path, bad):
    m = _new(tmp_path, "pgml_loss", KV, SC)
    p = os.path.join(W.eval_dir(m, "videophy", S), "videophy_per_video.csv")
    rows = list(csv.reader(open(p))); rows[1][2] = bad
    csv.writer(open(p, "w", newline="")).writerows(rows)
    with pytest.raises(SystemExit, match="videophy 점수"):
        R.table([("PGML", m)], str(tmp_path / "t"), S)
    assert not os.path.exists(tmp_path / "t.csv")


def test_table_rejects_bad_videophy2_score(tmp_path):
    m = _new(tmp_path, "pgml_loss", KV, SC)
    p = os.path.join(W.eval_dir(m, "videophy2", S), "videophy2_per_video.csv")
    rows = list(csv.reader(open(p))); rows[1][3] = "5.5"                # VideoPhy-2 범위 0–5
    csv.writer(open(p, "w", newline="")).writerows(rows)
    with pytest.raises(SystemExit, match="videophy2 점수"):
        R.table([("PGML", m)], str(tmp_path / "t"), S)


@pytest.mark.parametrize("gen", [{}, dict(GEN, nfe=None), dict(GEN, ckpt_fp="")])
def test_same_cond_rejects_empty_gen(tmp_path, gen):
    m = _new(tmp_path, "pgml_loss", KV, SC, gen=gen)
    b = _new(tmp_path, "baseline", {}, SC, gen=gen)
    with pytest.raises(SystemExit, match="필수 key"):
        R.same_cond([m, b], True, S)


def _gen_list(m, videos):
    rec = W.record_dir(m, S)
    with open(os.path.join(rec, "gen", "list.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"])
        for v in videos:
            w.writerow([f"videos/{v}", v[:3], 42, f"cap {v}"])


def test_same_cond_requires_full_evaluation_of_gen_list(tmp_path):
    """평가 csv 가 생성 목록의 일부만 담으면 (부분 평가) 표에 묶지 않음; 정확히 같으면 통과."""
    m = _new(tmp_path, "pgml_loss", KV, SC)
    _gen_list(m, list(SC))
    R.same_cond([m], True, S)
    _gen_list(m, list(SC) + ["p02_s42.mp4"])
    with pytest.raises(SystemExit, match="생성 목록과 다름"):
        R.same_cond([m], True, S)


def test_same_cond_rejects_empty_evaluation(tmp_path):
    m = _new(tmp_path, "pgml_loss", KV, {})
    with pytest.raises(SystemExit, match="비어 있음"):
        R.same_cond([m], True, S)


def test_same_cond_uses_captions_csv_without_gen_list(tmp_path):
    """CogVideoX 꼴: gen/list.csv 없이 record/<setting>/captions.csv 가 생성 목록."""
    m = _new(tmp_path, "pgml_loss", KV, SC)
    with open(os.path.join(W.record_dir(m, S), "captions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption"]); w.writerow(["p00_s42.mp4", "cap p00_s42.mp4"])
    with pytest.raises(SystemExit, match="생성 목록과 다름"):
        R.same_cond([m], True, S)


def test_table_vp2_off_ignores_videophy2(tmp_path):
    """--vp2 0: same 이 검사하지 않은 VideoPhy-2 csv 를 읽지도 표시하지도 않음 (범위 밖 값이 있어도 멈추지 않고 빈칸)."""
    m = _new(tmp_path, "pgml_loss", KV, SC)
    with open(os.path.join(W.eval_dir(m, "videophy2", S), "videophy2_per_video.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"]); w.writerow(["p00_s42.mp4", "c", 99, 99])
    assert R.main(["table", "--setting", S, "--vp2", "0", "--arm", f"PGML={m}", "--out", str(tmp_path / "t")]) == 0
    r = list(csv.DictReader(open(tmp_path / "t.csv")))[0]
    assert r["VideoPhy-2 SA ↑"] == "" and r["VideoPhy-2 PC ↑"] == "" and r["VideoPhy SA ↑"] == "100.0"
    with pytest.raises(SystemExit):
        R.main(["table", "--setting", S, "--arm", f"PGML={m}", "--out", str(tmp_path / "t2")])
