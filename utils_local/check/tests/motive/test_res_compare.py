"""[motive] res_compare CPU 시험: 비율·짝 Δ·VBench 유무·깨짐 표시 세기·영상/caption 불일치 멈춤·contact sheet 이어 하기."""
import csv
import json

import av
import numpy as np
import pytest

from utils_local.motive import res_compare as RC
from utils_local.phyco import arm_eval as AE

A, B = "vpfirst4_seed0_48x64x9", "vpfirst4_seed0_32x48x9"
V = [f"v{i}_s0.mp4" for i in range(4)]


def wcsv(p, head, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        csv.writer(f).writerows([head] + rows)


def load(d):
    """<A>_vs_<B>/<hash>/ 가운데 가장 나중 표."""
    return json.load(open(max(d.glob("*/res_compare.json"), key=lambda f: f.stat().st_mtime_ns)))


def mp4(p, h, w, val, n=9):
    p.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(p), "w") as c:
        s = c.add_stream("libx264", rate=16); s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        for k in range(n):
            for x in s.encode(av.VideoFrame.from_ndarray(np.full((h, w, 3), min(255, val + k * 10), np.uint8), format="rgb24")):
                c.mux(x)
        for x in s.encode():
            c.mux(x)


def setup(tmp_path, vb=True):
    base = tmp_path / "motive" / "base"
    for s, pc, hw in ((A, [5, 5, 4, 2], (48, 64)), (B, [5, 2, 2, 2], (32, 48))):
        wcsv(base / "record" / s / "captions.csv", ["video", "caption"], [[v, f"a ball, #{i}"] for i, v in enumerate(V)])
        wcsv(base / "eval" / "videophy" / s / "videophy_per_video.csv", ["video", "caption", "sa", "pc"], [[v, "c", 0.6, 0.4] for v in V])
        wcsv(base / "eval" / "videophy2" / s / "videophy2_per_video.csv", ["video", "caption", "sa", "pc"], [[v, "c", 4, p] for v, p in zip(V, pc)])
        for i, v in enumerate(V):
            mp4(base / "results" / s / v, *hw, 20 * i)
    if vb:
        p = base / "eval" / "vbench" / A / "iq=longer"; p.mkdir(parents=True)
        (p / "vbench.json").write_text(json.dumps({"dims": {"imaging_quality": {"score": 0.5}}}))
    return base, ["--base_dir", str(base), "--settings", f"{A},{B}"]


def test_table(tmp_path):
    base, arg = setup(tmp_path)
    assert RC.main(["table"] + arg + ["--n_boot", "200"]) == 0
    d = base.parent / "_tables" / "res_compare" / f"{A}_vs_{B}"
    r = load(d); m = r["metrics"]["vp2_pc4"]
    assert m[A]["mean"] == 0.75 and m[B]["mean"] == 0.25 and m["diff"]["diff"] == 0.5 and m["diff"]["ci95"] == AE.boot([0, 1, 1, 0], 200, 0)
    assert "dd" not in r["metrics"] and r["vbench"][B] is None and r["broken"] is None
    assert "| VBench imaging_quality | 0.500 | — | — | — |" in next(d.glob("*/res_compare.md")).read_text()


def test_broken_labels(tmp_path):
    base, arg = setup(tmp_path)
    lab = base / "record" / "res_compare" / f"{A}_vs_{B}" / "broken_labels.csv"; head = ["video", "setting", "broken", "note"]
    wcsv(lab, head, [[V[0], B, "1", "x"], [V[1], B, "0", ""], [V[2], B, "", ""]])
    assert RC.main(["table"] + arg + ["--n_boot", "20"]) == 0
    r = load(base.parent / "_tables" / "res_compare" / f"{A}_vs_{B}")["broken"]
    assert r[B] == {"broken": 1, "labeled": 2, "unlabeled": 2} and r[A] == {"broken": 0, "labeled": 0, "unlabeled": 4}
    for bad in ([V[0], B, "2", ""], ["zz.mp4", B, "1", ""], [V[0], "other", "1", ""]):
        wcsv(lab, head, [bad])
        with pytest.raises(SystemExit):
            RC.main(["table"] + arg)
    wcsv(lab, head, [[V[0], B, "1", ""]] * 2)
    with pytest.raises(SystemExit, match="겹친"):
        RC.main(["table"] + arg)


def test_mismatch_stops(tmp_path):
    base, arg = setup(tmp_path)
    wcsv(base / "eval" / "videophy2" / B / "videophy2_per_video.csv", ["video", "caption", "sa", "pc"], [[v, "c", 4, 0] for v in V])
    with pytest.raises(SystemExit, match="범위 밖"):
        RC.main(["table"] + arg)
    wcsv(base / "record" / B / "captions.csv", ["video", "caption"], [[v, "other"] for v in V])
    with pytest.raises(SystemExit, match="caption"):
        RC.main(["table"] + arg)


def test_sheets_resume(tmp_path, monkeypatch):
    base, arg = setup(tmp_path); calls = []
    real = RC.sheet
    monkeypatch.setattr(RC, "sheet", lambda *a, **k: (calls.append(1), real(*a, **k)))
    assert RC.main(["sheets"] + arg) == 0 and len(calls) == 4
    fs = sorted((base / "record" / "res_compare" / f"{A}_vs_{B}" / "sheets").glob("*.jpg"))
    assert [f.name for f in fs][0] == "00_a_ball_0_v0_s0.jpg" and len(fs) == 4
    from PIL import Image
    assert Image.open(fs[0]).size == (5 * 320, 18 + 16 + 240 + 16 + 213)                  # 5 장 × 두 해상도 위아래
    log = base / "record" / "res_compare" / f"{A}_vs_{B}" / "sheets.jsonl"; whole = log.read_text()
    log.write_text(whole + '{"video": "v0')                                              # 끊긴 마지막 줄
    assert RC.main(["sheets"] + arg) == 0 and len(calls) == 4 and log.read_text() == whole
    mp4(base / "results" / B / V[2], 32, 48, 200)                                        # 영상이 바뀌면 그 장만 다시
    assert RC.main(["sheets"] + arg) == 0 and len(calls) == 5


def test_nonfinite_vbench_and_output_key(tmp_path):
    base, arg = setup(tmp_path); d = base.parent / "_tables" / "res_compare" / f"{A}_vs_{B}"
    for nb in ("20", "30"):
        assert RC.main(["table"] + arg + ["--n_boot", nb]) == 0
    assert RC.main(["table"] + arg + ["--n_boot", "30"]) == 0 and len(list(d.iterdir())) == 2      # 설정마다 폴더, 같은 설정은 같은 폴더
    o = ["--out_dir", str(tmp_path / "o")]
    assert RC.main(["table"] + arg + ["--n_boot", "20"] + o) == 0
    with pytest.raises(SystemExit, match="다른 설정"):
        RC.main(["table"] + arg + ["--n_boot", "30"] + o)
    for bad in ("NaN", "Infinity", "1.5"):
        (base / "eval" / "vbench" / A / "iq=longer" / "vbench.json").write_text('{"dims": {"imaging_quality": {"score": %s}}}' % bad)
        with pytest.raises(SystemExit, match="VBench"):
            RC.main(["table"] + arg)
