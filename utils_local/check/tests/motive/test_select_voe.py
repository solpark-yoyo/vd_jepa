"""select voe (ours (VoE surprise) arm): VoE = mean_c rank(−S_c)/N, 큰 순 앞 K, 원자료 누락 시 멈춤, 같은 입력 재실행 no-op."""
import csv
import json
import os

import numpy as np
import pytest

from utils_local.motive import select as S
from utils_local.physical_aware.vjepa_proxy import extract as EX
from utils_local.physical_aware.vjepa_proxy.voe_bon import CFGS


def _setup(tmp_path, surprises, monkeypatch):
    root = tmp_path / "videos"; root.mkdir(); raw = tmp_path / "vjepa_raw_v2"; raw.mkdir()
    rows = []
    for i, s in enumerate(surprises):
        v = f"c{i}.mp4"; (root / v).write_bytes(f"clip{i}".encode())
        rows.append({"id": f"c{i}", "video": v, "caption": "x"})
        arr = {f"err_{c}": np.full((2, 1, 16, 16), s * (k + 1), np.float16) for k, c in enumerate(CFGS)}
        np.savez(EX.raw_path(str(raw), v), **arr)
    json.dump({"raw_ver": "v2", "pool_root": "videos", "center_sec": 4.0, "perts": ""}, open(raw / "condition.json", "w"))
    pl = tmp_path / "pool.csv"
    with open(pl, "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "video", "caption"]); w.writeheader(); w.writerows(rows)
    monkeypatch.setattr(EX, "raw_ok", lambda p, sha=None, ver=None: os.path.exists(p))
    return pl, raw, root


def _sel(out):
    return [r["id"] for r in csv.DictReader(open(os.path.join(out, "selected.csv")))]


def test_voe_picks_lowest_surprise(tmp_path, monkeypatch):
    pl, raw, root = _setup(tmp_path, [0.5, 0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.05], monkeypatch)
    out = tmp_path / "sel"
    argv = ["voe", "--pool_list", str(pl), "--raw", str(raw), "--video_root", str(root), "--frac", "0.3", "--out_dir", str(out)]
    assert S.main(argv) == 0
    assert _sel(out) == ["c9", "c1", "c5"]
    m = os.path.getmtime(out / "selection.json")
    assert S.main(argv) == 0 and os.path.getmtime(out / "selection.json") == m     # 같은 입력 = no-op


def test_voe_missing_raw_stops(tmp_path, monkeypatch):
    pl, raw, root = _setup(tmp_path, [0.5, 0.1, 0.9], monkeypatch)
    os.unlink(EX.raw_path(str(raw), "c1.mp4"))
    with pytest.raises(SystemExit):
        S.main(["voe", "--pool_list", str(pl), "--raw", str(raw), "--video_root", str(root), "--frac", "0.5", "--out_dir", str(tmp_path / "s")])


def test_voe_condition_center_sec(tmp_path, monkeypatch):
    """원자료 조건 확인 (Codex r2): center_sec ≠ 4.0 이거나 섭동이 있으면 멈춤."""
    pl, raw, root = _setup(tmp_path, [0.5, 0.1, 0.9], monkeypatch)
    argv = ["voe", "--pool_list", str(pl), "--raw", str(raw), "--video_root", str(root), "--frac", "0.5", "--out_dir", str(tmp_path / "s")]
    for c in ({"raw_ver": "v2", "pool_root": "videos", "center_sec": 2.0, "perts": ""},
              {"raw_ver": "v2", "pool_root": "videos", "perts": ""},
              {"raw_ver": "v2", "pool_root": "videos", "center_sec": 4.0, "perts": "blur"}):
        json.dump(c, open(raw / "condition.json", "w"))
        with pytest.raises(SystemExit):
            S.main(argv)
