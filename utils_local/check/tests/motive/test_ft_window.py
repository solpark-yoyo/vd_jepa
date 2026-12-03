"""ft_window·wmreward_ftwin·select --window ft (CPU): FT 구간 (처음 81/16 초) lossless 자르기, 이어 하기, 24 fps 122 frame, 공용 extract 의 center_sec 0
이 clip 전체를 봄, 기본 (가운데 4 초) 선택과 섞이지 않음, 기존 arm 의 지문이 그대로."""
import csv
import hashlib
import json
import os
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from utils_local.motive import clip_io
from utils_local.motive import common as C
from utils_local.motive import ft_window as FW
from utils_local.motive import select as S
from utils_local.motive import wmreward_ftwin as WF
from utils_local.motive import wmreward_pool as WP
from utils_local.physical_aware.vjepa_proxy import extract as EX
from utils_local.physical_aware.vjepa_proxy.voe_bon import CFGS

RATES = [Fraction(24), Fraction(25), Fraction(30), Fraction(2997, 100), Fraction(2997, 125), Fraction(30000, 1001)]


def _src(path, n, rate, fmt="yuv420p"):
    """frame 마다 다른 무늬의 원본 (B-frame 있는 보통 h264)."""
    import av
    rng = np.random.default_rng(n)
    base = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=rate); s.width, s.height, s.pix_fmt = 64, 48, fmt
        for k in range(n):
            for p in s.encode(av.VideoFrame.from_ndarray(np.roll(base, k, axis=1), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def _yuv(path, n=None):
    import av
    out = []
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            if n is not None and len(out) == n:
                break
            out.append(f.to_ndarray())
    return out


def _csv(p, rows, types=False):
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "video", "caption"] + (["motion_type"] if types else []))
        w.writerows([[i, i + ".mp4", "c"] + (["spin"] if types else []) for i in rows])
    return p


@pytest.fixture
def pool(tmp_path):
    root = tmp_path / "src"; root.mkdir()
    ids = [f"p{k}" for k in range(len(RATES))] + ["q0"]
    for i, r in zip(ids, RATES + [Fraction(25)]):
        _src(root / f"{i}.mp4", FW.n_src(r) + 20, r)
    return tmp_path, root, _csv(tmp_path / "pool_valid.csv", ids[:-1]), _csv(tmp_path / "queries_valid.csv", ids[-1:], True), tmp_path / "ftwin_clips"


def _cut(pool):
    tmp, root, pl, ql, out = pool
    return FW.main(["--list", str(pl), str(ql), "--video_root", str(root), "--out", str(out), "--workers", "2", "--batch_size", "3"])


@pytest.mark.parametrize("r", RATES)
def test_window_covers_ft_frames(r):
    """구간 = 0 초부터 81/16 초 앞까지, clip_io 가 보는 81 frame 을 모두 포함, 24 fps 로 122 frame."""
    n = FW.n_src(r)
    assert (n - 1) / r < Fraction(81, 16) <= n / r
    idx = clip_io.src_indices(81, r, 16)
    assert idx[0] == 0 and idx[-1] < n and FW.n24(n, r) == FW.N24


def test_cut_lossless_resume(pool):
    tmp, root, pl, ql, out = pool
    assert _cut(pool) == 0
    for k, r in enumerate(RATES):
        n = FW.n_src(r); a, b = _yuv(root / f"p{k}.mp4", n), _yuv(out / f"p{k}.mp4")
        assert len(b) == n and all(np.array_equal(x, y) for x, y in zip(a, b))       # 화소 그대로, 0 번 frame 부터
        from decord import VideoReader
        vr = VideoReader(str(out / f"p{k}.mp4"))
        assert len(vr) == n and abs(vr.get_avg_fps() - float(r)) < 1e-3
        assert torch.equal(clip_io.load_clip(str(out / f"p{k}.mp4"), 81, 16, 32, 48), clip_io.load_clip(str(root / f"p{k}.mp4"), 81, 16, 32, 48))
    m = {f: os.stat(out / f).st_mtime_ns for f in os.listdir(out) if f.endswith(".mp4")}
    assert _cut(pool) == 0 and all(os.stat(out / f).st_mtime_ns == t for f, t in m.items())     # 이어 하기
    (out / "p1.mp4").write_bytes(b"broken"); _src(root / "p2.mp4", 400, RATES[2])              # 결과가 깨짐·원본이 바뀜 → 그 둘만 다시
    with pytest.raises(SystemExit, match="ftwin clip 2"):
        FW.verify(str(out), C.read_rows(str(pl), ("id", "video")), str(root))
    assert _cut(pool) == 0
    ch = [f for f, t in m.items() if os.stat(out / f).st_mtime_ns != t]
    assert sorted(ch) == ["p1.mp4", "p2.mp4"] and FW.verify(str(out), C.read_rows(str(pl), ("id", "video")), str(root))
    assert not [f for f in os.listdir(out) if ".tmp." in f]


def test_cut_errors(pool):
    tmp, root, pl, ql, out = pool
    _src(root / "p0.mp4", 60, RATES[0])                                                      # 짧음 → 그 clip 만 실패, rc 1
    assert _cut(pool) == 1 and not (out / "p0.mp4").exists() and (out / "p1.mp4").exists()
    with pytest.raises(SystemExit):
        FW.main(["--list", str(pl), "--video_root", str(root), "--out", str(tmp / "other")])  # 폴더 이름
    cf = json.load(open(out / "condition.json")); json.dump(dict(cf, v="old"), open(out / "condition.json", "w"))
    with pytest.raises(SystemExit, match="다른 설정"):
        _cut(pool)
    os.unlink(out / "condition.json")
    with pytest.raises(SystemExit, match="condition"):
        _cut(pool)
    with pytest.raises(SystemExit, match="원본을 덮어씀"):
        (tmp / "x").mkdir(); (tmp / "x" / "ftwin_clips").mkdir()
        FW.main(["--list", str(pl), "--video_root", str(tmp / "x" / "ftwin_clips"), "--out", str(tmp / "x" / "ftwin_clips")])


def test_extract_whole_clip(pool):
    """공용 extract.load_clip (center_sec 0, base_fps 24) 이 ftwin clip 전체 = 122 frame 을 쓰고, wmreward_ftwin 과 같은 frame."""
    tmp, root, pl, ql, out = pool
    assert _cut(pool) == 0
    wm = SimpleNamespace(build_pt_video_transform=lambda size: (lambda v: v.permute(1, 0, 2, 3)))
    for k in (0, 2, 4):
        p = str(out / f"p{k}.mp4")
        x = EX.load_clip(wm, p, "cpu", EX.BASE_FPS["v2"], 0.0)
        fr, _ = WF.load_whole(p, 0, 24.0)
        assert x.shape[1] == FW.N24 == len(fr)
        assert torch.allclose(x.permute(1, 2, 3, 0), torch.from_numpy(fr).float(), atol=1e-3)
        assert len(EX.windows(FW.N24, 4)) == 4
    with pytest.raises(RuntimeError):
        WF.whole_idx(100, 24.0)
    cover = lambda s: [f for w in EX.windows(FW.N24, s) for f in range(w * s, (w + EX.WIN) * s, s)]
    assert len(EX.windows(FW.N24, 1)) == 27 and max(cover(1)) == 119 and max(cover(4)) == 108   # docstring·condition 에 적은 덮는 frame


def test_unsupported_fps(tmp_path, capsys):
    """16 fps 원본 (81 frame, FT 에는 쓸 수 있음) 은 24 fps 121 frame → 조용히 지나가지 않고 이유와 함께 실패 (Codex r1)."""
    root = tmp_path / "src"; root.mkdir(); out = tmp_path / "ftwin_clips"
    _src(root / "a.mp4", 100, Fraction(16)); _src(root / "b.mp4", 160, Fraction(25))
    assert clip_io.load_clip(str(root / "a.mp4"), 81, 16, 32, 48) is not None and FW.n24(81, 16) == 121
    pl = _csv(tmp_path / "p.csv", ["a", "b"])
    assert FW.main(["--list", str(pl), "--video_root", str(root), "--out", str(out)]) == 1
    assert "지원하지 않는 원본 fps 16" in capsys.readouterr().out and not (out / "a.mp4").exists() and (out / "b.mp4").exists()
    with pytest.raises(SystemExit, match="81/16"):
        FW.main(["--list", str(pl), "--video_root", str(root), "--out", str(tmp_path / "z" / "ftwin_clips"), "--T", "49"])


def _wm(pool, monkeypatch, out="wm", extra=()):
    tmp, root, pl, ql, clips = pool
    monkeypatch.setenv("MOTIVE_WM_FACTORY", "utils_local.check.tests.motive.wm_fakes:make"); monkeypatch.setenv("MG_SKIP_CUDA_CHECK", "1")
    return WF.main(["--pool_list", str(pl), "--video_root", str(clips), "--src_root", str(root), "--out", str(tmp / out / "scores.jsonl"),
                    "--device", "cpu", "--batch_size", "2"] + list(extra))


def test_wmreward_ftwin(pool, monkeypatch):
    tmp, root, pl, ql, clips = pool
    assert _cut(pool) == 0 and _wm(pool, monkeypatch, extra=["--num_gpus", "1"]) == 0
    rec = [json.loads(x) for x in open(tmp / "wm" / "scores.jsonl")]; cond = json.load(open(tmp / "wm" / "condition.json"))
    assert {r["n_frames"] for r in rec} == {122} and cond["window"] == "ft" and cond["center_sec"] == 81 / 16
    assert WP.load_center.__name__ == "load_center" and WP.clip_cond.__name__ == "clip_cond"     # 바꿔 끼운 것을 되돌림
    monkeypatch.setenv("MG_TEST_DEVICES", "0,1")
    assert _wm(pool, monkeypatch, "wm2", ["--num_gpus", "2"]) == 0
    assert (tmp / "wm" / "scores.csv").read_bytes() == (tmp / "wm2" / "scores.csv").read_bytes()
    sel = ["wmreward", "--pool_list", str(pl), "--scores", str(tmp / "wm" / "scores.csv"), "--video_root", str(clips), "--frac", "0.5"]
    with pytest.raises(SystemExit, match="--window ft"):                                       # 기본 선택에 ftwin 점수가 섞이지 않음
        S.main(sel + ["--out_dir", str(tmp / "s0")])
    ft = sel + ["--window", "ft", "--src_root", str(root), "--out_dir", str(tmp / "s1")]
    assert S.main(ft) == 0
    js = json.load(open(tmp / "s1" / "selection.json"))
    assert js["window"]["name"] == "ft" and js["window"]["ftwin_fp"] == cond["ftwin_fp"] and js["K"] == 3
    sc = {r["id"]: float(r["surprise"]) for r in csv.DictReader(open(tmp / "wm" / "scores.csv"))}
    assert [r["id"] for r in csv.DictReader(open(tmp / "s1" / "selected.csv"))] == sorted(sc, key=lambda i: (sc[i], i))[:3]
    m0 = os.stat(tmp / "s1" / "selected.csv").st_mtime_ns
    assert S.main(ft) == 0 and os.stat(tmp / "s1" / "selected.csv").st_mtime_ns == m0 and S._WINDOW is None
    json.dump(dict(cond, window="center"), open(tmp / "wm" / "condition.json", "w"))            # 가운데 4 초 점수를 ft 로 쓰지 않음
    with pytest.raises(SystemExit, match="wmreward_ftwin"):
        S.main(ft[:-1] + [str(tmp / "s2")])


def _raw(d, root, clips, ids, center=0.0):
    raw = d / "vjepa_raw_v2"; raw.mkdir(parents=True)
    rng = np.random.default_rng(len(ids))
    for i in ids:
        arr = {f"err_{c}": rng.random((4, 2, 16, 16)).astype(np.float16) for c in CFGS}
        np.savez(EX.raw_path(str(raw), i + ".mp4"), feat_s4f=rng.normal(size=(4, 8, 16)).astype(np.float16), **arr)
    json.dump({"raw_ver": "v2", "pool_root": os.path.relpath(os.path.realpath(clips), EX.ROOT), "center_sec": center, "perts": "", "configs": [1]},
              open(raw / "condition.json", "w"))
    return raw


def test_select_voe_vjepa_ft(pool, monkeypatch):
    tmp, root, pl, ql, clips = pool
    monkeypatch.setattr(EX, "raw_ok", lambda p, sha=None, ver=None: os.path.exists(p))
    assert _cut(pool) == 0
    pid = [f"p{k}" for k in range(len(RATES))]
    praw, qraw = _raw(tmp / "a", root, clips, pid), _raw(tmp / "b", root, clips, ["q0"])
    for cmd, extra in [("voe", ["--raw", str(praw)]),
                       ("vjepa_feat", ["--pool_raw", str(praw), "--query_raw", str(qraw), "--query_list", str(ql)])]:
        base = [cmd, "--pool_list", str(pl), "--video_root", str(clips), "--frac", "0.5"] + extra
        with pytest.raises(SystemExit):                                                       # 기본 모드는 ftwin 원자료를 받지 않음
            S.main(base + ["--out_dir", str(tmp / f"{cmd}_c")])
        with pytest.raises(SystemExit, match="src_root"):
            S.main(base + ["--window", "ft", "--out_dir", str(tmp / f"{cmd}_n")])
        ft = base + ["--window", "ft", "--src_root", str(root), "--out_dir", str(tmp / f"{cmd}_ft")]
        assert S.main(ft) == 0 and S.main(ft) == 0
        js = json.load(open(tmp / f"{cmd}_ft" / "selection.json"))
        assert js["window"]["name"] == "ft" and js["K"] == 3 and S._WINDOW is None and S.raw_cond.__name__ == "raw_cond"
    bad = _raw(tmp / "c", root, clips, pid, center=4.0)                                      # 가운데 4 초 원자료를 ft 로 쓰지 않음
    with pytest.raises(SystemExit, match="center_sec"):
        S.main(["voe", "--pool_list", str(pl), "--video_root", str(clips), "--raw", str(bad), "--window", "ft", "--src_root", str(root), "--out_dir", str(tmp / "v3")])
    _src(root / "p0.mp4", 300, RATES[0])                                                     # 원본이 바뀜 → 멈춤
    with pytest.raises(SystemExit, match="ftwin clip 1"):
        S.main(["voe", "--pool_list", str(pl), "--video_root", str(clips), "--raw", str(praw), "--window", "ft", "--src_root", str(root), "--out_dir", str(tmp / "v4")])
    assert S._WINDOW is None


def test_existing_arm_identity_frozen():
    """기존 wmreward·vjepa_feat arm (a6000_12h, 2026-11-30) 의 condition·selection.json 에 적힌 source 지문. 이 시험이 깨지면 그 arm 이 다시 안 돎."""
    assert hashlib.sha256(open(WP.__file__, "rb").read()).hexdigest().startswith("95a25537a9d89dcf")
    assert S.rule_code_sha(S.run_wmreward, S.check_min_seconds, S.n_select) == "e0ac91e9b9882007"
    assert S.rule_code_sha(S.run_vjepa_feat, S.clip_embed, S.raw_cond, S.motive_rank, S.read_queries, S.query_loss, S.n_select) == "73c5264dfdcc0b1b"
    assert S.fingerprint({"a": 1}) == hashlib.sha256(b'{"a": 1}').hexdigest()[:16]
