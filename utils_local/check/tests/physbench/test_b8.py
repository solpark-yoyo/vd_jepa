"""B8 (videophy_eval·bin_to_safetensors) 의 CPU 점검: 공식 inference 는 부르지 않음 (record csv 를 손으로 둠)."""
import csv
import json
import os

import pytest
import torch

from utils_local.check import bin_to_safetensors as BS
from utils_local.physbench import videophy_eval as VE


def _setup(tmp_path, n=3):
    vids = tmp_path / "v"; vids.mkdir()
    for i in range(n):
        (vids / f"p{i}.mp4").write_bytes(b"x" * (10 + i))
    cap = tmp_path / "cap.csv"
    cap.write_text("video,caption\n" + "".join(f"p{i}.mp4,c{i}\n" for i in range(n)))
    ck = tmp_path / "ck"; ck.mkdir(); (ck / "pytorch_model.bin").write_bytes(b"w")
    return vids, cap, ck


def _args(vids, cap, ck, rec, ev, *extra):
    return ["--bench", "videophy", "--videos", str(vids), "--captions", str(cap), "--ckpt", str(ck), "--record_dir", str(rec), "--eval_dir", str(ev), *extra]


def _write_scores(rec, vids, sa, pc):
    for t, vals in (("sa", sa), ("pc", pc)):
        with open(rec / f"videophy_{t}.csv", "a", newline="") as f:
            w = csv.writer(f)
            for name, v in vals.items():
                w.writerow([os.path.abspath(vids / name), "q", v])


def test_videophy_resume_restricted_and_validated(tmp_path, monkeypatch):
    vids, cap, ck = _setup(tmp_path)
    rec, ev = tmp_path / "rec", tmp_path / "ev"
    calls = []
    monkeypatch.setattr(VE, "videophy1", lambda a, todos, r: calls.append({t: [os.path.basename(v) for v, _ in x] for t, x in todos.items()}))
    with pytest.raises(SystemExit):                                   # 점수 없음 → 집계 거부
        VE.main(_args(vids, cap, ck, rec, ev))
    assert calls[-1] == {"sa": ["p0.mp4", "p1.mp4", "p2.mp4"], "pc": ["p0.mp4", "p1.mp4", "p2.mp4"]}
    # SA 는 다 끝나고 PC 는 p0 만, p1 의 PC 는 nan, 목록 밖 (old.mp4) 점수도 있음
    _write_scores(rec, vids, {"p0.mp4": 0.9, "p1.mp4": 0.2, "p2.mp4": 0.7, "old.mp4": 0.0}, {"p0.mp4": 0.6, "p1.mp4": "nan", "old.mp4": 0.0})
    with pytest.raises(SystemExit):
        VE.main(_args(vids, cap, ck, rec, ev))
    assert calls[-1] == {"sa": [], "pc": ["p0.mp4", "p1.mp4", "p2.mp4"]}   # SA·PC 따로, nan 은 미완; 빠진 것이 있는 batch (기본 8) 는 통째로 다시 (batch 구성 유지)
    with pytest.raises(SystemExit):
        VE.main(_args(vids, cap, ck, rec, ev, "--batch_size", "1"))
    assert calls[-1] == {"sa": [], "pc": ["p1.mp4", "p2.mp4"]}       # batch 1: 빠진 것만
    _write_scores(rec, vids, {}, {"p1.mp4": 0.4, "p2.mp4": 1.5})       # 1.5 는 범위 밖 → 미완
    with pytest.raises(SystemExit):
        VE.main(_args(vids, cap, ck, rec, ev))
    _write_scores(rec, vids, {}, {"p2.mp4": 0.8})
    assert VE.main(_args(vids, cap, ck, rec, ev)) == 0
    r = json.load(open(ev / "videophy.json"))
    assert r["n"] == 3 and r["PC"] == pytest.approx(2 / 3) and r["SA"] == pytest.approx(2 / 3)    # old.mp4 는 안 섞임
    assert r["PC_raw_mean"] == pytest.approx((0.6 + 0.4 + 0.8) / 3)


def test_videophy_missing_video_and_fingerprint(tmp_path, monkeypatch):
    vids, cap, ck = _setup(tmp_path)
    rec, ev = tmp_path / "rec", tmp_path / "ev"
    monkeypatch.setattr(VE, "videophy1", lambda a, todos, r: None)
    os.rename(vids / "p2.mp4", tmp_path / "p2.mp4")
    with pytest.raises(SystemExit, match="없음"):
        VE.main(_args(vids, cap, ck, rec, ev))
    os.rename(tmp_path / "p2.mp4", vids / "p2.mp4")
    rec.mkdir()
    _write_scores(rec, vids, {f"p{i}.mp4": 0.5 for i in range(3)}, {f"p{i}.mp4": 0.5 for i in range(3)})
    with pytest.raises(SystemExit, match="지문"):                     # 지문 없는 옛 점수는 안 씀
        VE.main(_args(vids, cap, ck, rec, ev))
    rec2 = tmp_path / "rec2"
    with pytest.raises(SystemExit):                                   # 새 폴더: 점수 없음 → 집계 거부 (지문은 남음)
        VE.main(_args(vids, cap, ck, rec2, ev))
    _write_scores(rec2, vids, {f"p{i}.mp4": 0.5 for i in range(3)}, {f"p{i}.mp4": 0.5 for i in range(3)})
    assert VE.main(_args(vids, cap, ck, rec2, ev)) == 0
    cap.write_text("video,caption\np0.mp4,changed\np1.mp4,c1\np2.mp4,c2\n")
    with pytest.raises(SystemExit, match="바뀜"):                     # caption 이 바뀌면 옛 점수 안 씀
        VE.main(_args(vids, cap, ck, rec2, ev))
    cap.write_text("video,caption\n" + "".join(f"p{i}.mp4,c{i}\n" for i in range(3)))
    (ck / "pytorch_model.bin").write_bytes(b"ww")
    with pytest.raises(SystemExit, match="ckpt"):                     # 평가기가 바뀌면 멈춤
        VE.main(_args(vids, cap, ck, rec2, ev))
    with pytest.raises(SystemExit, match="없음"):                     # 빈 목록
        empty = tmp_path / "e.csv"; empty.write_text("video,caption\n")
        VE.main(_args(vids, empty, ck, tmp_path / "rec3", ev))


def test_bin_to_safetensors_skip_and_conflict(tmp_path):
    d = tmp_path / "m"; d.mkdir()
    torch.save({"a": torch.arange(4.0), "b": torch.ones(2, 2)}, d / "pytorch_model.bin")
    assert BS.main([str(d)]) == 0
    rec = json.load(open(d / "safetensors_convert.json"))
    assert rec["verified"] and BS.can_skip(str(d), rec)
    (d / "model.safetensors").write_bytes(b"broken")                  # 출력이 바뀌면 건너뛰지 않음
    assert not BS.can_skip(str(d), rec)
    os.remove(d / "model.safetensors")
    assert BS.main([str(d)]) == 0 and os.path.exists(d / "model.safetensors")
    # shard 로 바꾸는데 단일 model.safetensors 가 남아 있으면 멈춤
    os.remove(d / "safetensors_convert.json")
    with pytest.raises(SystemExit, match="충돌"):
        BS.main([str(d), "--shard_gb", str(10 / (1 << 30))])
    old = {k: v for k, v in rec.items() if k not in ("out_size", "src_size")}
    assert not BS.can_skip(str(d), dict(old, verified=True))          # 옛 기록 (크기 없음) 은 다시 대조


# ---------------------------------------------------------------- 2026-11-17 Codex r2
def test_videophy_duplicate_video_rejected(tmp_path, monkeypatch):
    vids, cap, ck = _setup(tmp_path)
    monkeypatch.setattr(VE, "videophy1", lambda a, todos, r: None)
    cap.write_text("video,caption\np0.mp4,c0\np1.mp4,c1\np0.mp4,other\n")
    with pytest.raises(SystemExit, match="여러 번"):
        VE.main(_args(vids, cap, ck, tmp_path / "rec", tmp_path / "ev"))


def test_videophy2_zero_is_official_parse_failure(tmp_path, monkeypatch):
    """공식 inference.py 는 parse 실패에 0 을 적고 calculate_mean 은 그 0 을 넣음 → 유효 점수로 집계, parse_fail_n 따로."""
    vids, cap, ck = _setup(tmp_path)
    rec, ev = tmp_path / "rec", tmp_path / "ev"
    calls = []
    monkeypatch.setattr(VE, "videophy2", lambda a, todos, r: calls.append({t: len(x) for t, x in todos.items()}))
    a = ["--bench", "videophy2", "--videos", str(vids), "--captions", str(cap), "--ckpt", str(ck), "--record_dir", str(rec), "--eval_dir", str(ev)]
    with pytest.raises(SystemExit):
        VE.main(a)
    for t, vals in (("sa", [5, 0, 4]), ("pc", [4, 3, 0])):
        with open(rec / f"videophy2_{t}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["", "videopath", "caption", "score"])
            for i, v in enumerate(vals):
                w.writerow([i, os.path.abspath(vids / f"p{i}.mp4"), "q", v])
    assert VE.main(a) == 0 and calls[-1] == {"sa": 3, "pc": 3}       # 두 번째 실행: 0 도 끝난 것 → 다시 부르지 않음
    assert len(calls) == 1
    r = json.load(open(ev / "videophy2.json"))
    assert r["SA"]["mean"] == pytest.approx(3.0) and r["PC"]["mean"] == pytest.approx(7 / 3)
    assert r["parse_fail_n"] == {"SA": 1, "PC": 1} and r["SA_PC_both_ge4"] == pytest.approx(1 / 3)


def test_videophy_fingerprint_content_and_old_format(tmp_path, monkeypatch):
    vids, cap, ck = _setup(tmp_path)
    rec, ev = tmp_path / "rec", tmp_path / "ev"
    monkeypatch.setattr(VE, "videophy1", lambda a, todos, r: None)
    with pytest.raises(SystemExit):
        VE.main(_args(vids, cap, ck, rec, ev))
    fp = json.load(open(rec / "videophy_fingerprint.json"))
    assert fp["ckpt"]["fp_version"] == 2 and all("sha256" in v and "mtime" not in v for v in fp["videos"].values())
    _write_scores(rec, vids, {f"p{i}.mp4": 0.5 for i in range(3)}, {f"p{i}.mp4": 0.5 for i in range(3)})
    assert VE.main(_args(vids, cap, ck, rec, ev)) == 0
    st = os.stat(vids / "p0.mp4")
    (vids / "p0.mp4").write_bytes(b"y" * 10)                          # 같은 크기·같은 mtime 으로 내용만 바뀜
    os.utime(vids / "p0.mp4", ns=(st.st_atime_ns, st.st_mtime_ns))
    with pytest.raises(SystemExit, match="바뀜"):
        VE.main(_args(vids, cap, ck, rec, ev))
    (vids / "p0.mp4").write_bytes(b"x" * 10)
    # 옛 지문 (ckpt 크기만, video 초 단위 mtime) 은 옛 방식으로 맞춰 보고 새 지문으로 바꿔 씀
    old = {"bench": "videophy", "ckpt": {"path": str(ck), "files": VE.ckpt_id(str(ck), mtime=False)},
           "videos": {os.path.abspath(vids / f"p{i}.mp4"): VE.video_fp_v1(os.path.abspath(vids / f"p{i}.mp4"), f"c{i}") for i in range(3)}}
    json.dump(old, open(rec / "videophy_fingerprint.json", "w"))
    assert VE.main(_args(vids, cap, ck, rec, ev)) == 0
    assert json.load(open(rec / "videophy_fingerprint.json"))["ckpt"]["fp_version"] == 2
    st = os.stat(ck / "pytorch_model.bin")                             # ckpt: 같은 크기여도 mtime_ns 가 바뀌면 멈춤
    os.utime(ck / "pytorch_model.bin", ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
    with pytest.raises(SystemExit, match="ckpt"):
        VE.main(_args(vids, cap, ck, rec, ev))


def test_bin_to_safetensors_conflict_before_skip_and_verify(tmp_path, capsys):
    d = tmp_path / "m"; d.mkdir()
    torch.save({"a": torch.arange(4.0), "b": torch.ones(2, 2)}, d / "pytorch_model.bin")
    assert BS.main([str(d)]) == 0
    (d / "model.safetensors.index.json").write_text("{}")             # 변환 뒤 다른 꼴의 파일이 생김 → 건너뛰기 전에 멈춤
    with pytest.raises(SystemExit, match="충돌"):
        BS.main([str(d)])
    os.rename(d / "model.safetensors.index.json", tmp_path / "idx.moved")
    from safetensors.torch import save_file
    save_file({"a": torch.arange(4.0) + 1, "b": torch.ones(2, 2)}, str(d / "model.safetensors"), metadata={"format": "pt"})   # 같은 크기, 다른 값
    capsys.readouterr()
    assert BS.main([str(d)]) == 0 and "건너뜀" in capsys.readouterr().out                 # 기본: 크기만 → 못 잡음 (문서에 적음)
    assert BS.main([str(d), "--verify"]) == 1                                             # --verify: sha256 다름 → 다시 대조 → 값 다름
    assert not json.load(open(d / "safetensors_convert.json"))["verified"]


def test_bin_to_safetensors_shard_layout_change(tmp_path):
    d = tmp_path / "m"; d.mkdir()
    sd = {f"t{i}": torch.full((256,), float(i)) for i in range(4)}          # tensor 하나 1 KiB
    torch.save(sd, d / "pytorch_model.bin")
    gb = lambda kib: str(kib * 1024 / (1 << 30))
    # 옛 shard: 같은 파일 이름 (2 개) 이지만 다른 배치 (t0 | t1 t2 t3)
    from safetensors.torch import save_file
    save_file({"t0": sd["t0"]}, str(d / "model-00001-of-00002.safetensors"))
    save_file({k: sd[k] for k in ("t1", "t2", "t3")}, str(d / "model-00002-of-00002.safetensors"))
    assert BS.main([str(d), "--shard_gb", gb(2)]) == 0                       # 2 KiB → (t0 t1 | t2 t3): 옛 shard 는 다시 씀
    from safetensors import safe_open
    with safe_open(str(d / "model-00001-of-00002.safetensors"), "pt") as f:
        assert set(f.keys()) == {"t0", "t1"}
    rec = json.load(open(d / "safetensors_convert.json"))
    assert rec["verified"]
    assert rec["verified"] and BS.main([str(d), "--shard_gb", gb(2)]) == 0    # 같은 배치로 다시: 건너뜀
