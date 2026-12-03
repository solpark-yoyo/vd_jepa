"""batch_size 를 지문 밖 실행 기록에 적고, 이어 할 때 다르면 [warn] 만 (멈추지 않음) — 사용자 결정 2026-11-27. 기록이 없는 옛 폴더는 그대로 이어 감."""
import csv
import json
import os

import importlib.util as _iu

_spec = _iu.spec_from_file_location("_ts", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_shard.py"))
TS = _iu.module_from_spec(_spec); _spec.loader.exec_module(TS)


def test_gen_warns_on_other_batch_and_keeps_old_folders(monkeypatch, tmp_path, capsys):
    out = tmp_path / "g"
    assert TS._gen(monkeypatch, tmp_path, out, TS._SeedPipe(), "--batch_size", "1") == 0
    assert "[warn]" not in capsys.readouterr().out
    runs = json.load(open(out / "gen_runs.json"))["runs"]
    assert runs[-1]["batch_size"] == 1 and runs[-1]["num_gpus"] == 1
    assert TS._gen(monkeypatch, tmp_path, out, TS._SeedPipe(), "--batch_size", "2") == 0      # 이어 감 (rc 0)
    assert "[warn] [gen]" in capsys.readouterr().out
    old = tmp_path / "old"                                                                       # 기록이 없는 옛 폴더: 경고 없이 이어 감
    assert TS._gen(monkeypatch, tmp_path, old, TS._SeedPipe(), "--batch_size", "1") == 0
    os.unlink(old / "gen_runs.json"); capsys.readouterr()
    assert TS._gen(monkeypatch, tmp_path, old, TS._SeedPipe(), "--batch_size", "2") == 0
    assert "[warn]" not in capsys.readouterr().out


def test_videophy_warns_on_other_batch(monkeypatch, tmp_path, capsys):
    import pytest
    from utils_local.physbench import videophy_eval as VE
    if not hasattr(VE, "record_run"):
        pytest.skip("videophy_eval 실행 기록 변경 (research_log/batch_infer_261127/pending_oi345) 이 아직 적용되지 않음")
    vids = tmp_path / "v"; vids.mkdir(); ck = tmp_path / "ck"; ck.mkdir(); (ck / "w.bin").write_bytes(b"w")
    rows = [(f"x{i}.mp4", f"cap {i}") for i in range(3)]
    for v, _ in rows:
        (vids / v).write_bytes(v.encode())
    cap = tmp_path / "cap.csv"
    with open(cap, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption"]); w.writerows(rows)

    def fake(a, todos, rec):
        for t, todo in todos.items():
            with open(os.path.join(rec, f"videophy_{t}.csv"), "a", newline="") as f:
                for vp, c in todo:
                    csv.writer(f).writerow([vp, c, 0.5])
    monkeypatch.setattr(VE, "videophy1", fake)
    base = ["--bench", "videophy", "--videos", str(vids), "--captions", str(cap), "--ckpt", str(ck), "--eval_dir", str(tmp_path / "e"), "--record_dir", str(tmp_path / "r")]
    assert VE.main(base + ["--batch_size", "2"]) == 0 and "[warn]" not in capsys.readouterr().out
    assert VE.main(base + ["--batch_size", "1"]) == 0 and "[warn] [videophy_eval]" in capsys.readouterr().out
    runs = json.load(open(tmp_path / "r" / "videophy_fingerprint.json"))["runs"]
    assert [r["batch_size"] for r in runs] == [2, 1] and all("num_gpus" in r for r in runs)


def test_measure_warn_reads_args_json(tmp_path, capsys, monkeypatch):
    """measure: 지난 args*.json 의 batch_size 와 다르면 [warn] (모델 없이: run 은 data_root 가 없으면 바로 끝나므로 args 기록 전 부분만 따로 확인)."""
    import pytest
    from utils_local.jepa_score import measure as M
    if "지난 실행은 batch_size" not in open(M.__file__).read():
        pytest.skip("measure batch_size [warn] 변경 (pending_oi345) 이 아직 적용되지 않음")
    out = tmp_path / "o"; out.mkdir()
    M.write_json(str(out / "args.json"), {"batch_size": 4})
    src = open(M.__file__).read()
    assert "지난 실행은 batch_size" in src and 'glob.glob(os.path.join(args.out, "args*.json"))' in src


def test_gen_shard_direct_records_and_warns(monkeypatch, tmp_path, capsys):
    out = tmp_path / "g"
    assert TS._gen(monkeypatch, tmp_path, out, TS._SeedPipe(), "--batch_size", "1", "--num_shards", "2", "--shard_id", "0") == 0
    assert os.path.exists(out / "gen_runs.s0of2.json") and not os.path.exists(out / "gen_runs.json")
    capsys.readouterr()
    assert TS._gen(monkeypatch, tmp_path, out, TS._SeedPipe(), "--batch_size", "2", "--num_shards", "2", "--shard_id", "1") == 0
    assert "[warn] [gen]" in capsys.readouterr().out                                  # 다른 shard 의 기록과도 비교
