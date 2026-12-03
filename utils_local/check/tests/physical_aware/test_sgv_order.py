"""sgv_order (GT [보조] VJS leading singular value 분석): 저장한 singular value 로 근사 top-k, PC 순서 대 순서 비교 metric."""
import csv
import json
import os

import numpy as np
import pytest

from utils_local.physical_aware import sgv_order as G


def _setup(tmp, n=6, missing=False):
    d = tmp / "vjs"; (d / "sv").mkdir(parents=True)
    lst = tmp / "list.csv"; vp = tmp / "videophy_per_video.csv"
    rows = []
    with open(d / "scores.jsonl", "w") as f:
        for i in range(n):
            vid = f"clips/v{i}.mp4"
            sv = np.array([10.0 * (i + 1), 1.0, 1e-9] + [0.5] * 5, dtype=np.float32)     # 앞 값이 클수록 PC 가 큼
            np.save(d / "sv" / (vid.replace("/", "__") + ".npy"), sv)
            if not (missing and i == 0):
                f.write(json.dumps({"id": vid, "score": float(np.log(np.clip(sv, 1e-6, None)).sum())}) + "\n")
            rows.append((vid, i / (n - 1)))
    with open(lst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "label"]); w.writerows([(v, "c", "") for v, _ in rows])
    with open(vp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"]); w.writerows([(os.path.basename(v), "c", 0.5, p) for v, p in rows])
    return d, lst, vp


def test_table_orders(tmp_path):
    d, lst, vp = _setup(tmp_path)
    out = tmp_path / "eval"
    assert G.main(["table", "--list", str(lst), "--scores_dir", str(d), "--videophy", str(vp), "--ks", "1,3", "--out_dir", str(out)]) == 0
    r = json.load(open(out / "sgv_order.json"))["metrics"]
    assert set(r) == {"full_vjs", "approx_top1", "approx_top3"}
    assert r["approx_top1"]["kendall_tau_b"] > 0.99 and r["approx_top1"]["ndcg@3"] > 0.99
    rows = list(csv.DictReader(open(out / "sgv_order.csv")))
    assert [x["proxy"] for x in rows] == ["full_vjs", "approx_top1", "approx_top3"]


def test_approx_uses_sorted_and_eps():
    assert abs(G.approx([1.0, 100.0, 1e-9], 2) - (np.log(100.0) + np.log(1.0))) < 1e-9
    assert abs(G.approx([1e-9], 1) - np.log(1e-6)) < 1e-9


def test_missing_stops(tmp_path):
    d, lst, vp = _setup(tmp_path, missing=True)
    assert G.main(["table", "--list", str(lst), "--scores_dir", str(d), "--videophy", str(vp), "--ks", "1,3", "--out_dir", str(tmp_path / "o")]) == 3


def test_k_larger_than_sv_stops(tmp_path):
    d, lst, vp = _setup(tmp_path)
    assert G.main(["table", "--list", str(lst), "--scores_dir", str(d), "--videophy", str(vp), "--ks", "1,64", "--out_dir", str(tmp_path / "o")]) == 2


def test_ndcg_ties_do_not_depend_on_order():
    a = G.ndcg([1.0, 1.0, 0.0], [1.0, 0.0, 0.5], 1); b = G.ndcg([1.0, 1.0, 0.0], [0.0, 1.0, 0.5], 1)
    assert abs(a - b) < 1e-12 and 0 < a < 1


def test_svcheck(tmp_path):
    d, lst, vp = _setup(tmp_path)
    assert G.main(["svcheck", "--list", str(lst), "--scores_dir", str(d)]) == 0
    os.remove(d / "sv" / "clips__v1.mp4.npy")
    assert G.main(["svcheck", "--list", str(lst), "--scores_dir", str(d)]) == 3


def _video(path, n=20, fps=10):
    import av
    with av.open(str(path), "w") as oc:
        st = oc.add_stream("libx264", rate=fps); st.width, st.height, st.pix_fmt = 32, 32, "yuv420p"
        for i in range(n):
            img = np.full((32, 32, 3), i * 10, dtype=np.uint8)
            for p in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                oc.mux(p)
        for p in st.encode():
            oc.mux(p)


def test_clip_cuts_vjs_window_and_resumes(tmp_path):
    # VideoPhy 가 VJS 와 같은 구간을 보도록 measure frames 의 앞~뒤를 잘라 씀; 같은 것은 건너뜀 (Codex r3)
    import av
    root = tmp_path / "data"; (root / "clips").mkdir(parents=True); _video(root / "clips" / "a.mp4")
    lst = tmp_path / "list.csv"; lst.write_text("video,caption,label\nclips/a.mp4,c,\n")
    sd = tmp_path / "vjs"; sd.mkdir()
    (sd / "scores.jsonl").write_text(json.dumps({"id": "clips/a.mp4", "score": 1.0, "frames": [5, 7, 9, 11], "native_fps": 10.0}) + "\n")
    out = tmp_path / "cut"
    assert G.main(["clip", "--list", str(lst), "--data_root", str(root), "--scores_dir", str(sd), "--out_dir", str(out)]) == 0
    with av.open(str(out / "a.mp4")) as c:
        assert sum(1 for _ in c.decode(video=0)) == 7
    m = os.path.getmtime(out / "a.mp4")
    assert G.main(["clip", "--list", str(lst), "--data_root", str(root), "--scores_dir", str(sd), "--out_dir", str(out)]) == 0
    assert os.path.getmtime(out / "a.mp4") == m


def test_clip_needs_vjs_first(tmp_path):
    root = tmp_path / "data"; root.mkdir(); _video(root / "a.mp4")
    lst = tmp_path / "list.csv"; lst.write_text("video,caption,label\na.mp4,c,\n")
    sd = tmp_path / "vjs"; sd.mkdir(); (sd / "scores.jsonl").write_text("")
    assert G.main(["clip", "--list", str(lst), "--data_root", str(root), "--scores_dir", str(sd), "--out_dir", str(tmp_path / "o")]) == 3


def test_fp_stops_when_video_changes(tmp_path):
    root = tmp_path / "data"; root.mkdir(); _video(root / "a.mp4")
    lst = tmp_path / "list.csv"; lst.write_text("video,caption,label\na.mp4,c,\n"); fp = tmp_path / "sha.json"
    assert G.main(["fp", "--list", str(lst), "--data_root", str(root), "--out", str(fp)]) == 0
    assert G.main(["fp", "--list", str(lst), "--data_root", str(root), "--out", str(fp)]) == 0
    _video(root / "a.mp4", n=25)
    assert G.main(["fp", "--list", str(lst), "--data_root", str(root), "--out", str(fp)]) == 2


def test_table_removes_old_table_on_failure(tmp_path):
    d, lst, vp = _setup(tmp_path)
    out = tmp_path / "eval"
    assert G.main(["table", "--list", str(lst), "--scores_dir", str(d), "--videophy", str(vp), "--ks", "1,3", "--out_dir", str(out)]) == 0
    assert G.main(["table", "--list", str(lst), "--scores_dir", str(d), "--videophy", str(vp), "--ks", "1,64", "--out_dir", str(out)]) == 2
    assert not (out / "sgv_order.csv").exists()


def test_pick_jepa_sample_pool(tmp_path):
    """jepa_sample: 길이 ≥ min_seconds 이고 파일이 있는 것만, 공식 caption, 같은 seed 면 같은 목록 (2026-11-24 A6000 100 개)."""
    js = tmp_path / "jepa_sample"; js.mkdir()
    with open(js / "sample_seed=0.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["rank", "video", "caption", "seconds"])
        for i in range(8):
            w.writerow([i, f"v{i}.mp4", f"cap {i} ", 3.0 if i == 0 else 5.0])
    for i in range(1, 8):
        if i != 7:
            (js / f"v{i}.mp4").write_bytes(b"x")
    outs = []
    for k in range(2):
        out = tmp_path / f"l{k}.csv"
        assert G.main(["pick", "--dataset", "openvid", "--data_root", str(tmp_path), "--n", "4", "--seed", "0", "--out", str(out),
                       "--openvid_pool", "jepa_sample", "--min_seconds", "4"]) == 0
        outs.append(list(csv.DictReader(open(out))))
    assert outs[0] == outs[1] and len(outs[0]) == 4
    vids = {r["video"] for r in outs[0]}
    assert all(v.startswith("jepa_sample/") for v in vids) and "jepa_sample/v0.mp4" not in vids and "jepa_sample/v7.mp4" not in vids
    assert all(r["caption"] == f"cap {r['video'][len('jepa_sample/v'):-4]}" for r in outs[0])
    import pytest
    with pytest.raises(SystemExit):   # 후보 6 개 < n
        G.main(["pick", "--dataset", "openvid", "--data_root", str(tmp_path), "--n", "7", "--out", str(tmp_path / "x.csv"),
                "--openvid_pool", "jepa_sample", "--min_seconds", "4"])


def test_pick_intphys2_one_per_scene(tmp_path):
    """장면마다 변형 하나, 층화 수 (타당·위반 반, pair 번호 반), 같은 seed 면 같은 목록 (Codex n100 r1)."""
    types = ["1_Possible", "1_Impossible", "2_Possible", "2_Impossible"]
    with open(tmp_path / "metadata.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["SceneIndex", "file_name", "game_name", "condition", "env", "type"])
        for s in range(12):
            for t in types:
                w.writerow([s, f"Videos/s{s}_{t}.mp4", "G", "permanence", "E", t])
        w.writerow([99, "Videos/s99_only.mp4", "G", "permanence", "E", "1_Possible"])   # 변형이 모자란 장면은 후보 아님
    outs = []
    for k in range(2):
        out = tmp_path / f"l{k}.csv"
        assert G.main(["pick", "--dataset", "intphys2", "--data_root", str(tmp_path), "--n", "10", "--out", str(out), "--one_per_scene", "1"]) == 0
        outs.append(list(csv.DictReader(open(out))))
    assert outs[0] == outs[1] and len(outs[0]) == 10
    scenes = [r["video"].split("_")[0] for r in outs[0]]
    assert len(set(scenes)) == 10 and "Videos/s99" not in scenes
    from collections import Counter
    c = Counter(r["label"] for r in outs[0])
    assert c["1_Possible"] + c["2_Possible"] == 5 and c["1_Impossible"] + c["2_Impossible"] == 5 and abs(c["1_Possible"] - c["2_Possible"]) <= 1


def test_table_pairs_list_drops_indep_p(tmp_path):
    """scene 열이 겹치는 (짝) 목록은 영상 독립 p 를 비움 (Codex truncated r3)."""
    d, lst, vp = _setup(tmp_path)
    rows = list(csv.DictReader(open(lst)))
    with open(lst, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()) + ["scene"]); w.writeheader()
        w.writerows([{**r, "scene": str(i // 2)} for i, r in enumerate(rows)])
    out = tmp_path / "eval"
    assert G.main(["table", "--list", str(lst), "--scores_dir", str(d), "--videophy", str(vp), "--ks", "1", "--out_dir", str(out)]) == 0
    m = json.load(open(out / "sgv_order.json"))["metrics"]
    assert m["approx_top1"]["kendall_p"] is None and m["approx_top1"]["kendall_tau_b"] is not None


def test_table_stops_when_score_and_sv_differ(tmp_path):
    d, lst, vp = _setup(tmp_path)
    lines = open(d / "scores.jsonl").read().splitlines()
    r = json.loads(lines[0]); r["score"] += 10.0; lines[0] = json.dumps(r)
    open(d / "scores.jsonl", "w").write("\n".join(lines) + "\n")
    assert G.main(["table", "--list", str(lst), "--scores_dir", str(d), "--videophy", str(vp), "--ks", "1", "--out_dir", str(tmp_path / "o")]) == 2


def test_table_rejects_videophy_basename_collision(tmp_path):
    d, lst, vp = _setup(tmp_path)
    first = list(csv.DictReader(open(vp)))[0]
    with open(vp, "a", newline="") as f:
        csv.writer(f).writerow(["other/" + first["video"], "c", 0.5, 0.1])
    out = tmp_path / "o"; out.mkdir(); (out / "sgv_order.csv").write_text("old")
    assert G.main(["table", "--list", str(lst), "--scores_dir", str(d), "--videophy", str(vp), "--ks", "1", "--out_dir", str(out)]) == 2
    assert not (out / "sgv_order.csv").exists()


def test_clip_short_fails_and_resume_checks_output(tmp_path):
    """구간 frame 이 모자라면 실패 (--allow_short 1 이면 기록), 이어 하기는 만든 영상 sha 도 대조 (Codex sv r2)."""
    root = tmp_path / "data"; (root / "clips").mkdir(parents=True); _video(root / "clips" / "a.mp4")
    lst = tmp_path / "list.csv"; lst.write_text("video,caption,label\nclips/a.mp4,c,\n")
    sd = tmp_path / "vjs"; sd.mkdir()
    (sd / "scores.jsonl").write_text(json.dumps({"id": "clips/a.mp4", "score": 1.0, "frames": [5, 500], "native_fps": 10.0}) + "\n")
    base = ["clip", "--list", str(lst), "--data_root", str(root), "--scores_dir", str(sd)]
    with pytest.raises(RuntimeError):
        G.main(base + ["--out_dir", str(tmp_path / "o1")])
    assert G.main(base + ["--out_dir", str(tmp_path / "o2"), "--allow_short", "1"]) == 0
    assert json.load(open(tmp_path / "o2" / "clips.json"))["clips/a.mp4"]["short"] == 1
    (sd / "scores.jsonl").write_text(json.dumps({"id": "clips/a.mp4", "score": 1.0, "frames": [5, 11], "native_fps": 10.0}) + "\n")
    out = tmp_path / "o3"
    assert G.main(base + ["--out_dir", str(out)]) == 0
    sha0 = json.load(open(out / "clips.json"))["clips/a.mp4"]["out_sha"]
    (out / "a.mp4").write_bytes(b"broken")
    assert G.main(base + ["--out_dir", str(out)]) == 0
    assert json.load(open(out / "clips.json"))["clips/a.mp4"]["out_sha"] == sha0 and (out / "a.mp4").stat().st_size > 10


def test_frames_used_from_successful_rows_only(tmp_path):
    sd = tmp_path / "vjs"; sd.mkdir()
    rows = [{"id": "a.mp4", "score": None, "frames": [0, 1], "native_fps": 10.0},
            {"id": "a.mp4", "score": 1.0, "frames": [5, 9], "native_fps": 10.0}]
    (sd / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert G.read_frames_used(str(sd)) == {"a.mp4": (5, 9, 10.0)}
    (sd / "scores_1.jsonl").write_text(json.dumps({"id": "a.mp4", "score": 2.0, "frames": [6, 9], "native_fps": 10.0}) + "\n")
    with pytest.raises(SystemExit):
        G.read_frames_used(str(sd))
