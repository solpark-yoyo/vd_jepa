"""sgv_order (GT [보조] VJS leading singular value 분석): 저장한 singular value 로 근사 top-k, PC 순서 대 순서 비교 metric."""
import csv
import json
import os

import numpy as np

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
