"""truncated_vjs (261201 TODO leading sgv): 가짜 작은 입력 (CPU 합성) 으로 비교 A·B·why·선택·이어 하기 확인."""
import csv
import json
import os

import numpy as np
import pytest
from scipy import stats

from utils_local.jepa_score import sv_trunc as SV
from utils_local.physical_aware import truncated_vjs as TV


@pytest.fixture(autouse=True)
def _out_anywhere(request, monkeypatch):   # 시험은 tmp_path 에 씀 → 결과 자리 검사만 시험 안에서 끔 (code 에는 우회 없음)
    if "out_outside" not in request.node.name:
        monkeypatch.setattr(TV, "_out_ok", lambda path: None)


def _bundle(tmp, vids, vp, ent, cd):
    """검증 묶음 (clips.json · VideoPhy 지문 · 원본 video_sha · VideoPhy 공식 출력) 을 가짜로 만들어 db 인자로 (Codex batch r17)."""
    vsha = {v: f"src_{cd.name}_{i}" for i, v in enumerate(vids)}
    for v in vids:
        ent[v]["src_sha"] = vsha[v]
    man = cd / "clips.json"; man.write_text(json.dumps(ent))
    vfp = tmp / "videophy_fingerprint.json"
    vfp.write_text(json.dumps({"bench": "videophy", "videos": {str(cd / os.path.basename(v)): {"sha256": ent[v]["out_sha"]} for v in vids}}))
    vs = tmp / "video_sha.json"; vs.write_text(json.dumps(vsha))
    pcs = {r["video"]: r["pc"] for r in csv.DictReader(open(vp))}
    rec = tmp / "videophy_pc.csv"
    with open(rec, "w", newline="") as f:
        csv.writer(f).writerows([[str(os.path.realpath(cd / os.path.basename(v))), "cap", pcs[os.path.basename(v)]] for v in vids])
    return man, vfp, ["--clips_manifest", str(man), "--videophy_fp", str(vfp), "--video_sha", str(vs), "--videophy_record", str(rec)]


def _fake_db(tmp, n_scenes=30, seed=0, pairs=True, wm=True, mismatch=False, prefix="s"):
    """장면마다 Possible·Impossible 짝. 앞쪽 σ 는 물리 신호 (Possible 이 큼), 뒤쪽 작은 σ 는 잡음 → Top-k 가 Full 보다 PC·label 과 맞게."""
    rng = np.random.default_rng(seed)
    d = tmp / "vjs"; (d / "sv").mkdir(parents=True)
    rows, pcs, wml = [], [], []
    with open(d / "scores.jsonl", "w") as fs:
        for s in range(n_scenes):
            for lab in ("1_Possible", "1_Impossible") if pairs else ("1_Possible",):
                vid = f"Videos/{prefix}{s}_{lab}.mp4"
                phys = rng.normal() + (1.0 if lab.endswith("_Possible") else -1.0)
                lead = np.exp(np.array([2.0, 1.5, 1.0, 0.8]) + 0.5 * phys)
                tail = np.exp(rng.normal(-3, 2.0, size=60))   # 꼬리 잡음 (Full 만 흔듦)
                sv = np.concatenate([lead, tail]).astype(np.float32)
                np.save(d / "sv" / (vid.replace("/", "__") + ".npy"), sv)
                full = SV.full_vjs(sv) + (5.0 if mismatch and s == 0 else 0.0)
                fs.write(json.dumps({"id": vid, "score": full, "frames": list(range(10)), "native_fps": 10.0}) + "\n")
                pc = 1 / (1 + np.exp(-(phys + 0.3 * rng.normal())))
                rows.append((vid, "c", lab, str(s))); pcs.append((os.path.basename(vid), pc)); wml.append((vid, -phys + rng.normal()))
    lst = tmp / "list.csv"
    with open(lst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "label"] + (["scene"] if pairs else [])); w.writerows([r if pairs else r[:3] for r in rows])
    vp = tmp / "vp.csv"
    with open(vp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"]); w.writerows([(v, "c", 0.5, p) for v, p in pcs])
    wmp = tmp / "wm.jsonl"
    if wm:
        with open(wmp, "w") as f:
            for v, sp in wml:
                f.write(json.dumps({"cand_video": v, "surprise": float(sp)}) + "\n")
    mo = tmp / "motion.jsonl"
    with open(mo, "w") as f:
        for v, _ in pcs:
            f.write(json.dumps({"id": v, "motion": float(rng.random())}) + "\n")
    return d, lst, vp, (wmp if wm else None), mo


def _verified(tmp, lst, vp, tag="v"):
    """가짜 구간 영상 폴더 + 검증 묶음 (clips.json · 지문 · video_sha · VideoPhy 공식 출력) → db 인자."""
    import hashlib
    vids = [r["video"] for r in csv.DictReader(open(lst))]
    cd = tmp / f"clips_{tag}"; cd.mkdir(exist_ok=True); ent = {}
    for i, v in enumerate(vids):
        (cd / os.path.basename(v)).write_bytes(f"{tag}{i}".encode())
        ent[v] = {"lo": 0, "hi": 9, "fps": 10.0, "n_frames": 10, "short": 0, "out_sha": hashlib.sha256(f"{tag}{i}".encode()).hexdigest()}
    return _bundle(tmp, vids, vp, ent, cd)[2]


def _run_db(tmp, name, d, lst, vp, wm, mo, n_boot="400"):
    mcd = tmp / "motionclips"; mcd.mkdir(exist_ok=True)   # 움직임도 영상 지문 대조 필수 → 가짜 영상 + src
    mrows = [json.loads(x) for x in open(mo)]
    with open(mo, "w") as f:
        for r in mrows:
            b = os.path.basename(r["id"]); (mcd / b).write_bytes(("m" + b).encode())
            f.write(json.dumps({**r, "src": TV._src_fp(str(mcd / b))}) + "\n")
    args = ["db", "--name", name, "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--motion", str(mo), "--motion_clips_dir", str(mcd),
            "--out_dir", str(tmp / "eval" / name), "--n_boot", n_boot, "--boot_batch", "128", "--unverified", "1"]
    if wm:   # WMReward 는 영상 지문 대조 필수 → 가짜 영상 폴더에 지문이 맞는 파일을 만들어 줌
        cd = tmp / "wmclips"; cd.mkdir(exist_ok=True)
        rows = [json.loads(x) for x in open(wm)]
        with open(wm, "w") as f:
            for r in rows:
                b = os.path.basename(r["cand_video"]); (cd / b).write_bytes(b.encode())
                f.write(json.dumps({**r, "video_fp": TV.wm_file_fp(str(cd / b))}) + "\n")
        args += ["--wmreward", str(wm), "--wm_clips_dir", str(cd)]
    return TV.main(args)


def test_shared_topk_matches_sgv_order():
    from utils_local.physical_aware import sgv_order as G
    sv = np.array([0.5, 3.0, 1e-9, 2.0])
    assert G.approx(sv, 2) == pytest.approx(np.log(3.0) + np.log(2.0))
    assert SV.truncated_vjs(sv, 4) == pytest.approx(SV.full_vjs(sv)) and SV.full_vjs(sv) == pytest.approx(np.log(3 * 2 * 0.5 * 1e-6))
    assert SV.topk_energy(sv, 1) == pytest.approx(9 / (9 + 4 + 0.25 + 1e-18))
    with pytest.raises(ValueError):
        SV.truncated_vjs(sv, 5)


def test_holm_williams_delong_basics():
    h4 = TV.holm([0.01, 0.04, 0.03, None]); assert h4[3] is None and h4[:3] == pytest.approx([0.04, 0.09, 0.09])   # 검정 불가도 가설 수에 (Codex r3)
    h = TV.holm([0.01, 0.04, 0.03]); assert h == pytest.approx([0.03, 0.06, 0.06])
    t, p = TV.williams_t(0.5, 0.5, 0.3, 50); assert t == pytest.approx(0.0) and p == pytest.approx(0.5)
    t, p = TV.williams_t(0.6, 0.2, 0.3, 100); assert t > 0 and p < 0.01
    rng = np.random.default_rng(1); y = np.r_[np.ones(40), np.zeros(40)].astype(int); s = y + rng.normal(0, 1, 80)
    _, _, auc = TV.auc_components(y, s)
    u = stats.mannwhitneyu(s[y == 1], s[y == 0]).statistic / (40 * 40)
    assert auc == pytest.approx(u)
    assert TV.delong(y, s, s) is None                                   # 분산 0 → 검정 불가 (Codex r1)
    s2 = s + rng.normal(0, 1, 80)
    a1, a2, z, p1, p2 = TV.delong(y, s, s2)
    cl = np.r_[np.arange(40), np.arange(40)]                           # 짝 (Possible i · Impossible i) = 장면 i
    c1, c2, zc, _, _ = TV.delong(y, s, s2, cl)
    assert (a1, a2) == (c1, c2) and np.isfinite(zc) and zc != z         # 같은 AUC, cluster 분산은 다름
    assert TV.delong(y, s, s2, np.arange(80))[2] == pytest.approx(z)    # cluster 가 영상 하나씩이면 DeLong 그대로
    b, c, p1, p2 = TV.pair_perm(np.array([1, 1, 1, 0.]), np.array([0, 0, 1, 0.])); assert (b, c) == (0, 2) and p1 == pytest.approx(0.25)   # 동점 없음 = McNemar exact


def test_db_truncated_beats_full_on_fake(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=80)
    assert _run_db(tmp_path, "intphys2", d, lst, vp, wm, mo) == 0
    rows = {r["score"]: r for r in json.load(open(tmp_path / "eval/intphys2/truncvjs_metrics.json"))["rows"]}
    assert set(rows) == {"Full", "Top-1", "Top-2", "Top-4", "Top-8", "Top-16", "WMReward"}
    t1 = rows["Top-1"]
    assert t1["rho"] > rows["Full"]["rho"] and t1["d_rho"] > 0 and t1["d_rho_lo"] > 0 and t1["holm_p_boot0"] < 0.05 and t1["p_williams"] < 0.05
    assert t1["pair_acc"] > rows["Full"]["pair_acc"] and t1["n_pairs"] == 80 and t1["holm_p_pair_perm"] is not None
    assert t1["auroc"] > rows["Full"]["auroc"] and t1["d_auroc"] > 0 and t1["p_delong"] < 0.05 and t1["d_auroc_lo"] is not None
    assert t1["rho_wm"] > 0 and rows["WMReward"]["rho"] > 0         # 가짜 surprise = −phys + 잡음 → reward = −surprise 는 phys 와 같은 쪽
    assert t1["prho_pc_given_motion"] is not None and t1["energy_rho"] is not None
    v = list(csv.DictReader(open(tmp_path / "eval/intphys2/truncvjs_videos.csv")))
    assert len(v) == 160 and v[0]["scene"] == "0"


def test_wmreward_direction(tmp_path):
    """reward = −surprise: surprise 가 phys 와 반대 (−phys) 면 reward 는 phys 와 같은 쪽 → ρ(WM, PC) > 0."""
    d, lst, vp, _, mo = _fake_db(tmp_path, wm=False)
    wmp = tmp_path / "wm2.jsonl"
    pcs = {r["video"]: float(r["pc"]) for r in csv.DictReader(open(vp))}
    with open(wmp, "w") as f:
        for v, p in pcs.items():
            f.write(json.dumps({"cand_video": "Videos/" + v, "surprise": -p}) + "\n")
    assert _run_db(tmp_path, "x", d, lst, vp, wmp, mo) == 0
    rows = {r["score"]: r for r in json.load(open(tmp_path / "eval/x/truncvjs_metrics.json"))["rows"]}
    assert rows["WMReward"]["rho"] == pytest.approx(1.0)


def test_resume_missing_and_mismatch(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=10)
    assert _run_db(tmp_path, "a", d, lst, vp, wm, mo) == 0
    m0 = os.stat(tmp_path / "eval/a/truncvjs_rows.csv").st_mtime_ns
    assert _run_db(tmp_path, "a", d, lst, vp, wm, mo) == 0
    assert os.stat(tmp_path / "eval/a/truncvjs_rows.csv").st_mtime_ns == m0          # 같은 입력 → 건너뜀
    with open(vp) as f:
        lines = f.readlines()
    with open(vp, "w") as f:
        f.writelines(lines[:-1])                                                       # PC 하나 빠짐
    assert _run_db(tmp_path, "a", d, lst, vp, wm, mo) == 3
    d2, lst2, vp2, wm2, mo2 = _fake_db(tmp_path / "m", n_scenes=10, mismatch=True)
    assert _run_db(tmp_path / "m", "b", d2, lst2, vp2, wm2, mo2) == 3                  # score 와 sv 가 다름


def test_table_selects_k_on_openvid(tmp_path):
    for nm, sd in (("openvid", 1), ("intphys2", 2)):
        d, lst, vp, wm, mo = _fake_db(tmp_path / nm, seed=sd, pairs=(nm == "intphys2"), wm=False, prefix=nm[0])
        assert TV.main(["db", "--unverified", "1", "--name", nm, "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "400",
                        "--out_dir", str(tmp_path / nm / "eval" / nm)] + _verified(tmp_path / nm, lst, vp, nm)) == 0
    out = tmp_path / "results"
    assert TV.main(["table", "--db_dirs", str(tmp_path / "openvid/eval/openvid"), str(tmp_path / "intphys2/eval/intphys2"), "--out_dir", str(out)]) == 0
    j = json.load(open(out / "truncated_vjs_beats_full_vjs.json"))
    assert j["selected_k"].startswith("Top-")
    rows = list(csv.DictReader(open(out / "truncated_vjs_beats_full_vjs.csv")))
    sel = [r for r in rows if r["is_selected"] == "1"]
    assert {r["db"] for r in sel} == {"openvid", "intphys2"} and [r["sel_role"] for r in sel if r["db"] == "intphys2"] == ["test"]
    assert all(r["pair_acc"] == "" for r in rows if r["db"] == "openvid")             # 짝 없는 DB 는 비교 B 없음


def test_motion_cpu_and_resume(tmp_path):
    av = pytest.importorskip("av")
    vd = tmp_path / "clips"; vd.mkdir()
    for nm, step in (("a.mp4", 0), ("b.mp4", 40)):
        with av.open(str(vd / nm), "w") as oc:
            st = oc.add_stream("libx264", rate=8); st.width = st.height = 32; st.pix_fmt = "yuv420p"
            for i in range(6):
                img = np.full((32, 32, 3), (i * step) % 256, np.uint8)
                for p in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                    oc.mux(p)
            for p in st.encode():
                oc.mux(p)
    lst = tmp_path / "l.csv"
    with open(lst, "w", newline="") as f:
        csv.writer(f).writerows([["video"], ["x/a.mp4"], ["x/b.mp4"]])
    out = tmp_path / "m.jsonl"
    assert TV.main(["motion", "--list", str(lst), "--videos_dir", str(vd), "--out", str(out), "--batch_size", "2"]) == 0
    m = TV.read_motion(str(out))
    assert m["a"] < 0.02 < m["b"]
    n0 = len(open(out).readlines())
    assert TV.main(["motion", "--list", str(lst), "--videos_dir", str(vd), "--out", str(out)]) == 0 and len(open(out).readlines()) == n0


def test_failures_invalidate_and_selection_required(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=10)
    assert _run_db(tmp_path, "a", d, lst, vp, wm, mo) == 0
    with open(vp) as f:
        lines = f.readlines()
    with open(vp, "w") as f:
        f.writelines(lines[:-1])
    assert _run_db(tmp_path, "a", d, lst, vp, wm, mo) == 3
    assert not any((tmp_path / "eval/a" / f).exists() for f in ("truncvjs_rows.csv", "truncvjs_metrics.json", "conf.json"))   # 옛 결과 지움
    d2, lst2, vp2, wm2, mo2 = _fake_db(tmp_path / "b", n_scenes=10)
    assert _run_db(tmp_path / "b", "intphys2", d2, lst2, vp2, wm2, mo2) == 0
    out = tmp_path / "res"; out.mkdir(); (out / "truncated_vjs_beats_full_vjs.csv").write_text("old")
    assert TV.main(["table", "--db_dirs", str(tmp_path / "b/eval/intphys2"), "--select_db", "openvid", "--out_dir", str(out)]) == 3
    assert not (out / "truncated_vjs_beats_full_vjs.csv").exists()
    with pytest.raises(SystemExit):
        TV.main(["db", "--unverified", "1", "--name", "x", "--scores_dir", str(d2), "--videophy", str(vp2), "--out_dir", str(tmp_path / "x"), "--boot_batch", "0"])


def test_clustered_rows_mark_reference(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=20)
    assert _run_db(tmp_path, "p", d, lst, vp, wm, mo) == 0
    rows = {r["score"]: r for r in json.load(open(tmp_path / "eval/p/truncvjs_metrics.json"))["rows"]}
    assert rows["Top-1"]["indep_p_reference_only"] == 1 and rows["Top-1"]["auc_test"] == "obuchowski_cluster" and rows["Full"]["p_rho_boot0"] is not None


def test_sv_validation():
    for bad in (np.ones((2, 3)), np.array([1.0, -0.1]), np.array([]), np.array([1.0, np.nan])):
        with pytest.raises(ValueError):
            SV.sorted_sv(bad)


def test_partial_scene_column_stops(tmp_path):
    """scene 이 일부 행에만 있으면 짝·독립 단위가 틀어짐 → 멈춤 (Codex sv r3)."""
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=10)
    rows = list(csv.DictReader(open(lst)))
    rows[0]["scene"] = ""
    with open(lst, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    assert _run_db(tmp_path, "q", d, lst, vp, wm, mo) == 2


def test_boot_p0_small_sample_null_and_one_per_scene(tmp_path):
    """centered cluster bootstrap p (Hall & Wilson 1991): 독립 단위 < 10 이면 없음, 무관하면 작지 않음; scene 이 장면마다 하나면 비교 B 없이 완료 (Codex sv r3·r4)."""
    assert TV.boot_p0(np.array([0.5, 0.6, 0.7]), 0.6) == pytest.approx(1 / 4) and TV.boot_p0(np.array([-0.1, 0.0, 0.1]), 0.0) == pytest.approx(3 / 4)
    assert TV.boot_p0(np.array([np.nan]), 0.1) is None
    d, lst, vp, _, mo = _fake_db(tmp_path / "s", n_scenes=4, wm=False)          # 짝 4 개 = 장면 4 → p 없음
    assert _run_db(tmp_path / "s", "small", d, lst, vp, None, mo) == 0
    r = {x["score"]: x for x in json.load(open(tmp_path / "s/eval/small/truncvjs_metrics.json"))["rows"]}
    assert r["Top-1"]["p_boot0"] is None and r["Full"]["p_rho_boot0"] is None and r["Top-1"]["d_rho_lo"] is not None
    d, lst, vp, _, mo = _fake_db(tmp_path / "o", n_scenes=30, pairs=False, wm=False)
    rows = list(csv.DictReader(open(lst)))
    with open(lst, "w", newline="") as f:                                       # one_per_scene: 모든 행에 scene, 장면마다 하나
        w = csv.DictWriter(f, ["video", "caption", "label", "scene"]); w.writeheader(); w.writerows([{**x, "scene": str(i)} for i, x in enumerate(rows)])
    assert _run_db(tmp_path / "o", "ops", d, lst, vp, None, mo) == 0
    j = json.load(open(tmp_path / "o/eval/ops/truncvjs_metrics.json"))
    assert j["summary"]["pairs"] is None and j["rows"][1]["p_boot0"] is not None
    rng = np.random.default_rng(0)
    null = rng.normal(0, 0.05, 5000)                                            # 0 근처 분포, 관측 0.01 → p 크게
    assert TV.boot_p0(null, 0.01) > 0.3

def test_expect_counts_and_same_family(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=10)
    base = ["db", "--unverified", "1", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "200"]
    assert TV.main(base + ["--name", "intphys2_pairs", "--out_dir", str(tmp_path / "e1"), "--expect_n", "30"]) == 2
    assert TV.main(base + ["--name", "intphys2_pairs", "--out_dir", str(tmp_path / "e2"), "--expect_pairs", "9"]) == 2
    assert TV.main(base + ["--name", "intphys2_pairs", "--out_dir", str(tmp_path / "e3"), "--expect_n", "20", "--expect_pairs", "10"]) == 0
    d2, lst2, vp2, _, _ = _fake_db(tmp_path / "o", n_scenes=10, pairs=False, wm=False)
    assert TV.main(["db", "--unverified", "1", "--name", "intphys2", "--scores_dir", str(d2), "--videophy", str(vp2), "--list", str(lst2), "--n_boot", "200",
                    "--out_dir", str(tmp_path / "e4")] + _verified(tmp_path / "o", lst2, vp2)) == 0
    out = tmp_path / "res"
    assert TV.main(["table", "--db_dirs", str(tmp_path / "e4"), str(tmp_path / "e3"), "--select_db", "intphys2", "--out_dir", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "truncated_vjs_beats_full_vjs.csv")))
    assert {r["sel_role"] for r in rows if r["db"] == "intphys2_pairs"} == {"same_family"} and all(r["sig_sel_boot0"] == "" for r in rows)


def test_bad_pair_scene_and_pc_range_stop(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=6)
    rows = list(csv.DictReader(open(lst)))
    rows[1]["label"] = "2_Impossible"                                   # 장면 0 = 1_Possible · 2_Impossible (pair 번호 다름)
    with open(lst, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    assert _run_db(tmp_path, "b", d, lst, vp, wm, mo) == 2
    d2, lst2, vp2, wm2, mo2 = _fake_db(tmp_path / "r", n_scenes=6)
    with open(vp2, "a") as f:
        f.write("zzz.mp4,c,0.5,1.5\n")
    assert _run_db(tmp_path / "r", "c", d2, lst2, vp2, wm2, mo2) == 2


def test_name_collision_and_motion_failure_stop(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=6)
    first = list(csv.DictReader(open(lst)))[0]["video"]
    with open(wm, "a") as f:   # 다른 폴더의 같은 이름 영상
        f.write(json.dumps({"cand_video": "other/" + os.path.basename(first), "surprise": 0.1}) + "\n")
    assert _run_db(tmp_path, "c", d, lst, vp, wm, mo) == 2
    vd = tmp_path / "clips"; vd.mkdir()
    lst2 = tmp_path / "l2.csv"
    with open(lst2, "w", newline="") as f:
        csv.writer(f).writerows([["video"], ["x/broken.mp4"]])
    (vd / "broken.mp4").write_bytes(b"not a video")
    assert TV.main(["motion", "--list", str(lst2), "--videos_dir", str(vd), "--out", str(tmp_path / "m.jsonl"), "--batch_size", "1"]) == 3


def test_sv_trunc_names_k_and_energy():
    """sv 이름은 measure 규칙 그대로·겹침 거부, k 는 정수만, 큰 σ 에서도 energy 유한 (Codex db100 r3)."""
    from utils_local.jepa_score import measure as M
    for v in ("Videos/a.mp4", "jepa_sample/x_y.mp4", "a.mp4"):
        assert SV.sv_name(v) == M.sv_name(v)                             # 이미 저장된 sv 파일 이름·이어 하기 그대로
    SV.check_sv_names(["a/b.mp4", "a/c.mp4"])
    with pytest.raises(ValueError):
        SV.check_sv_names(["a/b.mp4", "a__b.mp4"])
    for bad in (1.5, True, 0):
        with pytest.raises(ValueError):
            SV.truncated_vjs(np.ones(4), bad)
    assert SV.truncated_vjs(np.ones(4), np.int64(2)) == pytest.approx(0.0)
    big = np.array([1e200, 1e199, 1.0])
    assert SV.topk_energy(big, 1) == pytest.approx(1 / 1.01) and SV.topk_energy(np.zeros(3), 1) is None


def test_eps_motion_dup_and_missing_selected_k(tmp_path):
    for bad in (0.0, -1.0, float("nan"), True):
        with pytest.raises(ValueError):
            SV.full_vjs(np.ones(3), bad)
    lst = tmp_path / "l.csv"
    with open(lst, "w", newline="") as f:
        csv.writer(f).writerows([["video"], ["x/a.mp4"], ["y/a.mp4"]])
    assert TV.main(["motion", "--list", str(lst), "--videos_dir", str(tmp_path), "--out", str(tmp_path / "m.jsonl")]) == 2
    for nm, ks, pairs in (("openvid", "1,2", False), ("intphys2", "4", True)):
        d, l2, vp, _, mo = _fake_db(tmp_path / nm, n_scenes=10, pairs=pairs, wm=False)
        assert TV.main(["db", "--unverified", "1", "--name", nm, "--scores_dir", str(d), "--videophy", str(vp), "--list", str(l2), "--ks", ks, "--n_boot", "200",
                        "--out_dir", str(tmp_path / "e" / nm)]) == 0
    assert TV.main(["table", "--db_dirs", str(tmp_path / "e/openvid"), str(tmp_path / "e/intphys2"), "--out_dir", str(tmp_path / "r")]) == 3


def test_pair_perm_ties_keep_magnitude():
    """동점 0.5 점을 정답률·검정이 같게 세고 크기를 보존 (Codex sv r5·r6): +0.5 짝 24 · −1 짝 13 (평균 음수) 이면 유의 아님."""
    t = np.array([1.0] * 10 + [0.5] * 10); f = np.array([0.5] * 10 + [1.0] * 10)
    b, c, p1, _ = TV.pair_perm(t, f)
    assert (b, c) == (10, 10) and p1 > 0.5
    t = np.array([1.0] * 24 + [0.0] * 13); f = np.array([0.5] * 24 + [1.0] * 13)
    assert TV.pair_perm(t, f, 20000, 0)[2] > 0.5


def test_two_sided_holm_and_pair_direction(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=40)
    assert _run_db(tmp_path, "p", d, lst, vp, wm, mo) == 0
    r = {x["score"]: x for x in json.load(open(tmp_path / "eval/p/truncvjs_metrics.json"))["rows"]}["Top-1"]
    assert r["holm_p_pair_perm_2s"] is not None and r["holm_p_delong_2s"] is not None and r["d_pair_acc"] > 0


def test_db_exception_invalidates_old(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=10)
    assert _run_db(tmp_path, "z", d, lst, vp, wm, mo) == 0
    (d / "scores.jsonl").unlink(); import shutil; shutil.rmtree(d)
    assert _run_db(tmp_path, "z", d, lst, vp, wm, mo) != 0                       # 입력이 없어짐 → 실패
    assert not (tmp_path / "eval/z/truncvjs_metrics.json").exists()           # 옛 결과는 지움


def test_clips_manifest_short_stop_or_exclude_scene(tmp_path):
    """PC 구간 = VJS 구간 검사 (Codex batch r2): 짧은 구간이면 멈춤, --exclude_short 1 이면 짝 장면째 뺌."""
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=12)
    vids = [r["video"] for r in csv.DictReader(open(lst))]
    lines = [json.loads(x) for x in open(d / "scores.jsonl")]
    with open(d / "scores.jsonl", "w") as f:   # VJS 구간 (frames) 을 score 행에
        for r in lines:
            f.write(json.dumps({**r, "frames": list(range(10)), "native_fps": 10.0}) + "\n")
    cd = tmp_path / "clipsdir"; cd.mkdir(); import hashlib
    ent = {}
    for i, v in enumerate(vids):
        (cd / os.path.basename(v)).write_bytes(f"clip{i}".encode())
        ent[v] = {"lo": 0, "hi": 9, "fps": 10.0, "n_frames": 4 if i == 0 else 10, "short": int(i == 0), "out_sha": hashlib.sha256(f"clip{i}".encode()).hexdigest()}
    man, vfp, extra = _bundle(tmp_path, vids, vp, ent, cd)
    base = ["db", "--name", "p", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "200"] + extra[2:] + extra[:2]
    assert TV.main(base + ["--out_dir", str(tmp_path / "a")]) == 2
    assert TV.main(base + ["--out_dir", str(tmp_path / "b"), "--exclude_short", "1"]) == 0
    j = json.load(open(tmp_path / "b/truncvjs_metrics.json"))["summary"]
    assert len(j["excluded_short"]) == 2 and j["n"] == len(vids) - 2 and j["pairs"]["n_pairs"] == 11
    assert TV.main(base[:-1] + [str(tmp_path / "none.json"), "--out_dir", str(tmp_path / "c")]) == 3
    j = json.loads(vfp.read_text()); k0 = str(cd / os.path.basename(vids[5])); j["videos"][k0]["sha256"] = "old"; vfp.write_text(json.dumps(j))
    assert TV.main(base + ["--out_dir", str(tmp_path / "f"), "--exclude_short", "1"]) == 2   # VideoPhy 가 다른 영상으로 낸 PC
    j["videos"][k0]["sha256"] = ent[vids[5]]["out_sha"]; vfp.write_text(json.dumps(j))
    (cd / os.path.basename(vids[3])).write_bytes(b"changed")                    # 구간 영상이 기록과 다름
    assert TV.main(base + ["--out_dir", str(tmp_path / "e"), "--exclude_short", "1"]) == 2
    (cd / os.path.basename(vids[3])).write_bytes(b"clip3")
    ent2 = dict(ent); ent2[vids[3]] = {**ent[vids[3]], "fps": 25.0}; man.write_text(json.dumps(ent2))
    assert TV.main(base + ["--out_dir", str(tmp_path / "g"), "--exclude_short", "1"]) == 2   # fps 다름


def test_wmreward_rows_must_match_current_clip(tmp_path):
    """WMReward 행의 video_fp = 지금 구간 영상 지문인 것만 (Codex batch r7)."""
    cd = tmp_path / "clips"; cd.mkdir()
    (cd / "a.mp4").write_bytes(b"new-a"); (cd / "b.mp4").write_bytes(b"b")
    wm = tmp_path / "wm.jsonl"
    rows = [{"cand_video": "a.mp4", "surprise": 1.0, "video_fp": "old"}, {"cand_video": "b.mp4", "surprise": 2.0, "video_fp": TV.wm_file_fp(str(cd / "b.mp4"))}]
    wm.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert TV.read_wmreward(str(wm), str(cd)) == {"b": -2.0} and TV.read_wmreward(str(wm)) == {"a": -1.0, "b": -2.0}
    try:
        from utils_local.jepa_reward.wan import file_fp
    except Exception:
        return
    assert TV.wm_file_fp(str(cd / "b.mp4")) == file_fp(str(cd / "b.mp4"))


def test_motion_skips_short_when_excluding_and_fp_needs_manifest(tmp_path):
    av = pytest.importorskip("av")
    vd = tmp_path / "clips"; vd.mkdir()
    for nm, n in (("a.mp4", 6), ("b.mp4", 1)):
        with av.open(str(vd / nm), "w") as oc:
            st = oc.add_stream("libx264", rate=8); st.width = st.height = 32; st.pix_fmt = "yuv420p"
            for i in range(n):
                for p in st.encode(av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 30, np.uint8), format="rgb24")):
                    oc.mux(p)
            for p in st.encode():
                oc.mux(p)
    lst = tmp_path / "l.csv"
    with open(lst, "w", newline="") as f:
        csv.writer(f).writerows([["video"], ["x/a.mp4"], ["x/b.mp4"]])
    man = tmp_path / "clips.json"; man.write_text(json.dumps({"x/a.mp4": {"lo": 0, "hi": 5, "n_frames": 6}, "x/b.mp4": {"lo": 0, "hi": 5, "n_frames": 1, "short": 1}}))
    base = ["motion", "--list", str(lst), "--videos_dir", str(vd)]
    assert TV.main(base + ["--out", str(tmp_path / "m1.jsonl")]) == 3                                        # 1 frame 영상 → 실패
    assert TV.main(base + ["--out", str(tmp_path / "m2.jsonl"), "--clips_manifest", str(man), "--exclude_short", "1"]) == 0
    d, l2, vp, wm, mo = _fake_db(tmp_path / "f", n_scenes=4)
    assert TV.main(["db", "--unverified", "1", "--name", "z", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(l2), "--n_boot", "200",
                    "--videophy_fp", str(man), "--out_dir", str(tmp_path / "z")]) == 2


def test_boot_ci_withheld_when_many_degenerate(tmp_path):
    """PC 가 거의 같은 값이면 상수 bootstrap 표본이 많음 → CI·p 를 내지 않음 (Codex batch r10)."""
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=10, pairs=False, wm=False)
    rows = list(csv.DictReader(open(vp)))
    with open(vp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"]); w.writerows([(r["video"], "c", 0.5, 0.9 if i == 0 else 0.1) for i, r in enumerate(rows)])
    assert TV.main(["db", "--unverified", "1", "--name", "g", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "500", "--out_dir", str(tmp_path / "g")]) == 0
    r = {x["score"]: x for x in json.load(open(tmp_path / "g/truncvjs_metrics.json"))["rows"]}["Top-1"]
    assert r["boot_ok_frac"] < 0.95 and r.get("d_rho_lo") is None and r["p_boot0"] is None


def test_motion_worker_crash_fails_fast(tmp_path, monkeypatch):
    """worker 가 죽으면 기다리지 않고 실패 (Codex batch r11)."""
    from concurrent.futures.process import BrokenProcessPool
    vd = tmp_path / "clips"; vd.mkdir()
    for nm in ("a.mp4", "b.mp4"):
        (vd / nm).write_bytes(b"x")
    lst = tmp_path / "l.csv"
    with open(lst, "w", newline="") as f:
        csv.writer(f).writerows([["video"], ["x/a.mp4"], ["x/b.mp4"]])
    monkeypatch.setattr(TV, "_motion_job", _die)
    with pytest.raises(BrokenProcessPool):
        TV.main(["motion", "--list", str(lst), "--videos_dir", str(vd), "--out", str(tmp_path / "m.jsonl"), "--batch_size", "2"])


def _die(args):
    os._exit(9)


def test_vjs_eof_filled_treated_as_short(tmp_path):
    """VJS 측정 행의 eof_filled > 0 (끝 frame 되풀이) 도 짧은 구간과 같이 (Codex batch r12)."""
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=12)
    vids = [r["video"] for r in csv.DictReader(open(lst))]
    lines = [json.loads(x) for x in open(d / "scores.jsonl")]
    with open(d / "scores.jsonl", "w") as f:
        for r in lines:
            f.write(json.dumps({**r, "frames": list(range(10)), "native_fps": 10.0, "eof_filled": 2 if r["id"] == vids[0] else 0}) + "\n")
    cd = tmp_path / "clipsdir"; cd.mkdir(); import hashlib
    ent = {}
    for i, v in enumerate(vids):
        (cd / os.path.basename(v)).write_bytes(f"c{i}".encode())
        ent[v] = {"lo": 0, "hi": 9, "fps": 10.0, "n_frames": 10, "short": 0, "out_sha": hashlib.sha256(f"c{i}".encode()).hexdigest()}
    man, vfp, extra = _bundle(tmp_path, vids, vp, ent, cd)
    base = ["db", "--name", "p", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "200"] + extra
    assert TV.main(base + ["--out_dir", str(tmp_path / "a")]) == 2
    assert TV.main(base + ["--out_dir", str(tmp_path / "b"), "--exclude_short", "1"]) == 0
    assert len(json.load(open(tmp_path / "b/truncvjs_metrics.json"))["summary"]["excluded_short"]) == 2


def test_table_overlap_with_select_db_is_not_independent(tmp_path):
    """다른 DB 가 고른 DB 와 같은 영상을 가지면 독립 검정 칸을 비움 (Codex batch r13)."""
    d, lst, vp, _, mo = _fake_db(tmp_path / "o", n_scenes=12, pairs=False, wm=False)
    for nm in ("openvid", "gen"):
        assert TV.main(["db", "--unverified", "1", "--name", nm, "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "200",
                        "--out_dir", str(tmp_path / "e" / nm)] + _verified(tmp_path / "o", lst, vp, nm)) == 0
    assert TV.main(["table", "--db_dirs", str(tmp_path / "e/openvid"), str(tmp_path / "e/gen"), "--out_dir", str(tmp_path / "r")]) == 0
    rows = list(csv.DictReader(open(tmp_path / "r/truncated_vjs_beats_full_vjs.csv")))
    assert {r["sel_role"] for r in rows if r["db"] == "gen"} == {"same_family"}


def test_motion_truncated_utf8_line_and_id_match(tmp_path):
    """끊겨 잘린 UTF-8 마지막 줄은 버리고 이어 하기, 끝난 판정은 같은 id·지문 줄만 (Codex batch r14)."""
    av = pytest.importorskip("av")
    vd = tmp_path / "clips"; vd.mkdir()
    with av.open(str(vd / "가.mp4"), "w") as oc:
        st = oc.add_stream("libx264", rate=8); st.width = st.height = 32; st.pix_fmt = "yuv420p"
        for i in range(4):
            for p in st.encode(av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 40, np.uint8), format="rgb24")):
                oc.mux(p)
        for p in st.encode():
            oc.mux(p)
    lst = tmp_path / "l.csv"
    with open(lst, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["video"], ["x/가.mp4"]])
    out = tmp_path / "m.jsonl"
    other = json.dumps({"id": "y/가.mp4", "motion": 0.5, "src": "zz", "max_side": 128}, ensure_ascii=False).encode()
    out.write_bytes(other + b"\n" + '{"id": "x/가'.encode()[:-1])   # 다른 영상의 줄 + 잘린 UTF-8 줄
    assert TV.main(["motion", "--list", str(lst), "--videos_dir", str(vd), "--out", str(out)]) == 0
    rows = [json.loads(x) for x in out.read_bytes().decode("utf-8", "ignore").splitlines() if x.strip().startswith("{") and x.strip().endswith("}")]
    assert any(r["id"] == "x/가.mp4" and r["motion"] is not None for r in rows)


def test_videophy_conflicting_pc_stops(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=6)
    first = list(csv.DictReader(open(vp)))[0]
    with open(vp, "a", newline="") as f:
        csv.writer(f).writerow([first["video"], "c", 0.5, 0.123456])
    assert _run_db(tmp_path, "c", d, lst, vp, wm, mo) == 2


def test_out_outside_workdir_refused(monkeypatch, tmp_path):
    monkeypatch.delenv("TVJS_ALLOW_OUT_ANYWHERE", raising=False)
    with pytest.raises(SystemExit):
        TV.main(["table", "--db_dirs", str(tmp_path), "--out_dir", str(tmp_path / "r")])


def test_motion_rows_must_match_current_clip(tmp_path):
    cd = tmp_path / "clips"; cd.mkdir(); (cd / "a.mp4").write_bytes(b"now")
    m = tmp_path / "m.jsonl"
    m.write_text(json.dumps({"id": "x/a.mp4", "motion": 0.3, "src": "old"}) + "\n")
    assert TV.read_motion(str(m), str(cd)) == {} and TV.read_motion(str(m)) == {"a": 0.3}
    m.write_text(json.dumps({"id": "x/a.mp4", "motion": 0.3, "src": TV._src_fp(str(cd / "a.mp4"))}) + "\n")
    assert TV.read_motion(str(m), str(cd)) == {"a": 0.3}


def test_wmreward_needs_clips_dir(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=6)
    assert TV.main(["db", "--unverified", "1", "--name", "w", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--wmreward", str(wm),
                    "--n_boot", "200", "--out_dir", str(tmp_path / "w")]) == 2


def test_videophy_table_must_match_run_record(tmp_path):
    """VideoPhy 표의 PC 가 이 실행의 공식 출력 (videophy_pc.csv) 과 다르면 멈춤, 원본 sha 가 다르면 멈춤 (Codex batch r17)."""
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=6)
    vids = [r["video"] for r in csv.DictReader(open(lst))]
    lines = [json.loads(x) for x in open(d / "scores.jsonl")]
    with open(d / "scores.jsonl", "w") as f:
        for r in lines:
            f.write(json.dumps({**r, "frames": list(range(10)), "native_fps": 10.0}) + "\n")
    cd = tmp_path / "clipsdir"; cd.mkdir(); import hashlib
    ent = {}
    for i, v in enumerate(vids):
        (cd / os.path.basename(v)).write_bytes(f"c{i}".encode())
        ent[v] = {"lo": 0, "hi": 9, "fps": 10.0, "n_frames": 10, "short": 0, "out_sha": hashlib.sha256(f"c{i}".encode()).hexdigest()}
    man, vfp, extra = _bundle(tmp_path, vids, vp, ent, cd)
    base = ["db", "--name", "p", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "200"] + extra
    assert TV.main(base + ["--out_dir", str(tmp_path / "ok")]) == 0
    assert TV.main(base[:base.index("--videophy_record")] + base[base.index("--videophy_record") + 2:] + ["--out_dir", str(tmp_path / "x")]) == 2   # 묶음 빠짐
    rec = base[base.index("--videophy_record") + 1]
    rows = list(csv.reader(open(rec))); rows[0][2] = "0.999"
    with open(rec, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    assert TV.main(base + ["--out_dir", str(tmp_path / "a")]) == 2                                   # 다른 실행의 PC
    rows[0][2] = list(csv.DictReader(open(vp)))[0]["pc"]
    with open(rec, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    vs = base[base.index("--video_sha") + 1]; j = json.load(open(vs)); j[vids[1]] = "other"; json.dump(j, open(vs, "w"))
    assert TV.main(base + ["--out_dir", str(tmp_path / "b")]) == 2                                   # 원본이 VJS 를 잰 때와 다름


def test_table_rejects_duplicate_db(tmp_path):
    d, lst, vp, _, mo = _fake_db(tmp_path / "o", n_scenes=12, pairs=False, wm=False)
    assert TV.main(["db", "--unverified", "1", "--name", "openvid", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "200", "--out_dir", str(tmp_path / "e1")]) == 0
    assert TV.main(["table", "--db_dirs", str(tmp_path / "e1"), str(tmp_path / "e1"), "--out_dir", str(tmp_path / "r")]) == 2


def test_motion_needs_clips_dir(tmp_path):
    d, lst, vp, wm, mo = _fake_db(tmp_path, n_scenes=6)
    assert TV.main(["db", "--unverified", "1", "--name", "m", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--motion", str(mo), "--n_boot", "200",
                    "--out_dir", str(tmp_path / "m")]) == 2


def test_unverified_db_not_used_for_selection(tmp_path):
    """검증 묶음 없는 db 는 --unverified 1 이어야 하고, table 은 그 DB 로 k 를 고르지 않음 (Codex batch r18)."""
    d, lst, vp, _, mo = _fake_db(tmp_path, n_scenes=12, pairs=False, wm=False, prefix="o")
    assert TV.main(["db", "--name", "openvid", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "200", "--out_dir", str(tmp_path / "a")]) == 2
    assert TV.main(["db", "--name", "openvid", "--unverified", "1", "--scores_dir", str(d), "--videophy", str(vp), "--list", str(lst), "--n_boot", "200",
                    "--out_dir", str(tmp_path / "b")]) == 0
    assert TV.main(["table", "--db_dirs", str(tmp_path / "b"), "--out_dir", str(tmp_path / "r")]) == 3


def test_scores_use_measure_last_row_rule(tmp_path):
    """같은 파일 안은 마지막 줄 (다시 잰 줄), 파일 사이에서 값이 같으면 괜찮음, 다르면 멈춤 (Codex batch r18·r20)."""
    d = tmp_path / "vjs"; d.mkdir()
    (d / "scores.jsonl").write_text(json.dumps({"id": "a", "score": None}) + "\n" + json.dumps({"id": "a", "score": 3.0}) + "\n"
                                    + json.dumps({"id": "b", "score": 2.0}) + "\n" + json.dumps({"id": "c", "score": 1.0}) + "\n" + json.dumps({"id": "c", "score": None}) + "\n")
    (d / "scores_s0of2.jsonl").write_text(json.dumps({"id": "b", "score": 2.0}) + "\n")
    assert TV.read_scores(str(d)) == {"a": 3.0, "b": 2.0}   # c 는 마지막 줄이 실패

def test_motion_b5_dict_src(tmp_path):
    cd = tmp_path / "c"; cd.mkdir(); (cd / "a.mp4").write_bytes(b"vid")
    m = tmp_path / "m.jsonl"
    m.write_text(json.dumps({"id": "x/a.mp4", "u_mag": 1.5, "valid_frac": 0.5, "src": {"video_fp": TV.wm_file_fp(str(cd / "a.mp4")), "prompt_sha": "p"}}) + "\n")
    assert TV.read_motion(str(m), str(cd)) == {"a": 1.5}


def test_measure_rows_conflict_between_files_stops(tmp_path):
    """다른 scores 파일의 성공 줄끼리 값이 다르면 (파일 시각만으로 최신을 모름) 멈춤; 같으면 괜찮음 (Codex batch r19)."""
    d = tmp_path / "vjs"; d.mkdir()
    (d / "scores_s0of2.jsonl").write_text(json.dumps({"id": "a", "score": 1.0}) + "\n")
    (d / "scores.jsonl").write_text(json.dumps({"id": "a", "score": 1.0}) + "\n")
    assert SV.measure_last_rows(str(d))["a"]["score"] == 1.0
    (d / "scores.jsonl").write_text(json.dumps({"id": "a", "score": 2.0}) + "\n")
    with pytest.raises(SystemExit):
        SV.measure_last_rows(str(d))


def test_measure_rows_success_then_failure_in_other_file_stops(tmp_path):
    """A 파일 성공 뒤 B 파일 실패, A 에 다른 영상이 더 붙어 A 가 더 새로워진 경우: 어느 것이 최신인지 몰라 멈춤 (Codex batch r20)."""
    import time
    d = tmp_path / "vjs"; d.mkdir()
    (d / "scores_s1of2.jsonl").write_text(json.dumps({"id": "a", "score": None}) + "\n")
    time.sleep(0.02)
    (d / "scores_s0of2.jsonl").write_text(json.dumps({"id": "a", "score": 1.0}) + "\n" + json.dumps({"id": "b", "score": 2.0}) + "\n")
    with pytest.raises(SystemExit):
        TV.read_scores(str(d))


def test_motion_other_max_side_and_missing_stop(tmp_path):
    cd = tmp_path / "c"; cd.mkdir(); (cd / "a.mp4").write_bytes(b"v")
    m = tmp_path / "m.jsonl"
    m.write_text(json.dumps({"id": "x/a.mp4", "motion": 0.2, "src": TV._src_fp(str(cd / "a.mp4")), "max_side": 64}) + "\n")
    assert TV.read_motion(str(m), str(cd), 128) == {} and TV.read_motion(str(m), str(cd), 64) == {"a": 0.2}
