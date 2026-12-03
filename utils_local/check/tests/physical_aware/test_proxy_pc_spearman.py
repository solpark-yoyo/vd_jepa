"""proxy_pc_spearman (proxy 대 VideoPhy PC Spearman 표) CPU 시험: genlist·cands·table·merge, 빠진 값이면 표를 안 씀."""
import csv
import json
import os

import numpy as np
from scipy import stats

from utils_local.physical_aware import proxy_pc_spearman as m


def _csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)


def _db(tmp_path, n=24, drop_wm=0):
    rng = np.random.default_rng(0)
    sd = tmp_path / "vjs"; (sd / "sv").mkdir(parents=True)
    vids = [f"videos/p{i:02d}_s0.mp4" for i in range(n)]
    pcs = rng.uniform(0, 1, n)
    with open(sd / "scores.jsonl", "w") as f:
        for i, v in enumerate(vids):
            sv = np.sort(rng.uniform(0.1, 5, 32))[::-1] * (1 + pcs[i])
            np.save(sd / "sv" / (v.replace("/", "__") + ".npy"), sv)
            f.write(json.dumps({"id": v, "score": float(np.log(np.clip(sv, 1e-6, None)).sum())}) + "\n")
    _csv(tmp_path / "list.csv", ["video", "caption"], [[v, f"cap {i}"] for i, v in enumerate(vids)])
    _csv(tmp_path / "vp.csv", ["video", "caption", "sa", "pc"], [[os.path.basename(v), "", 0.5, pcs[i]] for i, v in enumerate(vids)])
    with open(tmp_path / "wm.jsonl", "w") as f:
        for i, v in enumerate(vids[: n - drop_wm]):
            f.write(json.dumps({"cand_video": os.path.basename(v), "surprise": float(1 - pcs[i] + 0.01 * i)}) + "\n")
        f.write('{"cand_video": "broken')   # 끊긴 마지막 줄은 무시
    return vids, pcs


def _table(tmp_path, out):
    return m.main(["table", "--name", "t", "--list", str(tmp_path / "list.csv"), "--scores_dir", str(tmp_path / "vjs"), "--videophy", str(tmp_path / "vp.csv"),
                   "--wmreward", str(tmp_path / "wm.jsonl"), "--ks", "1,2,4,8,16", "--out_dir", str(out)])


def test_table_values_and_sig(tmp_path):
    vids, pcs = _db(tmp_path)
    assert _table(tmp_path, tmp_path / "ev") == 0
    j = json.load(open(tmp_path / "ev" / "proxy_pc_spearman.json"))
    assert list(j["metrics"]) == ["full_vjs", "wmreward", "top1", "top2", "top4", "top8", "top16"]
    # WMReward reward = −surprise (surprise = 1 − PC + 작은 단조 차이) → PC 와 같은 순서에 가까움, ρ > 0
    w = j["metrics"]["wmreward"]
    rho = stats.spearmanr([-(1 - p + 0.01 * i) for i, p in enumerate(pcs)], pcs).statistic
    assert abs(w["spearman_rho"] - rho) < 1e-12 and w["sig"] == (w["spearman_p"] < 0.05)
    assert j["n"] == len(vids)
    rows = list(csv.DictReader(open(tmp_path / "ev" / "proxy_pc_spearman.csv")))
    assert [r["label"] for r in rows] == ["Full VJS", "WMReward", "Top-1", "Top-2", "Top-4", "Top-8", "Top-16"]


def test_missing_value_writes_nothing(tmp_path):
    _db(tmp_path, drop_wm=1)
    out = tmp_path / "ev"; out.mkdir(); (out / "proxy_pc_spearman.json").write_text("{}")   # 옛 표는 지워져야 함
    assert _table(tmp_path, out) == 3
    assert not (out / "proxy_pc_spearman.json").exists()


def test_genlist_cands_merge(tmp_path):
    g = tmp_path / "gen"; (g / "videos").mkdir(parents=True)
    rows = []
    for i in range(3):
        for s in (0, 1000):
            (g / "videos" / f"p{i:02d}_s{s}.mp4").write_bytes(b"x")
            rows.append([f"videos/p{i:02d}_s{s}.mp4", f"p{i:02d}", s, f" prompt {i} "])
    _csv(g / "list.csv", ["video", "prompt_id", "seed", "prompt"], rows)
    out = tmp_path / "list.csv"
    assert m.main(["genlist", "--gen_list", str(g / "list.csv"), "--seed", "0", "--n", "3", "--out", str(out)]) == 0
    r = list(csv.DictReader(open(out)))
    assert [x["video"] for x in r] == [f"videos/p{i:02d}_s0.mp4" for i in range(3)] and r[0]["caption"] == "prompt 0"
    assert m.main(["cands", "--list", str(out), "--out", str(tmp_path / "c.csv")]) == 0
    c = list(csv.DictReader(open(tmp_path / "c.csv")))
    assert list(c[0]) == m.CAND_COLS and c[0]["cand_video"] == "p00_s0.mp4"
    # merge: 없는 DB 는 '—', 유의한 칸은 굵게·*
    (tmp_path / "a").mkdir(); _db(tmp_path / "a")
    assert _table(tmp_path / "a", tmp_path / "a" / "ev") == 0
    assert m.main(["merge", "--db", f"A={tmp_path / 'a' / 'ev' / 'proxy_pc_spearman.json'}", "--db", f"B={tmp_path / 'none.json'}",
                   "--out_dir", str(tmp_path / "res")]) == 0
    md = open(tmp_path / "res" / "proxy_pc_spearman_table.md").read()
    assert "| Full VJS |" in md and "| — |" in md.split("\n")[2] and "B 아직 없음" in md


def test_merge_rejects_ks_mismatch_and_dup_basename(tmp_path):
    (tmp_path / "a").mkdir(); _db(tmp_path / "a")
    assert _table(tmp_path / "a", tmp_path / "a" / "ev") == 0
    j = str(tmp_path / "a" / "ev" / "proxy_pc_spearman.json")
    assert m.main(["merge", "--db", f"A={j}", "--ks", "16,8,4,2,1", "--out_dir", str(tmp_path / "res")]) == 0
    assert m.main(["merge", "--db", f"A={j}", "--ks", "1,2", "--out_dir", str(tmp_path / "res")]) == 2
    assert not (tmp_path / "res" / "proxy_pc_spearman_table.md").exists()   # 실패한 다시 돌림 뒤 옛 표가 남지 않음
    _csv(tmp_path / "a" / "list.csv", ["video", "caption"], [["x/p00_s0.mp4", ""], ["y/p00_s0.mp4", ""]])
    try:
        _table(tmp_path / "a", tmp_path / "a" / "ev2"); assert False
    except SystemExit:
        pass


def test_sv_name_clash_rejected(tmp_path):
    _db(tmp_path)
    _csv(tmp_path / "list.csv", ["video", "caption"], [["a/b__c.mp4", ""], ["a__b/c.mp4", ""]])
    try:
        _table(tmp_path, tmp_path / "ev"); assert False
    except SystemExit as e:
        assert "sv" in str(e)


def test_overlap_counts():
    rows = [{"video": f"v{i:02d}", "pc": float(i), "a": float(i), "b": float(-i)} for i in range(20)]
    o = m.overlap(rows, "a")
    assert o == {"k": 2, "top_pc_top": 2, "bot_pc_bot": 2, "opposite": 0, "chance": 0.2}
    o = m.overlap(rows, "b")
    assert o["top_pc_top"] == 0 and o["bot_pc_bot"] == 0 and o["opposite"] == 4


def test_cluster_permutation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40); y = x + rng.normal(size=40)
    cl = [i // 2 for i in range(40)]
    r1 = m.spearman(list(x), list(y)); r2 = m.spearman(list(x), list(y), clusters=cl)
    assert r1[0] == r2[0] and 0 < r2[2] <= 1
    try:
        m.spearman(list(x), list(y), clusters=[0, 0, 0] + list(range(1, 38))); assert False
    except ValueError:
        pass


def test_pairs_two_pvalues(tmp_path):
    vids, _ = _db(tmp_path, n=24)
    _csv(tmp_path / "list.csv", ["video", "caption", "label", "scene"],
         [[v, "", ("1_Possible" if i % 2 == 0 else "1_Impossible"), str(i // 2)] for i, v in enumerate(vids)])
    # 기본 (--cluster_scene 0) 은 장면이 겹치면 거부
    try:
        _table(tmp_path, tmp_path / "ev"); assert False
    except SystemExit:
        pass
    assert m.main(["table", "--name", "ip", "--list", str(tmp_path / "list.csv"), "--scores_dir", str(tmp_path / "vjs"), "--videophy", str(tmp_path / "vp.csv"),
                   "--wmreward", str(tmp_path / "wm.jsonl"), "--ks", "1,2,4,8,16", "--out_dir", str(tmp_path / "ev"), "--cluster_scene", "1"]) == 0
    j = json.load(open(tmp_path / "ev" / "proxy_pc_spearman.json"))
    mm = j["metrics"]["wmreward"]
    assert mm["spearman_p_scene"] is not None and mm["sig"] == (mm["spearman_p"] < 0.05 and mm["spearman_p_scene"] < 0.05)
    assert m.main(["merge", "--db", f"IP={tmp_path / 'ev' / 'proxy_pc_spearman.json'}", "--out_dir", str(tmp_path / "res")]) == 0
    assert "p 장면" in open(tmp_path / "res" / "proxy_pc_spearman_table.md").read()
