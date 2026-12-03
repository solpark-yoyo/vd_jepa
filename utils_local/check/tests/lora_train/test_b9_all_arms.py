"""B9 전 loss 비교 (2026-11-17): vjs_rw_contrastive registry, rw_weights (학습 clip 정확 VJS → B3·B4 꼴 가중치), b9_table verdicts·best·metrics_name."""
import csv
import json
import math
import os

import pytest

from test_lora_train import _arm, _log, _run, fake_data  # noqa: F401  (fixture 재사용)
from utils_local.lora_train import losses as L
from utils_local.lora_train import rw_weights as RW


def test_registry_has_all_b9_arms():
    for n in ("base", "aprx_vjs_loss", "repa", "vjs_rw", "vjs_rw_contrastive", "vjs_draft"):
        assert L.get(n).name == n
    assert L.get("vjs_draft").base_coef == 0.0


def _setup_clips(tmp_path, caps=("a", "b", "c")):
    d = tmp_path / "data"; d.mkdir(exist_ok=True)
    stems = [f"c{i}" for i in range(len(caps))]
    import hashlib
    src = {s: {"path": f"datasets/x/{s}.mp4", "caption_sha": hashlib.sha256(c.encode()).hexdigest()[:16]} for s, c in zip(stems, caps)}
    json.dump({"stems": stems, "src": src}, open(d / "manifest.json", "w"))
    clips = tmp_path / "clips.csv"
    with open(clips, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "caption"])
        for s, c in zip(stems, caps):
            w.writerow([f"datasets/x/{s}.mp4", c])
        w.writerow(["datasets/x/unused.mp4", "z"])                   # manifest 에 없는 clip 은 목록에 안 들어감
    return str(d), str(clips), stems


def _scores(path, vals):
    with open(path, "w") as f:
        for k, v in vals.items():
            f.write(json.dumps({"id": k, "score": v}) + "\n")


def test_rw_weights_score_group_all_matches_b3_form(tmp_path):
    d, clips, stems = _setup_clips(tmp_path)
    lst = str(tmp_path / "rw" / "list.csv")
    rows = RW.make_list(d, clips, "all", lst)
    assert [r["stem"] for r in rows] == stems and {r["prompt_id"] for r in rows} == {"all"}
    sc = {f"datasets/x/c{i}.mp4": v for i, v in enumerate([1.0, 2.0, 4.0])}
    _scores(tmp_path / "s.jsonl", sc)
    out = str(tmp_path / "rw" / "w.csv")
    RW.make_weights(lst, str(tmp_path / "s.jsonl"), "", "score", 1.0, 1.0, out)
    w = {r["stem"]: float(r["weight"]) for r in csv.DictReader(open(out))}
    x = [1.0, 2.0, 4.0]; m = sum(x) / 3; sd = math.sqrt(sum((v - m) ** 2 for v in x) / 3)
    e = [math.exp((v - m) / sd) for v in x]
    ref = [3 * v / sum(e) for v in e]
    assert [w[s] for s in stems] == pytest.approx(ref) and sum(w.values()) == pytest.approx(3.0)
    assert w["c2"] > w["c1"] > w["c0"]
    assert json.load(open(str(tmp_path / "rw" / "w.json")))["groups"] == 1


def test_rw_weights_caption_group_is_degenerate_and_contrastive(tmp_path):
    d, clips, stems = _setup_clips(tmp_path)
    lst = str(tmp_path / "list.csv")
    RW.make_list(d, clips, "caption", lst)
    sc = {f"datasets/x/c{i}.mp4": v for i, v in enumerate([1.0, 2.0, 4.0])}
    sh = {f"datasets/x/c{i}.mp4": v for i, v in enumerate([0.0, 3.0, 1.0])}       # contrastive r = 1, −1, 3
    _scores(tmp_path / "s.jsonl", sc); _scores(tmp_path / "h.jsonl", sh)
    out = str(tmp_path / "w.csv")
    RW.make_weights(lst, str(tmp_path / "s.jsonl"), "", "score", 1.0, 1.0, out)
    assert all(float(r["weight"]) == 1.0 for r in csv.DictReader(open(out)))     # caption 이 clip 마다 다름 → w = 1
    lst2 = str(tmp_path / "list2.csv"); RW.make_list(d, clips, "all", lst2)
    RW.make_weights(lst2, str(tmp_path / "s.jsonl"), str(tmp_path / "h.jsonl"), "contrastive", 1.0, 1.0, out)
    r = {x["stem"]: x for x in csv.DictReader(open(out))}
    assert [float(r[s]["reward"]) for s in stems] == [1.0, -1.0, 3.0]
    assert float(r["c2"]["weight"]) > float(r["c0"]["weight"]) > float(r["c1"]["weight"])


def test_rw_weights_src_mismatch_stops(tmp_path):
    d, clips, stems = _setup_clips(tmp_path)
    m = json.load(open(os.path.join(d, "manifest.json"))); m["src"]["c1"]["path"] = "datasets/other/c1.mp4"
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    with pytest.raises(SystemExit):
        RW.make_list(d, clips, "all", str(tmp_path / "l.csv"))


def test_b9_table_duplicate_key_and_prompt_mismatch_stop(tmp_path):
    from utils_local.physical_aware import b9_table as T
    ref = ([{"prompt_id": "p0", "seed": "0", "video": "a.mp4", "prompt": "x"}], {})
    arm = ([{"prompt_id": "p0", "seed": "0", "video": "b.mp4", "prompt": "y"}], {})
    with pytest.raises(SystemExit):
        T.pairs_of(ref, arm)
    dup = ([{"prompt_id": "p0", "seed": "0", "video": "b.mp4", "prompt": "x"}] * 2, {})
    with pytest.raises(SystemExit):
        T.pairs_of(ref, dup)


def test_rw_weights_missing_score_or_duplicate_stem_stops(tmp_path):
    d, clips, stems = _setup_clips(tmp_path)
    lst = str(tmp_path / "list.csv"); RW.make_list(d, clips, "all", lst)
    for sc in ({"datasets/x/c0.mp4": 1.0, "datasets/x/c1.mp4": 2.0},                                  # c2 누락
               {"datasets/x/c0.mp4": 1.0, "datasets/x/c1.mp4": 2.0, "datasets/x/c2.mp4": float("nan")}):  # 모두 있으나 NaN
        _scores(tmp_path / "s.jsonl", sc)
        with pytest.raises(SystemExit):
            RW.make_weights(lst, str(tmp_path / "s.jsonl"), "", "score", 1.0, 1.0, str(tmp_path / "w.csv"))
    with open(clips, "a") as f:
        f.write("datasets/y/c0.mp4,dup\n")
    with pytest.raises(SystemExit):
        RW.make_list(d, clips, "all", lst)


def test_vjs_rw_contrastive_trains_with_own_name(fake_data):  # noqa: F811
    tmp, data, ck = fake_data
    w = tmp / "w.csv"; w.write_text("stem,weight\nc0,2.0\nc1,0.5\nc2,0.5\n")
    o1, o2 = str(tmp / "rw"), str(tmp / "rwc")
    assert _run(ck, data, o1, "vjs_rw", "--rw_weights", str(w)) == 0
    assert _run(ck, data, o2, "vjs_rw_contrastive", "--rw_weights", str(w)) == 0
    c1 = json.load(open(os.path.join(o1, "conf.json"))); c2 = json.load(open(os.path.join(o2, "conf.json")))
    assert c1["loss"] == "vjs_rw" and c2["loss"] == "vjs_rw_contrastive" and c1["rw_weights"] == c2["rw_weights"]
    assert [r["base"] for r in _log(o1)] == [r["base"] for r in _log(o2)]       # 같은 가중치 → 같은 학습
    with pytest.raises(SystemExit):                                               # 이름이 다른 loss 로 같은 폴더를 이어 하지 않음
        _run(ck, data, o1, "vjs_rw_contrastive", "--rw_weights", str(w))


def test_b9_table_verdicts_best_and_metrics_name(tmp_path):
    from utils_local.physical_aware import b9_table as T
    cond = str(tmp_path / "c"); n = 8
    _arm(cond, "baseline", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.4, "pc2": 3} for _ in range(n)])
    _arm(cond, "base", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.4, "pc2": 3} for _ in range(n)])
    _arm(cond, "vjs_rw", [{"vjs": 1.0, "u": 1.0 + 0.1 * i, "sa": 0.6, "pc": 0.6 + 0.01 * i, "pc2": 4} for i in range(n)])
    _arm(cond, "vjs_draft", [{"vjs": 1.0, "u": 1.0 + 0.1 * i, "sa": 0.6, "pc": 0.3 - 0.01 * i, "pc2": 2} for i in range(n)])
    for arm in ("baseline", "base", "vjs_rw", "vjs_draft"):                       # CLIP 별 하위 폴더 이름으로 옮김
        ev = os.path.join(cond, "eval", arm); os.makedirs(os.path.join(ev, "pgml_x"))
        rows = [json.loads(x) for x in open(os.path.join(ev, "metrics.jsonl"))]
        for i, r in enumerate(rows):
            r["pgml_trans"] = {"base": 1.0, "baseline": 1.0, "vjs_rw": 0.5, "vjs_draft": 2.0}[arm] + 0.01 * i
        with open(os.path.join(ev, "pgml_x", "metrics.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        os.remove(os.path.join(ev, "metrics.jsonl"))
    assert T.main(["--cond_dir", cond, "--arms", "baseline,base,vjs_rw,vjs_draft", "--proxy_arm", "vjs_rw", "--verdict_ref", "base",
                   "--metrics_name", "pgml_x/metrics.jsonl"]) == 0
    r = json.load(open(os.path.join(cond, "eval", "B9_table.json")))
    assert set(r["verdicts"]) == {"vjs_rw", "vjs_draft"} and r["verdicts"]["vjs_draft"]["verdict"] == "아니오"
    assert r["verdict"]["arm"] == "vjs_rw" and r["verdicts"]["vjs_rw"]["verdict"] == r["verdict"]["verdict"]
    assert r["best"]["videophy_pc_raw_mean"] == "vjs_rw" and r["best"]["pgml_trans_mean"] == "vjs_rw"
    assert r["best"]["videophy_pc_vs_base"]["arm"] == "vjs_rw" and r["best"]["pgml_trans_vs_base"]["arm"] == "vjs_rw"
    assert r["arms"]["vjs_draft"]["pgml_trans_mean"] == pytest.approx(2.035) and r["metrics_name"] == "pgml_x/metrics.jsonl"


# ---------------------------------------------------------------- 2026-11-17 판정 기준 = VideoREPA (사용자 규칙)
def _b9_vr_cond(tmp_path, rw_pc0=0.7):
    cond = str(tmp_path / "vr"); n = 8
    _arm(cond, "baseline", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.4, "pc2": 3} for _ in range(n)])
    _arm(cond, "base", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.4, "pc2": 3} for _ in range(n)])
    _arm(cond, "videorepa", [{"vjs": 0.0, "u": 1.0 + 0.05 * i, "sa": 0.6, "pc": 0.5 + 0.005 * i, "pc2": 3} for i in range(n)])
    _arm(cond, "aprx_vjs_loss", [{"vjs": 1.0, "u": 1.0 + 0.1 * i, "sa": 0.6, "pc": 0.45 + 0.001 * i, "pc2": 4} for i in range(n)])  # base 는 이기나 VideoREPA 는 못 이김
    _arm(cond, "vjs_rw", [{"vjs": 1.0, "u": 1.0 + 0.1 * i, "sa": 0.6, "pc": rw_pc0 + 0.01 * i, "pc2": 4} for i in range(n)])
    _arm(cond, "vjs_draft", [{"vjs": 1.0, "u": 1.0 + 0.1 * i, "sa": 0.6, "pc": 0.3 - 0.01 * i, "pc2": 2} for i in range(n)])
    return cond, "baseline,base,videorepa,aprx_vjs_loss,vjs_rw,vjs_draft"


def test_b9_verdict_vs_videorepa_any_vjs_arm(tmp_path):
    from utils_local.physical_aware import b9_table as T
    cond, arms = _b9_vr_cond(tmp_path)
    assert T.main(["--cond_dir", cond, "--arms", arms]) == 0                    # 새 기본: refs videorepa,base,baseline, verdict_ref videorepa
    r = json.load(open(os.path.join(cond, "eval", "B9_table.json")))
    v = r["verdict"]
    assert r["verdict_ref"] == "videorepa" and v["ref"] == "videorepa" and v["verdict"] == "예"
    assert v["winning_arms"] == ["vjs_rw"] and v["arm"] == "vjs_rw" and v["judged_arms"] == ["aprx_vjs_loss", "vjs_rw", "vjs_draft"]
    assert v["per_arm"]["aprx_vjs_loss"]["verdict"] == "아니오" and v["per_arm"]["vjs_draft"]["verdict"] == "아니오"
    assert r["verdicts"]["aprx_vjs_loss"]["verdict"] == "아니오" and r["verdicts_vs"]["base"]["aprx_vjs_loss"]["verdict"] == "예"   # base 대비는 2 차 줄
    assert "videorepa" in r["verdicts_vs"]["base"] and "baseline" in r["verdicts_vs"]
    assert set(r["secondary_vs_ref"]["vjs_rw"]) == {"videophy2_pc", "videophy2_sa", "lpmc_trans", "pgml_trans", "clip_temp", "clip_text"}
    assert r["secondary_vs_ref"]["vjs_rw"]["videophy2_pc"]["mean_diff"] == pytest.approx(1.0)
    assert "VideoREPA" in r["definition"] and "videorepa" in v["rule"]
    assert r["best"]["videophy_pc_vs_videorepa"]["arm"] == "vjs_rw"
    # 옛 호출 (lora_loss_arms_body.sh: --refs base,baseline --proxy_arm aprx_vjs_loss) 도 돌고, 판정 기준 비교를 스스로 더함
    assert T.main(["--cond_dir", cond, "--arms", arms, "--refs", "base,baseline", "--proxy_arm", "aprx_vjs_loss", "--out_dir", cond + "/old"]) == 0
    o = json.load(open(os.path.join(cond, "old", "B9_table.json")))
    assert o["refs"] == ["videorepa", "base", "baseline"] and o["verdict"]["verdict"] == "예" and o["verdict"]["per_arm"] == v["per_arm"]


def test_b9_verdict_vs_videorepa_all_no_and_missing_ref(tmp_path):
    from utils_local.physical_aware import b9_table as T
    cond, arms = _b9_vr_cond(tmp_path, rw_pc0=0.46)                              # vjs_rw 도 VideoREPA 아래
    T.main(["--cond_dir", cond, "--arms", arms])
    v = json.load(open(os.path.join(cond, "eval", "B9_table.json")))["verdict"]
    assert v["verdict"] == "아니오" and v["winning_arms"] == [] and v["arm"] == "aprx_vjs_loss"   # 대표 줄 = proxy_arm
    T.main(["--cond_dir", cond, "--arms", "baseline,base,aprx_vjs_loss,vjs_rw"])   # videorepa arm 없음 → 판단 불가 (base 로 대신하지 않음)
    r = json.load(open(os.path.join(cond, "eval", "B9_table.json")))
    assert r["verdict"]["verdict"] == "판단 불가" and r["verdicts"] == {} and r["verdicts_vs"]["base"]["vjs_rw"]["verdict"] == "예"
    T.main(["--cond_dir", cond, "--arms", "baseline,base,videorepa"])              # 판정 arm 없음 → 판단 불가
    assert json.load(open(os.path.join(cond, "eval", "B9_table.json")))["verdict"]["verdict"] == "판단 불가"


def test_b9_verdict_pair_kept_when_judged_arm_in_refs(tmp_path):
    """판정 arm 이 --refs 에도 있어도 (판정 arm − videorepa) 짝은 순서와 무관하게 만들어짐 (Codex r1)."""
    from utils_local.physical_aware import b9_table as T
    cond, arms = _b9_vr_cond(tmp_path)
    got = []
    for refs in ("videorepa,vjs_rw", "vjs_rw,videorepa"):
        T.main(["--cond_dir", cond, "--arms", arms, "--refs", refs])
        r = json.load(open(os.path.join(cond, "eval", "B9_table.json")))
        assert ("vjs_rw", "videorepa") in {(x["arm"], x["ref"]) for x in r["comparisons"]}
        got.append(r["verdict"]["per_arm"])
    assert got[0] == got[1] and got[0]["vjs_rw"]["verdict"] == "예"


def test_b9_verdict_all_ties_is_no_not_undecidable(tmp_path):
    """PC 짝 차이가 모두 0 (동률) 이면 부호 p = 1 → 아니오 (판단 불가 아님; Codex r2)."""
    from utils_local.physical_aware import b9_table as T
    cond = str(tmp_path / "t"); n = 8
    _arm(cond, "videorepa", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.5, "pc2": 3} for _ in range(n)])
    _arm(cond, "vjs_rw", [{"vjs": 0.0, "u": 1.0 + 0.1 * i, "sa": 0.6, "pc": 0.5, "pc2": 3} for i in range(n)])
    T.main(["--cond_dir", cond, "--arms", "videorepa,vjs_rw"])
    v = json.load(open(os.path.join(cond, "eval", "B9_table.json")))["verdict"]
    assert v["verdict"] == "아니오" and v["pc_sign_p"] == 1.0 and v["n_joint"] == n
