"""B19 (b19_table) 의 CPU 점검: arm 목록 확인 · prompt 목록 · 표 (최고 행 표시, 빠진 평가)."""
import csv
import json
import os

import pytest

from utils_local.physbench import b19_table as B


def _lora(root, pat, lam=0.1, lr=1e-4, rank=16, name="x_t1"):
    d = root / pat.replace("*", "1") / "seed=0" if "*" in pat else root / pat / "seed=0"
    d.mkdir(parents=True)
    (d / "lora.safetensors").write_bytes(b"w")
    (d / "conf.json").write_text(json.dumps({"lr": lr, "rank": rank, "lambda0": lam}))
    return d


def _all(root, arms):
    for _, _, _, pat, lam in arms:
        if pat:
            _lora(root, pat, lam if lam is not None else 0.0)


def test_arms_without_strong(tmp_path):
    _all(tmp_path, B.ARMS)
    a = B.build_arms(str(tmp_path))
    assert [x[0] for x in a] == [x[0] for x in B.ARMS] and a[0][3] == ""
    assert "vjs_draft" not in [x[0] for x in a]


def test_strong_needs_both(tmp_path):
    _all(tmp_path, B.ARMS)
    _lora(tmp_path, B.STRONG[0][3], 0.5)
    assert len(B.build_arms(str(tmp_path))) == len(B.ARMS)          # 하나만 끝남 → 더하지 않음
    _lora(tmp_path, B.STRONG[1][3], 0.5)
    assert [x[0] for x in B.build_arms(str(tmp_path))][-2:] == [B.STRONG[0][0], B.STRONG[1][0]]


def test_wrong_lambda_stops(tmp_path):
    _all(tmp_path, [x for x in B.ARMS if x[0] != "pgml_loss"])
    _lora(tmp_path, [x for x in B.ARMS if x[0] == "pgml_loss"][0][3], 0.01)
    with pytest.raises(SystemExit):
        B.build_arms(str(tmp_path))


def test_missing_lora_stops(tmp_path):
    _all(tmp_path, [x for x in B.ARMS if x[0] != "base"])
    with pytest.raises(SystemExit):
        B.build_arms(str(tmp_path))


def _csv(path, ids):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["prompt_id", "caption", "upsampled_caption"])
        w.writerows((i, f"short, {i}", "LONG") for i in ids)


def test_prompts_use_short_caption(tmp_path):
    _csv(tmp_path / "a.csv", [f"vp2_{i}" for i in range(10)]); _csv(tmp_path / "b.csv", [f"pgb_{i}" for i in range(10)])
    B.make_prompts(str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), 42, str(tmp_path / "o"))
    r = list(csv.DictReader(open(tmp_path / "o" / "prompts.csv")))
    assert len(r) == 20 and r[0] == {"id": "vp2_0", "prompt": "short, vp2_0"}
    c = list(csv.DictReader(open(tmp_path / "o" / "captions_phygenbench.csv")))
    from utils_local.common import video_out as VO                       # 영상 이름 = gen --videos_dir 의 이름 (prompt 글 hash + seed)
    assert c[0] == {"video": f"{VO.video_id('short, pgb_0', 42)}.mp4", "caption": "short, pgb_0"} and len(c) == 10
    assert c[0]["video"].startswith("v") and c[0]["video"].endswith("_s42.mp4") and len({x["video"] for x in c}) == 10
    for b, pre in (("videophy2", "vp2_"), ("phygenbench", "pgb_")):          # bench 마다 생성 입력 (gen --prompts)
        p = list(csv.DictReader(open(tmp_path / "o" / f"prompts_{b}.csv")))
        assert len(p) == 10 and p[0] == {"id": f"{pre}0", "prompt": f"short, {pre}0"}


def test_prompts_same_caption_twice_stops(tmp_path):
    """같은 caption 이 둘이면 영상 이름 (prompt 글 hash) 이 겹쳐 한 파일을 덮어씀 → 멈춤."""
    with open(tmp_path / "a.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["prompt_id", "caption", "upsampled_caption"]); w.writerows((f"vp2_{i}", "same" if i < 2 else f"c{i}", "L") for i in range(10))
    _csv(tmp_path / "b.csv", [f"pgb_{i}" for i in range(10)])
    with pytest.raises(SystemExit):
        B.make_prompts(str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), 42, str(tmp_path / "o"))


def test_prompts_overlap_stops(tmp_path):
    ids = [f"p{i}" for i in range(10)]
    _csv(tmp_path / "a.csv", ids); _csv(tmp_path / "b.csv", ids)
    with pytest.raises(SystemExit):
        B.make_prompts(str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), 42, str(tmp_path / "o"))


def _eval(ev, code, both, avg=0.5, sa=0.6, pc=0.7, overall=None):
    d = ev / "physical_aware" / "videophy2" / code; d.mkdir(parents=True)
    (d / "videophy2.json").write_text(json.dumps({"n": 10, "SA": {"ge4": sa}, "PC": {"ge4": pc}, "SA_PC_both_ge4": both}))
    (d / "videophy2_tracks.json").write_text(json.dumps({"Overall": {"score": both if overall is None else overall}}))
    if avg is not None:
        g = ev / "physical_aware" / "phygenbench" / code; g.mkdir(parents=True)
        (g / "phygenbench.json").write_text(json.dumps({"n": 10, "Avg": avg, **{k: {"score": avg} for k in B.DOMAINS}}))


ARMS = [{"code": "baseline", "display": "baseline", "group": "baseline"}, {"code": "base", "display": "base", "group": "baseline"},
        {"code": "o1", "display": "ours (a)", "group": "ours"}, {"code": "o2", "display": "ours (b)", "group": "ours"}]


def test_table_best_and_tiebreak(tmp_path):
    _eval(tmp_path, "baseline", 0.3); _eval(tmp_path, "base", 0.4)
    _eval(tmp_path, "o1", 0.5, avg=0.4); _eval(tmp_path, "o2", 0.5, avg=0.6)         # both≥4 동률 → Avg 로
    rows, missing = B.make_table(ARMS, str(tmp_path))
    assert not missing
    md = (tmp_path / "B19_table.md").read_text()
    assert "| base<sup>*</sup> |" in md and "| ours (b)<sup>*</sup> |" in md and "| baseline |" in md and "| ours (a) |" in md
    assert (tmp_path / "o2" / "phygenbench.json").is_file() and (tmp_path / "o2" / "videophy2_tracks.json").is_file()


def test_table_exact_tie_marks_both(tmp_path):
    _eval(tmp_path, "baseline", 0.3); _eval(tmp_path, "base", 0.3)
    _eval(tmp_path, "o1", 0.5); _eval(tmp_path, "o2", 0.5)
    rows, _ = B.make_table(ARMS, str(tmp_path))
    assert B.best_codes(rows) == {"baseline", "base", "o1", "o2"}


def test_table_missing_is_dash_not_zero(tmp_path):
    _eval(tmp_path, "baseline", 0.3, avg=None); _eval(tmp_path, "base", 0.3); _eval(tmp_path, "o1", 0.5)
    rows, missing = B.make_table(ARMS, str(tmp_path))
    assert missing == {"baseline": ["phygenbench"], "o2": ["videophy2", "phygenbench"]}
    r = {x["code"]: x for x in rows}
    assert r["baseline"]["avg"] is None and r["o2"]["both"] is None
    md = (tmp_path / "B19_table.md").read_text()
    assert "<sup>*</sup> |" not in md                                                                           # baseline: 동률 후보의 Avg 없음, ours: o2 의 both≥4 없음 → 둘 다 보류
    assert B.pending_groups(rows) == ["baseline", "ours"] and B.best_codes(rows) == set() and "표시 보류: baseline" in md
    assert "| ours (b) | — |" in (tmp_path / "B19_table.md").read_text()


def test_table_track_mismatch_stops(tmp_path):
    _eval(tmp_path, "baseline", 0.3, overall=0.4)
    with pytest.raises(SystemExit):
        B.make_table(ARMS[:1], str(tmp_path))


def test_table_json_name(tmp_path):
    _eval(tmp_path, "baseline", 0.3)
    B.make_table(ARMS[:1], str(tmp_path), setting="gen1x2x3_nfe4_seed5")
    d = json.loads((tmp_path / "B19_table.json").read_text())
    assert d["setting"] == "gen1x2x3_nfe4_seed5" and d["rows"][0]["code"] == "baseline"
    assert not (tmp_path / "B19_table.jso.json").exists() and "gen1x2x3_nfe4_seed5" in (tmp_path / "B19_table.md").read_text()


def test_table_ignores_unvalidated_old_json(tmp_path):
    _eval(tmp_path, "baseline", 0.9); _eval(tmp_path, "base", 0.3)            # baseline 의 옛 json 은 이번 실행에서 확인되지 않음
    valid = {("base", "videophy2"), ("base", "phygenbench"), ("baseline", "phygenbench")}
    rows, missing = B.make_table(ARMS[:2], str(tmp_path), valid=valid)
    assert missing == {"baseline": ["videophy2"]} and B.best_codes(rows) == set() and B.pending_groups(rows) == ["baseline"]   # 묶음에 빠진 행이 있으면 최고 표시 보류
    assert not (tmp_path / "baseline" / "videophy2.json").exists() and (tmp_path / "baseline" / "phygenbench.json").exists()


@pytest.mark.parametrize("code", ["../x", "/abs", "a/b", "..", ".hidden"])
def test_table_bad_code_stops(tmp_path, code):
    with pytest.raises(SystemExit):
        B.make_table([{"code": code, "display": "x", "group": "ours"}], str(tmp_path))


def test_table_symlink_arm_dir_stops(tmp_path):
    ev = tmp_path / "ev"; ev.mkdir(); out = tmp_path / "outside"; out.mkdir()
    _eval(ev, "baseline", 0.3); (ev / "baseline").symlink_to(out)
    with pytest.raises(SystemExit):
        B.make_table(ARMS[:1], str(ev))
    assert not list(out.iterdir())


def test_outputs_must_be_inside_workdir(tmp_path):
    with pytest.raises(SystemExit):
        B.inside_workdir(str(tmp_path))
    assert B.inside_workdir(os.path.join(B.ROOT, "workdir", "online", "x"))


def test_only_skips_other_loras(tmp_path):
    assert [x[0] for x in B.build_arms(str(tmp_path), ("baseline",))] == ["baseline"]       # 다른 LoRA 가 없어도 됨
    with pytest.raises(SystemExit):
        B.build_arms(str(tmp_path), ("nope",))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1.5, -0.1])
def test_table_bad_value_stops(tmp_path, bad):
    _eval(tmp_path, "baseline", 0.3, sa=bad)
    with pytest.raises(SystemExit):
        B.make_table(ARMS[:1], str(tmp_path))


def test_table_null_domain_stops(tmp_path):
    _eval(tmp_path, "baseline", 0.3)
    p = tmp_path / "physical_aware" / "phygenbench" / "baseline" / "phygenbench.json"
    d = json.loads(p.read_text()); d["Optics"]["score"] = None; p.write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        B.make_table(ARMS[:1], str(tmp_path))


def test_stale_copy_is_moved_not_deleted(tmp_path):
    _eval(tmp_path, "baseline", 0.3)
    B.make_table(ARMS[:1], str(tmp_path))                                                   # 먼저 정상 복사
    B.make_table(ARMS[:1], str(tmp_path), valid={("baseline", "phygenbench")})              # 재평가 실패
    d = tmp_path / "baseline"
    assert not (d / "videophy2.json").exists() and (d / "videophy2.json.stale").exists() and (d / "phygenbench.json").exists()


def test_single_top_without_avg_is_still_best(tmp_path):
    _eval(tmp_path, "baseline", 0.6, avg=None); _eval(tmp_path, "base", 0.3)
    rows, _ = B.make_table(ARMS[:2], str(tmp_path))
    assert B.best_codes(rows) == {"baseline"} and B.pending_groups(rows) == []


def test_only_ignores_broken_strong(tmp_path):
    _lora(tmp_path, B.STRONG[0][3], 0.01)                                                   # 강화판 conf 가 틀려도 고르지 않았으면 멈추지 않음
    assert [x[0] for x in B.build_arms(str(tmp_path), ("baseline",))] == ["baseline"]


def test_tmp_symlink_stops(tmp_path):
    out = tmp_path / "outside.txt"; out.write_text("keep")
    (tmp_path / "B19_table.md.tmp").symlink_to(out)
    _eval(tmp_path, "baseline", 0.3)
    with pytest.raises(SystemExit):
        B.make_table(ARMS[:1], str(tmp_path))
    assert out.read_text() == "keep"


def test_group_best_held_when_a_row_misses_primary_metric():
    """묶음 안에 both≥4 가 빠진 행이 있으면 최고 표시를 보류."""
    from utils_local.physbench import b19_table as B
    rows = [{"code": "a", "group": "ours", "both": 0.5, "avg": 0.4}, {"code": "b", "group": "ours", "both": None, "avg": None},
            {"code": "c", "group": "baseline", "both": 0.3, "avg": 0.2}]
    assert B.group_best(rows, "ours") == (set(), True) and B.group_best(rows, "baseline") == ({"c"}, False)
    assert B.best_codes(rows) == {"c"} and B.pending_groups(rows) == ["ours"]
