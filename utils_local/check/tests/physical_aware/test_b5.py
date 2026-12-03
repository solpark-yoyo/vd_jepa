"""B5 짝 비교·지표 조립 시험 (CPU, 합성 data, 가중치 없음)."""
import csv, json, math, os, subprocess, sys

import torch

from utils_local.physical_aware import b5_compare as C
from utils_local.physical_aware import b5_metrics as M

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def test_clip_scores_temporal_and_text():
    f = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    temp, text = M.clip_scores(f, torch.tensor([2.0, 0.0]))
    assert abs(temp - 0.5) < 1e-6            # 이웃 cosine (1, 0) 평균
    assert abs(text - 2 / 3) < 1e-6          # frame·text cosine (1, 1, 0) 평균


def test_read_done_ignores_cut_line(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"id": "a", "x": 1}\n{"id": "b", "x": 2}\n{"id": "c"')
    assert set(M.read_done(str(p))) == {"a", "b"}
    assert M.read_done(str(tmp_path / "none.jsonl")) == {}


def test_physics_static_vs_moving():
    g = torch.Generator().manual_seed(0)
    img = torch.rand(3, 64, 96, generator=g)
    mov = torch.stack([torch.roll(img, shifts=k, dims=2) for k in range(8)])     # 1 px/frame 이동
    r = M.physics(mov, "cpu")
    assert set(r) == set(M.PHYS_KEYS) and all(math.isfinite(v) for v in r.values())
    assert 0.5 < r["u_mag"] < 1.5


def lists(n=10):
    bl = [{"video": f"videos/e{i:02d}_s1000.mp4", "prompt_id": f"e{i:02d}", "seed": "1000"} for i in range(n)]
    return bl, [dict(r) for r in bl]


def test_pair_and_summary_direction_and_gate():
    bl, ll = lists()
    bv = {r["video"]: {"lpmc_trans": 0.10, "valid_frac": 0.5, "clip_temp": 0.9} for r in bl}
    lv = {r["video"]: {"lpmc_trans": 0.10 - 0.01 * (i + 1), "valid_frac": 0.5, "clip_temp": 0.9} for i, r in enumerate(ll)}
    lv[ll[0]["video"]]["valid_frac"] = 0.01                                        # 이 짝은 LPMC 계열에서 빠짐
    pairs = C.pair_rows(bl, ll, bv, lv)
    assert len(pairs) == 10
    s = C.summarize_metric(pairs, "lpmc_trans", -1, gate=True, min_valid=0.05)
    assert s["n"] == 9 and s["n_dropped_invalid"] == 1 and s["n_down"] == 9 and s["n_better"] == 9
    assert abs(s["sign_p"] - 2 / 512) < 1e-12                                     # 9:0 양쪽 부호 검정
    t = C.summarize_metric(pairs, "clip_temp", 1)
    assert t["n"] == 10 and t["n_up"] == t["n_down"] == 0 and math.isnan(t["sign_p"])
    u = C.summarize_metric(pairs, "lpmc_trans", 0)
    assert u["n_better"] is None and u["n"] == 10


def test_pair_rows_by_prompt_and_seed():
    bl, ll = lists(3)
    ll = ll[::-1] + [{"video": "videos/x.mp4", "prompt_id": "e99", "seed": "1000"}]
    pairs = C.pair_rows(bl, ll, {}, {})
    assert [p["prompt_id"] for p in pairs] == ["e00", "e01", "e02"]


def write_side(d, rows, jepa, met):
    os.makedirs(d / "jepa" , exist_ok=True); os.makedirs(d / "pgml_metrics", exist_ok=True)
    with open(d / "list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "prompt_id", "seed", "prompt"]); w.writeheader()
        for r in rows:
            w.writerow(dict(r, prompt="x"))
    for sub in ("jepa", "pgml_metrics"):                                           # 측정 조건 파일 (2026-11-17 부터 필수)
        json.dump({"cond": sub}, open(d / sub / "condition.json", "w"))
    with open(d / "jepa" / "scores.jsonl", "w") as f:
        for r, s in zip(rows, jepa):
            f.write(json.dumps({"id": r["video"], "score": s}) + "\n")
    with open(d / "pgml_metrics" / "metrics.jsonl", "w") as f:
        for r, m in zip(rows, met):
            f.write(json.dumps(dict(id=r["video"], prompt_id=r["prompt_id"], seed=1000, **m)) + "\n")


def test_compare_cli_outputs(tmp_path):
    bl, ll = lists()
    m = lambda x: {"lpmc_trans": x, "pgml_trans": x, "u_mag": 1.0, "valid_frac": 0.6, "clip_temp": 0.99, "clip_text": 0.2}
    write_side(tmp_path / "base", bl, [100.0] * 10, [m(0.05)] * 10)
    write_side(tmp_path / "lora", ll, [100.0 + i + 1 for i in range(10)], [m(0.05 + 0.001 * (i - 4.5)) for i in range(10)])
    p = subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b5_compare", "--base", tmp_path / "base", "--lora", tmp_path / "lora",
                        "--jepa_sub", "jepa", "--out_dir", tmp_path / "out"], env=dict(os.environ, PYTHONPATH=ROOT, MPLBACKEND="Agg"),
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    r = json.load(open(tmp_path / "out" / "b5_table.json"))
    assert r["n_pairs"] == 10 and r["sign_p_lt_0.05"] == ["JEPA-SCORE"]
    j = r["metrics"]["jepa_score"]
    assert j["n_up"] == 10 and abs(j["mean_diff"] - 5.5) < 1e-9 and j["n_better"] == 10
    assert r["metrics"]["lpmc_trans"]["n_up"] == 5 and r["metrics"]["lpmc_trans"]["n_down"] == 5
    assert r["pix_l1"]["n"] == 0                                                  # video 파일이 없으면 비움
    rows = list(csv.DictReader(open(tmp_path / "out" / "b5_table.csv")))
    assert [x["key"] for x in rows] == [k for k, *_ in C.METRICS]
    assert os.path.getsize(tmp_path / "out" / "b5_table.png") > 0 and len(list(csv.DictReader(open(tmp_path / "out" / "b5_pairs.csv")))) == 10


# ---- b5_arms (B5_DRAFT=1 의 여러 arm 표 + 움직임 보정)
from utils_local.physical_aware import b5_arms as A


def test_reg_intercept_recovers_effect_at_zero_motion():
    du = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    noise = [0.01, -0.02, 0.015, -0.01, 0.02, -0.015, 0.01, -0.01]
    dm = [0.3 + 0.1 * u + e for u, e in zip(du, noise)]
    a, b, p, n = A.reg_intercept(dm, du)
    assert n == 8 and abs(a - 0.3) < 0.02 and abs(b - 0.1) < 0.02 and p < 1e-4
    a0, _, p0, _ = A.reg_intercept([0.1 * u + e for u, e in zip(du, noise)], du)   # 움직임만으로 설명되면 절편 ≈ 0, p 큼
    assert abs(a0) < 0.02 and p0 > 0.05
    assert A.reg_intercept([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]) is None                # Δu 분산 0


def test_motion_adjust_methods():
    pairs = [{"base": {"m": 0.0, "u_mag": 1.0}, "lora": {"m": float(i), "u_mag": 1.0 + 0.1 * i}} for i in range(4)]
    s = A.motion_adjust(pairs, "m", min_reg_n=6)                                     # 짝이 적으면 subset
    assert s["method"] == "subset" and s["n"] == 2 and abs(s["effect"] - 0.5) < 1e-9
    r = A.motion_adjust(pairs, "m", min_reg_n=3)
    assert r["method"] == "regression" and abs(r["slope"] - 10.0) < 1e-9 and abs(r["effect"]) < 1e-9
    assert A.motion_adjust(pairs, "u_mag")["method"] == "none"


def test_arms_cli(tmp_path):
    bl, ll = lists()
    m = lambda x, u: {"lpmc_trans": x, "pgml_trans": x, "u_mag": u, "valid_frac": 0.6, "clip_temp": 0.99, "clip_text": 0.2}
    write_side(tmp_path / "base", bl, [100.0] * 10, [m(0.05, 2.0)] * 10)
    write_side(tmp_path / "rw", ll, [100.0 + i for i in range(10)], [m(0.05 - 0.002 * (i % 3), 2.0 - 0.1 * i) for i in range(10)])
    write_side(tmp_path / "dr", ll, [100.0 - 1 - i for i in range(10)], [m(0.05, 2.0)] * 10)
    p = subprocess.run([sys.executable, "-m", "utils_local.physical_aware.b5_arms", "--base", tmp_path / "base", "--arm", f"vjs_rw={tmp_path / 'rw'}",
                        "--arm", f"vjs_draft={tmp_path / 'dr'}", "--jepa_sub", "jepa", "--out_dir", tmp_path / "out"],
                       env=dict(os.environ, PYTHONPATH=ROOT, MPLBACKEND="Agg"), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    r = json.load(open(tmp_path / "out" / "b5_arms_table.json"))["arms"]
    assert set(r) == {"vjs_rw", "vjs_draft"} and r["vjs_draft"]["metrics"]["jepa_score"]["n_down"] == 10
    assert r["vjs_rw"]["metrics"]["lpmc_trans"]["adj"]["method"] == "regression"
    rows = list(csv.DictReader(open(tmp_path / "out" / "b5_arms_table.csv")))
    assert len(rows) == 2 * (len(C.METRICS) + 1)


# ---------------------------------------------------------------- 2026-11-17: EvalCrafter CLIP ViT-B/32 (phyeval/pgml)
import pytest

_EC = os.path.join(ROOT, M.DEFAULT_CLIP)


def test_default_clip_is_evalcrafter_vitb32_path():
    assert M.DEFAULT_CLIP == "ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32"
    assert M.resolve_clip("") == "" and M.resolve_clip("openai/x") == "openai/x"


@pytest.mark.skipif(not os.path.isfile(os.path.join(_EC, "pytorch_model.bin")), reason="EvalCrafter CLIP 가중치 없음")
def test_load_local_evalcrafter_clip_matches_bin():
    m, tok = M.load_clip(M.DEFAULT_CLIP, "cpu")
    assert m.config.vision_config.patch_size == 32 and m.config.projection_dim == 512 and type(tok).__name__ == "CLIPTokenizerFast"
    sd = torch.load(os.path.join(_EC, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    own = m.state_dict()
    assert set(own) <= set(sd)                                   # bin 에만 있는 것은 position_ids buffer 뿐
    assert all(k.endswith("position_ids") for k in set(sd) - set(own))
    assert all(torch.equal(own[k], sd[k]) for k in own)
    ids = tok("a ball rolls", return_tensors="pt", padding=True, truncation=True, max_length=77)["input_ids"]
    with torch.no_grad():
        f = m.get_text_features(ids)
    assert f.shape == (1, 512) and torch.isfinite(f).all()
    fp = M.clip_fingerprint(M.DEFAULT_CLIP)
    assert fp == M.clip_fingerprint(_EC) and not fp.startswith("unresolved")


def test_clip_inputs_follow_evalcrafter():
    import cv2, numpy as np
    from torchvision.transforms import Resize
    g = torch.Generator().manual_seed(0)
    u8 = torch.randint(0, 256, (3, 3, 40, 70), generator=g, dtype=torch.uint8)
    temp, text = M.clip_inputs(u8.float() / 255)
    assert temp.shape == text.shape == (3, 3, 224, 224) and temp.dtype == text.dtype == torch.float32
    assert torch.allclose(temp, Resize([224, 224])(u8.float()))                       # calculate_clip_temp_score
    ref = torch.from_numpy(np.stack([cv2.resize(f.permute(1, 2, 0).numpy().copy(), (224, 224)) for f in u8])).permute(0, 3, 1, 2).float()
    assert torch.equal(text, ref)                                                     # calculate_clip_score
    assert float(temp.max()) > 1.5                                                    # 0–255, 정규화 없음


def test_condition_changes_with_clip_model(tmp_path, monkeypatch):
    """예전 ViT-L/14 condition.json 이 있는 폴더에 새 기본 (EvalCrafter ViT-B/32) 로 돌리면 멈춤 (섞지 않음)."""
    gen = tmp_path / "gen"; gen.mkdir()
    (gen / "list.csv").write_text("video,prompt_id,seed,prompt\n")
    out = tmp_path / "pgml_metrics" / "metrics.jsonl"; out.parent.mkdir()
    old = {"max_frames": 17, "clip_model": "openai/clip-vit-large-patch14",
           "clip_input": "224x224 bilinear antialias, 0-255 float, no normalization (EvalCrafter)",
           "physics": "a2_physics: luma, lpmc_translation_loss / pgml_translation_loss defaults"}
    (out.parent / "condition.json").write_text(json.dumps(old))
    monkeypatch.setattr(M, "clip_fingerprint", lambda n: "fp:" + n)
    with pytest.raises(SystemExit) as e:
        M.main(["--gen_dir", str(gen), "--out", str(out), "--max_frames", "17", "--device", "cpu"])
    assert "clip_model" in str(e.value) and "clip_fp" in str(e.value)
    # 같은 옛 모델을 다시 줘도 clip_fp·clip_input 이 없던 옛 condition 이라 멈춤 (옛 줄은 다시 잼 / 따로 둠)
    with pytest.raises(SystemExit):
        M.main(["--gen_dir", str(gen), "--out", str(out), "--max_frames", "17", "--device", "cpu", "--clip_model", "openai/clip-vit-large-patch14"])
    # 새 폴더면 통과 (할 일 0)
    out2 = tmp_path / "pgml_new" / "metrics.jsonl"
    assert M.main(["--gen_dir", str(gen), "--out", str(out2), "--max_frames", "17", "--device", "cpu"]) == 0


def test_codex_r1_condition_guards(tmp_path, monkeypatch):
    gen = tmp_path / "gen"; gen.mkdir()
    (gen / "list.csv").write_text("video,prompt_id,seed,prompt\n")
    base = ["--gen_dir", str(gen), "--max_frames", "17", "--device", "cpu"]
    with pytest.raises(SystemExit):                                   # batch_size < 1
        M.main(base + ["--out", str(tmp_path / "a" / "m.jsonl"), "--batch_size", "0"])
    o = tmp_path / "b" / "m.jsonl"; o.parent.mkdir(); o.write_text('{"id": "x"}\n')
    with pytest.raises(SystemExit) as e:                              # 줄은 있는데 condition.json 없음
        M.main(base + ["--out", str(o)])
    assert "condition.json" in str(e.value)
    # 예전 실행이 CLIP 을 못 불러온 (clip_error, CLIP 값 없음) 폴더: 같은 clip_model 의 지문이 바뀐 것은 허용, CLIP 값이 있으면 멈춤
    o = tmp_path / "c" / "m.jsonl"; o.parent.mkdir(); o.write_text('{"id": "x", "lpmc_trans": 0.1}\n')
    cond = {"max_frames": 17, "clip_model": M.DEFAULT_CLIP, "clip_fp": "unresolved:x", "clip_input": M.CLIP_IMPL,
            "physics": "a2_physics: luma, lpmc_translation_loss / pgml_translation_loss defaults", "clip_error": "OSError: none"}
    (o.parent / "condition.json").write_text(json.dumps(cond))
    monkeypatch.setattr(M, "clip_fingerprint", lambda n: "new")
    assert M.main(base + ["--out", str(o)]) == 0
    o.write_text('{"id": "x", "lpmc_trans": 0.1, "clip_temp": 0.9}\n')
    with pytest.raises(SystemExit):
        M.main(base + ["--out", str(o)])


def test_clip_fingerprint_covers_tokenizer_and_full_weights(tmp_path):
    d = tmp_path / "m"; d.mkdir()
    (d / "config.json").write_text("{}"); (d / "vocab.json").write_text("{}")
    (d / "pytorch_model.bin").write_bytes(b"\0" * (3 << 20))
    f0 = M.clip_fingerprint(str(d))
    (d / "vocab.json").write_text('{"a": 1}'); f1 = M.clip_fingerprint(str(d))
    b = bytearray(b"\0" * (3 << 20)); b[(3 << 20) // 2] = 1; (d / "pytorch_model.bin").write_bytes(bytes(b))
    f2 = M.clip_fingerprint(str(d))
    assert len({f0, f1, f2}) == 3                                     # tokenizer·가중치 가운데 byte 가 바뀌어도 지문이 바뀜
