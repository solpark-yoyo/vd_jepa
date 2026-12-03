"""2026-11-17 Codex r1 (JR_train·JR_gen·JR_draft·B5) 수정 시험 (CPU, 합성 data, 가중치 없음)."""
import csv, json, math, os, subprocess, sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
ENV = dict(os.environ, PYTHONPATH=ROOT, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")


def run(mod, *args, ok=True):
    p = subprocess.run([sys.executable, "-m", mod, *map(str, args)], env=ENV, capture_output=True, text=True)
    if ok:
        assert p.returncode == 0, p.stderr
    return p


# ---------------------------------------------------------------- train.py
def test_batch_of_v2_covers_every_video_each_epoch():
    from utils_local.jepa_reward.train import batch_of, batch_of_v2
    for n, bs in ((5, 2), (4, 3), (7, 1), (2, 3)):
        seq = [i for s in range(n * 3) for i in batch_of_v2(n, s, bs, 0)]
        for e in range(3 * bs):                                                   # bs 개 epoch 씩: 각 epoch 에 모두 한 번
            if (e + 1) * n <= len(seq):
                assert sorted(seq[e * n:(e + 1) * n]) == list(range(n))
        assert seq == [i for s in range(n * 3) for i in batch_of_v2(n, s, bs, 0)]  # resume 뒤에도 같은 순서
    old = [i for s in range(5) for i in batch_of(5, s, 2, 0)]                       # 옛 판 (B9 가 씀) 은 그대로: epoch 마다 하나 빠짐
    assert len(set(old[:4])) == 4 and batch_of(1, 3, 2, 0) == [0, 0]


def test_check_finite_stops():
    from utils_local.jepa_reward.train import check_finite
    check_finite("t", 0, loss=1.0, g=0.0)
    with pytest.raises(SystemExit):
        check_finite("t", 3, loss=float("nan"))
    with pytest.raises(SystemExit):
        check_finite("t", 3, grad_norm=float("inf"))


def test_weighted_loss_v2_keeps_weight_at_batch_1_and_no_nan():
    w, per = torch.tensor([0.0]), torch.tensor([2.0])
    assert torch.isnan((w * per).sum() / w.sum())                                  # 옛 식: Σw = 0 이면 0/0
    assert float((w * per).mean()) == 0.0                                          # 새 식 (algo 2)
    w1 = torch.tensor([1.7])
    assert float((w1 * per).sum() / w1.sum()) == 2.0 and abs(float((w1 * per).mean()) - 3.4) < 1e-6   # batch 1: 옛 식은 가중치가 사라짐


def test_train_algo_flag_and_conf_keys():
    import utils_local.jepa_reward.train as T
    src = open(T.__file__).read()
    assert T.ALGO == 2 and "torch.manual_seed(a.seed)" in src and "(w * per).mean() if a.algo >= 2" in src


# ---------------------------------------------------------------- reward.py
def test_reward_stable_softmax_and_beta_check(tmp_path):
    from utils_local.jepa_reward.reward import softmax_n, weights
    big = softmax_n([1000.0, 0.0, -1000.0])                                        # z/beta = 1/0.001: 예전엔 OverflowError
    assert abs(sum(big) - 3) < 1e-9 and big[0] > 2.99
    edge = softmax_n([709.5, -709.5])                                              # n·exp(x) 가 넘침 (Codex r2)
    assert edge == [2.0, 0.0]
    xs = [0.3, -1.2, 0.9]                                                          # 넘치지 않으면 옛 식과 bit 까지 같음
    e = [math.exp(x) for x in xs]; s = sum(e)
    assert softmax_n(xs) == [len(xs) * x / s for x in e]
    rows = [{"prompt_id": "p", "reward": r} for r in (1.0, 2.0)]
    weights(rows, beta=0.001)
    assert all(math.isfinite(r["weight"]) for r in rows)
    for b in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(SystemExit):
            weights([{"prompt_id": "p", "reward": 1.0}], beta=b)


# ---------------------------------------------------------------- aux.py / draft.py (clamp 미분·반복 frame)
class _FakeVae:
    def __init__(self, vid):
        self.vid = vid

    def decode(self, z):
        return type("O", (), {"sample": self.vid})()


def test_jepa_grad_x0_algo1_vs_algo2(monkeypatch):
    """algo 1 = wan_decode_vjp 기본 (옛 판), algo 2 = clamp_grad=True·frame_repeat="sum" 으로 부름 (pixel 마스크 없이 gpix 그대로)."""
    from utils_local.jepa_reward import aux as AX
    seen = []
    monkeypatch.setattr(AX.JG, "preprocess_diff", lambda fr: fr * 1.0)
    monkeypatch.setattr(AX.JG, "rsvd_topk_grad", lambda vj, x, **k: (torch.ones(x.shape[0]), torch.ones_like(x), None))
    monkeypatch.setattr(AX.JG, "wan_decode_vjp", lambda vae, z, g, mean, std, idx, **kw: seen.append((g.clone(), list(idx), kw)) or z)
    vid = torch.tensor([-1.0, 0.0, 0.5]).view(1, 1, 3, 1, 1).expand(1, 3, 3, 1, 1).contiguous()
    z, idx = torch.zeros(1, 1, 1, 1, 1), [0, 1, 2, 2]
    AX.jepa_grad_x0(_FakeVae(vid), None, z, idx, 0.0, 1.0, 3, 2, 1, None, 1)
    AX.jepa_grad_x0(_FakeVae(vid), None, z, idx, 0.0, 1.0, 3, 2, 1, None, 2)
    (g1, i1, k1), (g2, i2, k2) = seen
    assert k1 == {} and k2 == {"clamp_grad": True, "frame_repeat": "sum"}
    assert i1 == i2 == [0, 1, 2, 2] and torch.equal(g1, g2)


def test_jepa_grad_x0_v2_matches_autograd_through_decode_clamp(monkeypatch):
    """실제 jepa_grad.wan_decode_vjp (clamp_grad·frame_repeat) 를 가짜 1-frame decoder 로: algo 2 의 ∂S/∂z = autograd (decode 안 clamp·반복 frame 포함)."""
    import types
    from utils_local.jepa_reward import aux as AX
    import diffusers.models.autoencoders.autoencoder_kl_wan as AKW
    monkeypatch.setattr(AKW, "unpatchify", lambda x, patch_size: x)
    lin = torch.tensor([3.0, 0.5, -4.0])                                            # 채널마다 decoder 출력 = lin·z (z 는 1 채널)

    class Dec:
        def __call__(self, x, feat_cache=None, feat_idx=None, first_chunk=False):
            return (x * lin.view(1, 3, 1, 1, 1))
    vae = types.SimpleNamespace(decoder=Dec(), post_quant_conv=lambda x: x, clear_cache=lambda: None, _feat_map=None, _conv_idx=[0],
                                config=types.SimpleNamespace(patch_size=None))
    vae.decode = lambda z: types.SimpleNamespace(sample=(z * lin.view(1, 3, 1, 1, 1)).clamp(-1, 1))
    z = torch.full((1, 1, 1, 2, 2), 0.5)
    g_pix = torch.randn(1, 2, 3, 2, 2)
    monkeypatch.setattr(AX.JG, "preprocess_diff", lambda fr: fr * 1.0)
    monkeypatch.setattr(AX.JG, "rsvd_topk_grad", lambda vj, x, **k: (torch.ones(1), g_pix.clone(), None))
    _, g, _ = AX.jepa_grad_x0(vae, None, z, [0, 0], 0.0, 1.0, 3, 2, 1, None, 2)
    zz = z.clone().requires_grad_(True)
    fr = (((zz * lin.view(1, 3, 1, 1, 1)).clamp(-1, 1)[:, :, [0, 0]] + 1) / 2).clamp(0, 1).permute(0, 2, 1, 3, 4)
    (ref,) = torch.autograd.grad((fr * g_pix).sum(), zz)
    assert torch.allclose(g, ref)                                                   # 채널 0·2 는 포화 → 0, 반복 frame 2 번 합


def test_draft_v2_frame_index_matches_measure_and_in_range():
    from utils_local.jepa_reward.aux import frame_index
    from utils_local.jepa_score.videos import clip_indices
    for n, T, st in ((17, 8, 2), (17, 16, 2), (9, 8, 2)):
        idx = frame_index(n, T, st)
        assert idx == clip_indices(n, 24.0, T, 4.0, st, "center")[0].tolist() and max(idx) < n
    assert max(range(0, 2 * 16, 2)) >= 17                                           # 옛 판 (0,2,…) 은 T=16 에서 17 frame 을 넘음


def test_aux_data_fp_ignores_clips_path():
    from utils_local.jepa_reward.aux import data_fp
    m = {"stems": ["a"], "T": 17, "H": 2, "W": 2, "model_id": "x", "prep": "p", "src": {"a": {"size": 1}}, "clips": "/x/y.csv"}
    assert data_fp(m) == data_fp(dict(m, clips="/other/y.csv")) != data_fp(dict(m, src={"a": {"size": 2}}))


def test_ckpt_fp_content_changes(tmp_path):
    from utils_local.jepa_reward import wan
    d = tmp_path / "m" / "transformer"; d.mkdir(parents=True)
    (d / "w.safetensors").write_bytes(b"a" * 100)
    f1 = wan.ckpt_fp(str(tmp_path / "m"), ["transformer"])
    (d / "w.safetensors").write_bytes(b"b" * 100)                                  # 같은 크기·다른 내용
    assert wan.ckpt_fp(str(tmp_path / "m"), ["transformer"]) != f1
    assert wan.ckpt_fp(str(tmp_path / "none")) == "missing"


# ---------------------------------------------------------------- gen.py
def test_read_prompts_rejects_dup_and_path_ids(tmp_path):
    from utils_local.jepa_reward.gen import read_prompts
    for ids in (["a", "a"], ["../x", "b"], ["/abs", "b"], ["a b", "c"]):
        p = tmp_path / "p.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "prompt"]); [w.writerow([i, "x"]) for i in ids]
        with pytest.raises(SystemExit):
            read_prompts(str(p))
    (tmp_path / "ok.txt").write_text("a\nb\n")
    assert [x[0] for x in read_prompts(str(tmp_path / "ok.txt"))] == ["p00", "p01"]


def _gen_dir(tmp_path):
    out = tmp_path / "g"
    for s in ("videos", "latents", "emb"):
        (out / s).mkdir(parents=True, exist_ok=True)
    (tmp_path / "p.txt").write_text("a ball falls\n")
    for k in (0, 1):
        (out / "videos" / f"p00_s{k}.mp4").write_bytes(b"x")
        torch.save(torch.zeros(2), out / "latents" / f"p00_s{k}.pt")
    torch.save(torch.zeros(2), out / "emb" / "p00.pt")
    return out


def test_gen_resume_checks_conf_and_list(tmp_path):
    out = _gen_dir(tmp_path)
    args = ("utils_local.jepa_reward.gen", "--ckpt", tmp_path / "nockpt", "--prompts", tmp_path / "p.txt", "--out", out, "--n_seeds", 2)
    run(*args)                                                                     # 모두 있음 → 건너뜀, gen_conf.json 기록
    conf = json.load(open(out / "gen_conf.json"))
    assert conf["nfe"] == 20 and conf["lora_sha"] is None
    run(*args)                                                                     # 같은 조건 → 그대로
    p = run(*args, "--nfe", 10, ok=False)                                          # 다른 조건 → 멈춤
    assert p.returncode != 0 and "생성 조건" in p.stderr
    (tmp_path / "p.txt").write_text("another prompt\n")                           # 같은 id 의 다른 prompt → 멈춤
    p = run(*args, ok=False)
    assert p.returncode != 0 and "다른 prompt" in p.stderr
    p = run(*args[:-2], "--n_seeds", 1, "--seed0", 5, ok=False)                     # seed 범위를 바꿔도 같은 prompt_id 의 다른 prompt → 멈춤
    assert p.returncode != 0 and "다른 prompt" in p.stderr
    p = run(*args, "--T", 16, ok=False)
    assert p.returncode != 0


def test_gen_emb_ok_detects_broken_file(tmp_path):
    from utils_local.jepa_reward.gen import emb_ok
    torch.save(torch.zeros(3), tmp_path / "a.pt")
    (tmp_path / "b.pt").write_bytes(b"\x80\x02cut")
    torch.save(torch.tensor([float("nan")]), tmp_path / "c.pt")
    assert emb_ok(str(tmp_path / "a.pt")) and not emb_ok(str(tmp_path / "b.pt")) and not emb_ok(str(tmp_path / "c.pt"))


# ---------------------------------------------------------------- report.py
def _lists(tmp, name="list.csv", prompt="x"):
    with open(tmp / name, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"])
        for i in range(10):
            w.writerow([f"videos/p{i:02d}_s0.mp4", f"p{i:02d}", 0, prompt])
    return tmp / name


def _scores(tmp, name, vals):
    with open(tmp / name, "w") as f:
        for i, v in enumerate(vals):
            f.write(json.dumps({"id": f"videos/p{i:02d}_s0.mp4", "score": v}) + "\n")
    return tmp / name


def test_report_missing_and_directional_verdict(tmp_path):
    from utils_local.jepa_reward.report import verdict
    lst = _lists(tmp_path)
    b = _scores(tmp_path, "b.jsonl", [0.0] * 10)
    a = _scores(tmp_path, "a.jsonl", [-1.0] * 9 + [100.0])                         # 평균 9.1 이지만 9 개가 내림
    run("utils_local.jepa_reward.report", "--list", lst, "--before", b, "--after", a, "--out_dir", tmp_path / "r")
    r = json.load(open(tmp_path / "r" / "before_after.json"))
    assert r["n_list"] == 10 and r["n_missing"] == 0
    assert verdict(r, "score", 1)[0] == "아니오"                                   # 예전 판정은 '예' (양쪽 p≈0.02)
    assert verdict(r, "score", -1)[0] == "아니오"                                  # sign −1: 개선 수는 많지만 평균이 반대
    a2 = _scores(tmp_path, "a2.jsonl", [-1.0] * 10)
    run("utils_local.jepa_reward.report", "--list", lst, "--before", b, "--after", a2, "--out_dir", tmp_path / "r2")
    r2 = json.load(open(tmp_path / "r2" / "before_after.json"))
    assert verdict(r2, "score", -1)[0] == "예" and verdict(r2, "score", 1)[0] == "아니오"   # sign −1: 내림이 개선
    a6 = _scores(tmp_path, "a6.jsonl", [1.0] * 6)                                   # 10 중 6 만 점수 → 판단 불가
    run("utils_local.jepa_reward.report", "--list", lst, "--before", b, "--after", a6, "--out_dir", tmp_path / "r6")
    r6 = json.load(open(tmp_path / "r6" / "before_after.json"))
    assert r6["n_missing"] == 4 and verdict(r6, "score", 1)[0] == "판단 불가"
    p = subprocess.run([sys.executable, "-c", "from utils_local.jepa_reward.report import verdict_cli; verdict_cli()",
                        tmp_path / "r6" / "before_after.json", "score", "1"], env=ENV, capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.split("\t")[0] == "판단 불가"


def test_report_pairing_and_prefix(tmp_path):
    lst = _lists(tmp_path)
    (tmp_path / "after").mkdir()
    lst2 = _lists(tmp_path / "after", prompt="other")
    b = _scores(tmp_path, "b.jsonl", [0.0] * 10)
    p = run("utils_local.jepa_reward.report", "--list", lst, "--before", b, "--after", b, "--after_list", lst2, "--out_dir", tmp_path / "r", ok=False)
    assert p.returncode != 0 and "다른 prompt" in p.stderr
    lst3 = _lists(tmp_path / "after", "list3.csv")
    json.dump({"nfe": 20, "lora_sha": None}, open(tmp_path / "gen_conf.json", "w"))
    json.dump({"nfe": 10, "lora_sha": "x"}, open(tmp_path / "after" / "gen_conf.json", "w"))
    p = run("utils_local.jepa_reward.report", "--list", lst, "--before", b, "--after", b, "--after_list", lst3, "--out_dir", tmp_path / "r", ok=False)
    assert p.returncode != 0 and "생성 조건" in p.stderr
    p = run("utils_local.jepa_reward.report", "--list", lst, "--before", b, "--after", b, "--prefix", "../x", "--out_dir", tmp_path / "r", ok=False)
    assert p.returncode != 0
    (tmp_path / "s").mkdir()
    with open(tmp_path / "s" / "list.csv", "w", newline="") as f:                    # after 에 video 하나가 빠짐 → 멈춤
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"]); w.writerow(["videos/p00_s0.mp4", "p00", 0, "x"])
    p = run("utils_local.jepa_reward.report", "--list", lst, "--before", b, "--after", b, "--after_list", tmp_path / "s" / "list.csv",
            "--out_dir", tmp_path / "r", ok=False)
    assert p.returncode != 0 and "집합" in p.stderr


def test_report_measure_condition_check(tmp_path):
    lst = _lists(tmp_path)
    for d, model in (("jb", "vjepa2-vitl"), ("ja", "vjepa2-vitg")):
        (tmp_path / d).mkdir()
        _scores(tmp_path / d, "scores.jsonl", [0.0] * 10)
        json.dump({"model": model, "T": 8, "transform": "none"}, open(tmp_path / d / "condition.json", "w"))
    p = run("utils_local.jepa_reward.report", "--list", lst, "--before", tmp_path / "jb" / "scores.jsonl", "--after", tmp_path / "ja" / "scores.jsonl",
            "--out_dir", tmp_path / "r", ok=False)
    assert p.returncode != 0 and "측정 조건" in p.stderr
    json.dump({"model": "vjepa2-vitl", "T": 8, "transform": "shuffle"}, open(tmp_path / "ja" / "condition.json", "w"))   # shuffle 판은 transform 만 다름 → 통과
    run("utils_local.jepa_reward.report", "--list", lst, "--before", tmp_path / "jb" / "scores.jsonl", "--after", tmp_path / "ja" / "scores.jsonl",
        "--out_dir", tmp_path / "r")


# ---------------------------------------------------------------- plot_loss.py
def test_spearman_ties_and_constant():
    from utils_local.jepa_reward.plot_loss import spearman
    assert spearman([1, 2, 3, 4], [5.0, 5.0, 5.0, 5.0]) is None                    # 상수 → None (예전엔 1.0)
    assert abs(spearman([1, 2, 3, 4], [1.0, 2.0, 3.0, 4.0]) - 1.0) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [1.0, 1.0, 2.0, 2.0]) - 0.894427191) < 1e-6  # 평균 순위 (scipy 와 같은 값)


def test_plot_loss_draft_uses_sign(tmp_path):
    from utils_local.jepa_reward.plot_loss import read
    d = tmp_path / "draft"; d.mkdir()
    with open(d / "train_log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step", "prompt_ids", "seeds", "S_k", "sigma", "grad_norm", "sec", "peak_vram_mib"])
        for s in range(1, 4):
            w.writerow([s, "p00", 0, f"{10 + s}", 0.2, 1, 1, 1])
    assert next(iter(read(str(d / "train_log.csv"))[2].values())) == [-11.0, -12.0, -13.0]
    json.dump({"sign": -1.0}, open(d / "train_conf.json", "w"))
    assert next(iter(read(str(d / "train_log.csv"))[2].values())) == [11.0, 12.0, 13.0]   # 실제 목적 −sign·S_k


# ---------------------------------------------------------------- B5 (b5_metrics · b5_compare · b5_arms)
def test_b5_metrics_repair_tail_and_row_done(tmp_path):
    from utils_local.physical_aware import b5_metrics as M
    p = tmp_path / "m.jsonl"
    p.write_text('{"id": "a", "x": 1}\n{"id": "b"')
    assert M.repair_tail(str(p)) == len('{"id": "b"') and p.read_text() == '{"id": "a", "x": 1}\n'
    assert M.repair_tail(str(p)) == 0
    need = M.PHYS_KEYS + M.CLIP_KEYS
    r = {"video": "v", "prompt_id": "e0", "seed": "1", "prompt": "x"}
    full = {k: 0.1 for k in need}
    src = {"video_fp": "f", "prompt_sha": "s"}
    assert M.row_done(dict(full, src=src), r, src, need)
    assert not M.row_done(dict(full, src=dict(src, video_fp="g")), r, src, need)    # 영상이 바뀜
    assert not M.row_done({k: 0.1 for k in M.PHYS_KEYS}, r, src, need)            # CLIP 이 빠진 줄 → 다시
    assert not M.row_done(dict(full, prompt_id="e0", seed=1), r, src, need)        # src 없는 옛 줄 → 다시 잼 (Codex r2)
    assert not M.row_done(dict(full, src=src, clip_temp=float("nan")), r, src, need)   # 유한하지 않은 값 → 다시
    assert not M.row_done(dict(full, src=src, clip_temp=None), r, src, need)


def test_b5_gate_rejects_nan_and_missing_valid_frac():
    from utils_local.physical_aware import b5_compare as C
    pairs = [{"base": {"lpmc_trans": 0.1, "valid_frac": v}, "lora": {"lpmc_trans": 0.2, "valid_frac": 0.5}} for v in (float("nan"), None, 0.5)]
    pairs.append({"base": {"lpmc_trans": 0.1}, "lora": {"lpmc_trans": 0.2, "valid_frac": 0.5}})
    s = C.summarize_metric(pairs, "lpmc_trans", -1, gate=True, min_valid=0.05)
    assert s["n"] == 1 and s["n_dropped_invalid"] == 3


def test_b5_pair_prompt_and_condition_checks(tmp_path):
    from utils_local.physical_aware import b5_compare as C
    bl = [{"video": "v0", "prompt_id": "e0", "seed": "1", "prompt": "a"}]
    with pytest.raises(SystemExit):
        C.pair_rows(bl, [dict(bl[0], prompt="b")], {}, {})
    for d, mf in (("b", 17), ("l", 9)):
        (tmp_path / d / "pm").mkdir(parents=True)
        json.dump({"max_frames": mf, "clip_error": d}, open(tmp_path / d / "pm" / "condition.json", "w"))
    with pytest.raises(SystemExit):
        C.check_conditions([str(tmp_path / "b"), str(tmp_path / "l")], ["pm"])
    json.dump({"max_frames": 17, "clip_error": "other"}, open(tmp_path / "l" / "pm" / "condition.json", "w"))
    C.check_conditions([str(tmp_path / "b"), str(tmp_path / "l")], ["pm"])           # clip_error 만 다르면 통과
    with pytest.raises(SystemExit):
        C.check_conditions([str(tmp_path / "b"), str(tmp_path / "l")], ["pm", "none"])   # 조건 파일이 없으면 멈춤
    json.dump({"nfe": 20, "lora_sha": None}, open(tmp_path / "b" / "gen_conf.json", "w"))
    json.dump({"nfe": 20, "lora_sha": "abc", "rank": 16}, open(tmp_path / "l" / "gen_conf.json", "w"))
    C.check_conditions([str(tmp_path / "b"), str(tmp_path / "l")], ["pm"])           # LoRA 만 다르면 통과
    json.dump({"nfe": 10, "lora_sha": "abc"}, open(tmp_path / "l" / "gen_conf.json", "w"))
    with pytest.raises(SystemExit):
        C.check_conditions([str(tmp_path / "b"), str(tmp_path / "l")], ["pm"])


def test_b5_arms_identical_du_is_unidentifiable_and_u_gate():
    from utils_local.physical_aware import b5_arms as A
    pairs = [{"base": {"m": 0.0, "u_mag": 1.0, "valid_frac": 0.5}, "lora": {"m": 1.0, "u_mag": 2.0, "valid_frac": 0.5}} for _ in range(8)]
    assert A.motion_adjust(pairs, "m", min_reg_n=6)["p"] is not None               # 옛 기본: subset 으로 내려가 p=0.0078
    s = A.motion_adjust(pairs, "m", min_reg_n=6, u_gate=True, strict=True)          # main 이 쓰는 값
    assert s["effect"] is None and s["p"] is None
    bad = [dict(p, lora=dict(p["lora"], valid_frac=0.0)) for p in pairs[:4]] + pairs[4:]
    for i, p in enumerate(bad):
        p["lora"] = dict(p["lora"], m=1.0 + i, u_mag=2.0 + 0.1 * i)
    assert A.motion_adjust(bad, "m", min_reg_n=3, u_gate=True, strict=True)["n"] == 4   # valid_frac 0 인 짝은 Δu 를 안 씀


def test_b5_read_video_drops_eof_filled(monkeypatch):
    from utils_local.physical_aware import b5_metrics as M
    from utils_local.jepa_score import videos
    monkeypatch.setattr(videos, "probe", lambda p: {"n_frames": 5})
    def rf(path, idx, info=None):
        info.update(frames=[0, 1, 2, 2, 2], eof_filled=2)
        return torch.full((5, 3, 2, 2), 255, dtype=torch.uint8)
    monkeypatch.setattr(videos, "read_frames", rf)
    assert M.read_video("x.mp4").shape[0] == 3
