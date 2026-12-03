"""B9 lora_train 시험 (CPU, 가중치 없이 작은 가짜 transformer; VideoMAEv2 가중치가 있으면 key 확인만)."""
import csv
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils_local.lora_train import losses as L
from utils_local.lora_train import train as TR
from utils_local.lora_train.losses import repa as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


# ---------------------------------------------------------------- TRD
def official_trd(align, align_target, margin):
    """VideoREPA lora_trainer.py (8d581dc) 의 token_relation_distillation 식 그대로 (align: B, F, HW, C)."""
    B, Fr = align.shape[:2]
    align = F.normalize(align, dim=-1); align_target = F.normalize(align_target, dim=-1)
    align_sim = torch.bmm(align.flatten(0, 1), align.flatten(1, 2).unsqueeze(1).expand(-1, Fr, -1, -1).flatten(0, 1).transpose(1, 2))
    align_target_sim = torch.bmm(align_target.flatten(0, 1),
                                 align_target.flatten(1, 2).unsqueeze(1).expand(-1, Fr, -1, -1).flatten(0, 1).transpose(1, 2))
    return nn.functional.relu((align_sim - align_target_sim).abs() - margin).mean()


def test_trd_matches_official_form():
    g = torch.Generator().manual_seed(0)
    s = torch.randn(2, 4, 6, 8, generator=g); t = torch.randn(2, 4, 6, 5, generator=g)
    for m in (0.0, 0.1, 0.5):
        assert torch.allclose(R.trd_loss(s.flatten(1, 2), t.flatten(1, 2), m), official_trd(s, t, m), atol=1e-6)


def test_trd_hand_computed():
    s = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])            # cos 행렬 [[1,0],[0,1]]
    t = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])            # cos 행렬 [[1,.7071],[.7071,1]]
    c = 2 ** -0.5
    want = (2 * max(c - 0.1, 0)) / 4                          # 대각 0, 비대각 |0 − c| − 0.1 두 개, 평균 4 칸
    assert abs(float(R.trd_loss(s, t, 0.1)) - want) < 1e-6
    assert float(R.trd_loss(s, s, 0.1)) == 0.0
    assert float(R.trd_loss(s, t, 1.0)) == 0.0               # margin 이 차이보다 크면 0


def test_head_and_teacher_token_counts_match():
    """Wan 256×448×17: latent (5, 16, 28) → token (5, 8, 14) → student 8·8·14 = 896 = teacher (16 frame, 128×224, ViT/16, tubelet 2)."""
    assert R.teacher_size(256, 448, 1) == (128, 224)
    assert R.teacher_size(704, 1280, 2) == (176, 320)
    with pytest.raises(ValueError):
        R.teacher_size(256, 448, 3)
    head = R.RepaHead(hidden=24, align_dim=16, projector_dim=32, ds=1)
    s = head(torch.randn(2, 5 * 8 * 14, 24), (5, 8, 14))
    te = R.VideoMAEv2B(dim=16, depth=1, heads=2)
    fr = R.teacher_frames(torch.rand(17, 3, 256, 448) * 255, 128, 224)
    t = te(fr[None])
    assert s.shape == (2, 896, 16) and t.shape == (1, 896, 16)
    head2 = R.RepaHead(hidden=24, align_dim=16, projector_dim=32, ds=2)          # ds 2: (25, 22, 40) → 48·11·20
    assert head2(torch.randn(1, 25 * 22 * 40, 24), (25, 22, 40)).shape == (1, 48 * 11 * 20, 16)


def test_pos_embed_identity_at_base_grid():
    te = R.VideoMAEv2B(dim=16, depth=1, heads=2)
    pe = te.pos_embed((8, 14, 14))
    assert torch.allclose(pe[0], R.sinusoid_table(8 * 14 * 14, 16), atol=1e-5)


def test_videomaev2_weights_load():
    p = os.path.join(ROOT, "ckpt/original_ckpt/baselines/videorepa/teacher/VideoMAEv2/vit_b_k710_dl_from_giant.pth")
    if not os.path.exists(p):
        pytest.skip("VideoMAEv2 teacher 가중치 없음")
    m = R.load_videomaev2(p)
    assert sum(x.numel() for x in m.parameters()) > 80e6


# ---------------------------------------------------------------- registry
def test_registry():
    assert set(L.REGISTRY) == {"base", "aprx_vjs_loss", "repa", "vjs_rw", "vjs_rw_contrastive", "vjs_draft", "vjs_dpo",
                               "pgml_loss", "pgml_trans_loss", "ours_trans_loss"}   # B14 (2026-11-17)
    assert L.get("aprx_vjs") is L.REGISTRY["aprx_vjs_loss"] and L.get("videorepa") is L.REGISTRY["repa"]
    with pytest.raises(KeyError):
        L.get("nope")
    a = TR.parser().parse_args(["--loss", "x", "--ckpt", "c", "--data", "d", "--out", "o"])
    assert (L.get("repa")(a).lambda_mode, L.get("repa")(a).lambda0) == ("fixed", 0.5)               # VideoREPA proj_coeff
    assert (L.get("aprx_vjs_loss")(a).lambda_mode, L.get("aprx_vjs_loss")(a).lambda0) == ("gradnorm", 0.1)   # B3c
    d = L.get("vjs_draft")(a)
    assert d.base_coef == 0.0 and d.lambda_mode == "fixed" and d.lambda0 == 1.0
    assert L.get("base")(a).aux_name is None


def test_make_batch_same_for_every_arm_and_matches_b3c():
    data = [{"latents": torch.randn(48, 2, 2, 2)} for _ in range(3)]
    for step in range(5):
        x = TR.make_batch(data, step, 2, 7, 5.0); y = TR.make_batch(data, step, 2, 7, 5.0)
        assert x["idx"] == y["idx"] and torch.equal(x["eps"], y["eps"]) and torch.equal(x["sig"], y["sig"])
        # jepa_reward.aux (B3c) 와 같은 순서: batch_of → Generator(seed·1000003+step) 로 randn(x0) 다음 rand(B)
        from utils_local.jepa_reward import wan
        from utils_local.jepa_reward.train import batch_of
        bi = batch_of(3, step, 2, 7); g = torch.Generator().manual_seed(7 * 1000003 + step)
        x0 = torch.stack([data[i]["latents"] for i in bi]).float()
        assert bi == x["idx"] and torch.equal(torch.randn(x0.shape, generator=g), x["eps"])
        assert torch.equal(wan.flow_sigma(torch.rand(2, generator=g), 5.0), x["sig"])


# ---------------------------------------------------------------- 가짜 transformer 로 학습 loop (CPU)
class _Attn(nn.Module):
    def __init__(self, d):
        super().__init__(); self.to_q = nn.Linear(d, d)


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__(); self.attn1 = _Attn(d)

    def forward(self, x):
        return x + torch.tanh(self.attn1.to_q(x))


class FakeWan(nn.Module):
    """latent [B, 48, F, H, W] → patch (1,2,2) token [B, F·H/2·W/2, 8] → block 2 개 → 되돌림. config·blocks 는 Wan 과 같은 이름."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(123)
        self.config = SimpleNamespace(num_attention_heads=2, attention_head_dim=4)
        self.inp = nn.Linear(48 * 4, 8); self.out = nn.Linear(8, 48 * 4)
        self.blocks = nn.ModuleList([_Block(8), _Block(8)])

    def enable_gradient_checkpointing(self):
        pass

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
        B, C, Fr, H, W = hidden_states.shape
        x = hidden_states.float().reshape(B, C, Fr, H // 2, 2, W // 2, 2).permute(0, 2, 3, 5, 1, 4, 6).reshape(B, Fr * (H // 2) * (W // 2), C * 4)
        x = self.inp(x) + timestep.float()[..., None] / 1000 + encoder_hidden_states.float().mean()
        for b in self.blocks:
            x = b(x)
        y = self.out(x).reshape(B, Fr, H // 2, W // 2, C, 2, 2).permute(0, 4, 1, 2, 5, 3, 6).reshape(B, C, Fr, H, W)
        return (y,)


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    from utils_local.jepa_reward import wan
    monkeypatch.setattr(wan, "load_transformer", lambda ckpt, dev: FakeWan())
    d = tmp_path / "data"; d.mkdir()
    stems = ["c0", "c1", "c2"]
    g = torch.Generator().manual_seed(0)
    for s in stems:
        torch.save({"latents": torch.randn(48, 5, 4, 4, generator=g), "prompt_embeds": torch.randn(3, 4, generator=g).bfloat16(),
                    "caption": s, "stem": s, "T": 17, "H": 64, "W": 64}, d / f"{s}.pt")
    json.dump({"stems": stems, "T": 17, "H": 64, "W": 64, "clips": "none.csv"}, open(d / "manifest.json", "w"))
    ck = tmp_path / "ckpt"; (ck / "scheduler").mkdir(parents=True)
    json.dump({"flow_shift": 5.0}, open(ck / "scheduler" / "scheduler_config.json", "w"))
    return tmp_path, str(d), str(ck)


def _run(ck, data, out, loss, *extra):
    return TR.main(["--loss", loss, "--ckpt", ck, "--data", data, "--out", out, "--steps", "4", "--batch_size", "2", "--seed", "3",
                    "--device", "cpu", *extra])


def _log(out):
    return list(csv.DictReader(open(os.path.join(out, "train_log.csv"))))


def test_train_resume_equals_uninterrupted(fake_data):
    tmp, data, ck = fake_data
    a, b = str(tmp / "full"), str(tmp / "cut")
    _run(ck, data, a, "base")
    _run(ck, data, b, "base", "--stop_after", "2")
    assert not os.path.exists(os.path.join(b, "lora.safetensors")) and len(_log(b)) == 2
    _run(ck, data, b, "base", "--stop_after", "2")                       # 같은 명령 → step 3 부터
    from safetensors.torch import load_file
    x, y = load_file(os.path.join(a, "lora.safetensors")), load_file(os.path.join(b, "lora.safetensors"))
    assert x.keys() == y.keys() and all(torch.allclose(x[k], y[k], atol=1e-6) for k in x)
    assert [r["step"] for r in _log(b)] == ["1", "2", "3", "4"]
    assert _run(ck, data, b, "base") == 0                                 # 끝난 것은 건너뜀
    with pytest.raises(SystemExit):
        _run(ck, data, b, "base", "--lr", "2e-4")                         # 설정이 다르면 섞지 않고 멈춤
    assert os.path.exists(os.path.join(a, "loss_curve.png"))


def test_arms_share_clip_order_noise_sigma(fake_data):
    tmp, data, ck = fake_data
    w = tmp / "w.csv"; w.write_text("stem,weight\nc0,2.0\nc1,0.5\n")
    feats = tmp / "teach"; feats.mkdir()
    for s in ("c0", "c1", "c2"):                                         # 64×64×17 → teacher token 8·2·2 = 32 (cache 를 미리 둠)
        torch.save(torch.randn(32, 16).half(), feats / f"{s}.pt")
    ta = TR.parser().parse_args(["--loss", "repa", "--ckpt", ck, "--data", data, "--out", "x"])      # cache 지문 (manifest) 도 미리
    tid = json.loads(json.dumps(TR.path_id(TR.teacher_ckpt(ta))))
    json.dump({s: R.teacher_fp("VideoMAEv2", tid, None, 17, 64, 64, 1) for s in ("c0", "c1", "c2")}, open(feats / "manifest.json", "w"))
    outs = {"base": [], "vjs_rw": ["--rw_weights", str(w)],
            "repa": ["--repa_layer", "1", "--repa_projector_dim", "8", "--teacher_cache", str(feats)]}
    logs = {}
    for loss, ex in outs.items():
        o = str(tmp / loss)
        assert _run(ck, data, o, loss, *ex) == 0
        logs[loss] = _log(o)
    for k in ("clips", "sigma"):
        assert [r[k] for r in logs["base"]] == [r[k] for r in logs["vjs_rw"]] == [r[k] for r in logs["repa"]]
    r = logs["repa"]
    assert r[0]["terms"] == "base trd" and all(float(x["aux"]) >= 0 for x in r) and float(r[0]["lambda"]) == 0.5
    assert abs(float(r[0]["total"]) - float(r[0]["base"]) - 0.5 * float(r[0]["aux"])) < 1e-5
    assert logs["base"][0]["terms"] == "base" and logs["base"][0]["aux"] == ""
    assert float(logs["base"][0]["base"]) == pytest.approx(float(r[0]["base"]), rel=1e-5)   # 같은 초기 LoRA·batch → 첫 step L_base 같음
    assert os.path.exists(tmp / "repa" / "extra.pt")
    from utils_local.jepa_reward.plot_loss import read
    kind, steps, ls, low = read(str(tmp / "repa" / "train_log.csv"))
    assert kind == "lora_train" and len(ls) == 3 and steps == [1, 2, 3, 4]


# ---------------------------------------------------------------- B9 표
def _arm(cond, arm, vals):
    import os as _os
    rec, ev = _os.path.join(cond, "record", arm), _os.path.join(cond, "eval", arm)
    _os.makedirs(_os.path.join(rec, "gen"), exist_ok=True); _os.makedirs(_os.path.join(rec, "vjs"), exist_ok=True); _os.makedirs(ev, exist_ok=True)
    with open(_os.path.join(rec, "gen", "list.csv"), "w") as f:
        f.write("video,prompt_id,seed,prompt\n" + "".join(f"videos/p{i}_s0.mp4,p{i},0,x\n" for i in range(len(vals))))
    with open(_os.path.join(rec, "vjs", "scores.jsonl"), "w") as f:
        f.write("".join(json.dumps({"id": f"videos/p{i}_s0.mp4", "score": v["vjs"]}) + "\n" for i, v in enumerate(vals)))
    with open(_os.path.join(ev, "metrics.jsonl"), "w") as f:
        f.write("".join(json.dumps({"id": f"videos/p{i}_s0.mp4", "u_mag": v["u"], "valid_frac": 1.0}) + "\n" for i, v in enumerate(vals)))
    for b, k in (("videophy", "pc"), ("videophy2", "pc2")):
        with open(_os.path.join(ev, f"{b}_per_video.csv"), "w") as f:
            f.write("video,caption,sa,pc\n" + "".join(f"p{i}_s0.mp4,x,{v['sa']},{v[k]}\n" for i, v in enumerate(vals)))


def test_b9_table(tmp_path):
    from utils_local.physical_aware import b9_table as T
    cond = str(tmp_path / "c")
    n = 8
    _arm(cond, "baseline", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.4, "pc2": 3} for _ in range(n)])
    _arm(cond, "base", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.4, "pc2": 3} for _ in range(n)])
    _arm(cond, "aprx_vjs_loss", [{"vjs": 1.0 + i, "u": 1.0 + 0.1 * i, "sa": 0.6, "pc": 0.6 + 0.01 * i, "pc2": 4} for i in range(n)])
    assert T.main(["--cond_dir", cond, "--arms", "baseline,base,aprx_vjs_loss"]) == 0
    r = json.load(open(os.path.join(cond, "eval", "B9_table.json")))
    assert r["arms"]["aprx_vjs_loss"]["videophy_PC"] == 1.0 and r["arms"]["base"]["videophy_PC"] == 0.0
    assert r["arms"]["aprx_vjs_loss"]["videophy2_PC_mean"] == 4
    c = [x for x in r["comparisons"] if x["arm"] == "aprx_vjs_loss" and x["ref"] == "base"][0]
    assert c["n_pairs"] == n and c["metrics"]["videophy_pc"]["n_up"] == n and c["metrics"]["videophy_pc"]["sign_p"] < 0.05
    assert c["metrics"]["videophy_pc"]["adj"]["method"] == "regression"
    assert {(x["arm"], x["ref"]) for x in r["comparisons"]} == {("base", "baseline"), ("aprx_vjs_loss", "baseline"), ("aprx_vjs_loss", "base")}
    assert os.path.exists(os.path.join(cond, "eval", "B9_table.csv")) and os.path.exists(os.path.join(cond, "eval", "B9_pairs.csv"))


# ---------------------------------------------------------------- 2026-11-17 Codex 리뷰 수정
def test_aprx_clamp_mask_matches_autograd():
    from utils_local.lora_train.losses.aprx_vjs import clamp_frames
    vid = torch.tensor([-1.5, -0.2, 0.3, 1.0, 1.7]).view(1, 1, 5, 1, 1).expand(1, 3, 5, 1, 1).contiguous().requires_grad_(True)
    fr, m = clamp_frames(vid.detach(), list(range(5)))
    ref = ((vid[:, :, list(range(5))] + 1) / 2).clamp(0, 1).permute(0, 2, 1, 3, 4)
    g = torch.ones_like(ref)
    (gv,) = torch.autograd.grad((ref * g).sum(), vid)
    assert torch.equal(fr, ref.detach())
    assert torch.equal(m[0, :, 0, 0, 0], torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]))       # 포화 pixel 은 0
    assert torch.allclose((g * m * 0.5).permute(0, 2, 1, 3, 4), gv)                      # 마스크 × 0.5 = clamp 를 거친 진짜 미분


def test_vjs_rw_conf_roundtrip_weights_and_validation(fake_data):
    tmp, data, ck = fake_data
    w = tmp / "w.csv"; w.write_text("stem,weight\nc0,3.0\nc1,0.0\n")         # c2 = 1, 평균 4/3
    o = str(tmp / "rw")
    _run(ck, data, o, "vjs_rw", "--rw_weights", str(w))
    assert _run(ck, data, o, "vjs_rw", "--rw_weights", str(w)) == 0           # JSON 왕복 뒤에도 같은 conf → 끝난 것으로 건너뜀
    ob = str(tmp / "b1"); orw = str(tmp / "rw1")
    TR.main(["--loss", "base", "--ckpt", ck, "--data", data, "--out", ob, "--steps", "3", "--batch_size", "1", "--seed", "3", "--device", "cpu"])
    TR.main(["--loss", "vjs_rw", "--ckpt", ck, "--data", data, "--out", orw, "--steps", "3", "--batch_size", "1", "--seed", "3", "--device", "cpu",
             "--rw_weights", str(w)])
    lb, lr = _log(ob), _log(orw)
    wt = {"c0": 3.0 / (4 / 3), "c1": 0.0, "c2": 1.0 / (4 / 3)}
    assert float(lr[0]["base"]) == pytest.approx(wt[lr[0]["clips"]] * float(lb[0]["base"]), rel=1e-4)   # batch 1 에서도 가중치가 남음
    for bad in ("c0,nan\n", "c0,-1\n", "c0,0\nc1,0\nc2,0\n"):
        w.write_text("stem,weight\n" + bad)
        with pytest.raises(SystemExit):
            _run(ck, data, str(tmp / "bad"), "vjs_rw", "--rw_weights", str(w))


def test_done_needs_weights_and_ident_change_stops(fake_data):
    tmp, data, ck = fake_data
    o = str(tmp / "d")
    _run(ck, data, o, "base")
    os.rename(os.path.join(o, "lora.safetensors"), os.path.join(o, "lora.moved"))
    assert _run(ck, data, o, "base") == 0 and os.path.exists(os.path.join(o, "lora.safetensors"))   # .json 만으로 끝난 것이 아님 → resume.pt 에서 다시 저장
    conf = json.load(open(os.path.join(o, "lora.safetensors.json")))["conf"]
    assert conf["ident"]["ckpt"]["path"] == os.path.abspath(ck) and "hash" in conf["ident"]["data"]
    p = os.path.join(data, "c1.pt"); d = torch.load(p); d["latents"] = d["latents"] + 1; torch.save(d, p)   # latent 내용이 바뀜 (같은 이름; ident 는 내용 sha256)
    with pytest.raises(SystemExit):
        _run(ck, data, o, "base")
    old = dict(conf); old.pop("ident")
    assert "옛 형식" in TR.conf_diff(old, conf)


def test_b9_verdict_definition_missing_and_umag_gate(tmp_path):
    from utils_local.physical_aware import b9_table as T
    n = 8
    # PC 원점수 0.1 → 0.2 (≥0.5 비율은 그대로 0): 판정은 원점수 정의로 일관 (요약에 원점수 평균·비율 둘 다)
    cond = str(tmp_path / "a")
    _arm(cond, "base", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.1, "pc2": 3} for _ in range(n)])
    _arm(cond, "aprx_vjs_loss", [{"vjs": 0.0, "u": 1.0 + 0.01 * i, "sa": 0.6, "pc": 0.2 + 0.001 * i, "pc2": 3} for i in range(n)])
    assert T.main(["--cond_dir", cond, "--arms", "base,aprx_vjs_loss", "--verdict_ref", "base"]) == 0
    r = json.load(open(os.path.join(cond, "eval", "B9_table.json")))
    assert "원점수" in r["definition"] and r["arms"]["aprx_vjs_loss"]["videophy_PC"] == 0.0
    assert r["arms"]["aprx_vjs_loss"]["videophy_PC_raw_mean"] == pytest.approx(0.2035)
    assert r["verdict"]["verdict"] == "예" and r["verdict"]["n_pc"] == n
    # SA 결측 → 판단 불가 (0 으로 두지 않음)
    cond = str(tmp_path / "b")
    _arm(cond, "base", [{"vjs": 0.0, "u": 1.0, "sa": "", "pc": 0.1, "pc2": 3} for _ in range(n)])
    _arm(cond, "aprx_vjs_loss", [{"vjs": 0.0, "u": 1.0 + 0.01 * i, "sa": "", "pc": 0.2 + 0.001 * i, "pc2": 3} for i in range(n)])
    T.main(["--cond_dir", cond, "--arms", "base,aprx_vjs_loss", "--verdict_ref", "base"])
    r = json.load(open(os.path.join(cond, "eval", "B9_table.json")))
    assert r["verdict"]["verdict"] == "판단 불가" and "SA" in r["verdict"]["reason"]
    # u_mag valid_frac 0 → PC 보정에 안 씀 → 보정 불가 → 판단 불가
    cond = str(tmp_path / "c")
    _arm(cond, "base", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.1, "pc2": 3} for _ in range(n)])
    _arm(cond, "aprx_vjs_loss", [{"vjs": 0.0, "u": 1.0 + 0.01 * i, "sa": 0.6, "pc": 0.2 + 0.001 * i, "pc2": 3} for i in range(n)])
    mp = os.path.join(cond, "eval", "aprx_vjs_loss", "metrics.jsonl")
    open(mp, "w").write("".join(json.dumps({"id": f"videos/p{i}_s0.mp4", "u_mag": 1.0, "valid_frac": 0.0}) + "\n" for i in range(n)))
    T.main(["--cond_dir", cond, "--arms", "base,aprx_vjs_loss", "--verdict_ref", "base"])
    r = json.load(open(os.path.join(cond, "eval", "B9_table.json")))
    c = [x for x in r["comparisons"] if x["arm"] == "aprx_vjs_loss" and x["ref"] == "base"][0]
    assert c["metrics"]["videophy_pc"]["n"] == n and c["metrics"]["videophy_pc"]["adj"]["n"] == 0
    assert r["verdict"]["verdict"] == "판단 불가"


def test_aux_data_cache_manifest(tmp_path, monkeypatch, capsys):
    """학습 latent cache: manifest 의 model_id·prep·src (원 clip 지문) 가 같을 때만 건너뜀; 옛 manifest·바뀐 clip 은 다시 계산 대상."""
    from utils_local.jepa_reward import aux_data as AD
    ck = tmp_path / "ck"; (ck / "vae").mkdir(parents=True); (ck / "vae" / "w.bin").write_bytes(b"1234")
    (tmp_path / "c0.mp4").write_bytes(b"v")
    clips = tmp_path / "clips.csv"; clips.write_text("path,caption\nc0.mp4,cap\n")
    out = tmp_path / "out"; out.mkdir()
    torch.save({"latents": torch.zeros(1), "T": 17, "H": 64, "W": 64, "caption": "cap"}, out / "c0.pt")
    args = ["--ckpt", str(ck), "--clips", str(clips), "--root", str(tmp_path), "--out", str(out), "--H", "64", "--W", "64", "--T", "17"]
    json.dump({"stems": ["c0"], "T": 17, "H": 64, "W": 64, "clips": str(clips)}, open(out / "manifest.json", "w"))   # 옛 manifest
    with pytest.raises(BaseException):                      # 다시 계산하려고 GPU 단계로 감 (CPU 시험에서는 실패)
        AD.main(args)
    assert "0 done, 1 to do" in capsys.readouterr().out
    json.dump({"stems": ["c0"], "T": 17, "H": 64, "W": 64, "clips": str(clips), "model_id": AD.model_id(str(ck)), "prep": AD.PREP,
               "src": {"c0": AD.clip_fp(str(tmp_path), {"path": "c0.mp4", "caption": "cap"})}}, open(out / "manifest.json", "w"))
    assert AD.main(args) == 0 and "1 done, 0 to do" in capsys.readouterr().out
    assert json.load(open(out / "manifest.json"))["src"]["c0"]["path"] == "c0.mp4"
    (tmp_path / "c0.mp4").write_bytes(b"vv")                # 같은 이름의 clip 이 바뀜
    with pytest.raises(BaseException):
        AD.main(args)
    assert "0 done, 1 to do" in capsys.readouterr().out


# ---------------------------------------------------------------- 2026-11-17 Codex r2 (B9)
def test_b9_verdict_on_joint_pc_sa_pairs(tmp_path):
    """PC 유효 6 짝·SA 유효 6 짝이지만 둘 다 유효한 짝은 0 → 판단 불가 (각각 세면 '예' 가 나오던 것)."""
    from utils_local.physical_aware import b9_table as T
    n = 12
    cond = str(tmp_path / "c")
    base = [{"vjs": 0.0, "u": 1.0, "sa": 0.6 if i >= 6 else "", "pc": 0.1 if i < 6 else "", "pc2": 3} for i in range(n)]
    arm = [{"vjs": 0.0, "u": 1.0 + 0.01 * i, "sa": 0.6 if i >= 6 else "", "pc": 0.2 + 0.001 * i if i < 6 else "", "pc2": 3} for i in range(n)]
    _arm(cond, "base", base); _arm(cond, "aprx_vjs_loss", arm)
    T.main(["--cond_dir", cond, "--arms", "base,aprx_vjs_loss", "--verdict_ref", "base"])
    v = json.load(open(os.path.join(cond, "eval", "B9_table.json")))["verdict"]
    assert v["n_pc"] == 6 and v["n_sa"] == 6 and v["n_joint"] == 0 and v["verdict"] == "판단 불가"


def test_b9_verdict_unidentifiable_motion_adjust(tmp_path):
    """Δu_mag 가 모두 같으면 (회귀 식별 불가) 보정 효과 없음 → 판단 불가 (전체 평균을 보정 효과로 쓰지 않음)."""
    from utils_local.physical_aware import b9_table as T
    n = 8
    cond = str(tmp_path / "c")
    _arm(cond, "base", [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.1, "pc2": 3} for _ in range(n)])
    _arm(cond, "aprx_vjs_loss", [{"vjs": 0.0, "u": 6.0, "sa": 0.6, "pc": 0.2 + 0.001 * i, "pc2": 3} for i in range(n)])
    T.main(["--cond_dir", cond, "--arms", "base,aprx_vjs_loss", "--verdict_ref", "base"])
    v = json.load(open(os.path.join(cond, "eval", "B9_table.json")))["verdict"]
    assert v["pc_adj_effect"] is None and v["pc_adj_method"] == "regression_unidentifiable" and v["verdict"] == "판단 불가"
    T.main(["--cond_dir", cond, "--arms", "base,aprx_vjs_loss", "--verdict_ref", "base", "--min_reg_n", "20"])      # subset 쪽도 식별 불가 → None
    v = json.load(open(os.path.join(cond, "eval", "B9_table.json")))["verdict"]
    assert v["pc_adj_method"] == "subset_unidentifiable" and v["verdict"] == "판단 불가"


def test_motion_adjust_strict_and_valid_frac():
    from utils_local.physical_aware import b5_arms as A
    const = [{"base": {"m": 0.0, "u_mag": 1.0}, "lora": {"m": 1.0 + i, "u_mag": 6.0}} for i in range(8)]
    old = A.motion_adjust(const, "m", min_reg_n=6)                                   # B5 기본: 예전 동작 (subset ≤ 중앙값 = 전체 평균)
    assert old["method"] == "subset" and old["n"] == 8 and old["effect"] == pytest.approx(4.5)
    assert A.motion_adjust(const, "m", min_reg_n=6, strict=True)["effect"] is None
    assert A.motion_adjust(const, "m", min_reg_n=20, strict=True)["effect"] is None
    ok = [{"base": {"m": 0.0, "u_mag": 1.0, "valid_frac": 0.5}, "lora": {"m": float(i), "u_mag": 1.0 + 0.1 * i, "valid_frac": 0.5}} for i in range(8)]
    assert A.motion_adjust(ok, "m", gate=True, min_reg_n=6)["n"] == 8
    for bad in (float("nan"), None):
        pairs = [dict(p, lora=dict(p["lora"], valid_frac=bad)) if i < 3 else p for i, p in enumerate(ok)]
        assert A.motion_adjust(pairs, "m", gate=True, min_reg_n=3)["n"] == 5          # NaN·None = 무효 (예외 없음)
    missing = [dict(p, base={k: v for k, v in p["base"].items() if k != "valid_frac"}) if i < 2 else p for i, p in enumerate(ok)]
    assert A.motion_adjust(missing, "m", gate=True, min_reg_n=3)["n"] == 6           # 누락 = 무효
    assert A.motion_adjust(missing, "m", gate=False, min_reg_n=6)["n"] == 8          # gate 없으면 안 봄 (B5 기본 그대로)


def test_t_two_sided_without_scipy(monkeypatch):
    import math
    import sys
    from utils_local.physical_aware import b5_arms as A
    assert A.t_two_sided(2.0, 4) == pytest.approx(0.116, abs=1e-3)
    monkeypatch.setitem(sys.modules, "scipy.stats", None)                          # scipy 없음 → 정규 근사 대신 NaN
    assert math.isnan(A.t_two_sided(2.0, 4))


def test_aprx_merge_repeated_frames_matches_autograd():
    from utils_local.lora_train.losses.aprx_vjs import merge_repeated
    torch.manual_seed(0)
    src = torch.randn(2, 5, 3, 2, 2, requires_grad=True)                            # 원본 frame 5 개
    idx = [0, 2, 2, 4, 4, 4]                                                        # 반복 (짧은 영상의 frame_index)
    g = torch.randn(2, len(idx), 3, 2, 2)
    (ref,) = torch.autograd.grad((src[:, idx] * g).sum(), src)
    gu, iu = merge_repeated(g, idx)
    assert iu == [0, 2, 4]
    got = torch.zeros_like(src)
    got[:, iu] = gu
    assert torch.allclose(got, ref)
    gu2, iu2 = merge_repeated(g[:, :3], [0, 2, 3])                                   # 반복 없으면 그대로
    assert iu2 == [0, 2, 3] and torch.equal(gu2, g[:, :3])


def test_vjepa2_rope_real_patch_grid():
    from utils_local.jepa_score import vjepa2_torch as V
    cfg = V.make_config(crop_size=32, patch_size=16, hidden_size=48, num_attention_heads=2, num_hidden_layers=1)
    m = V.VJEPA2(cfg).eval()
    att = m.encoder.layer[0].attention
    x = torch.zeros(1, 2 * 2 * 4, 48)                                                # 2 frame token × (2 행 × 4 열)
    V.set_grid(m, 32, 64)
    f, h, w = att.get_position_ids(x)
    assert f.tolist() == [0] * 8 + [1] * 8 and h.tolist()[:8] == [0, 0, 0, 0, 1, 1, 1, 1] and w.tolist()[:8] == [0, 1, 2, 3] * 2
    V.set_grid(m, None, None)                                                        # 기본 = 공식 정사각 격자 (점수 code 그대로)
    f0, h0, w0 = att.get_position_ids(torch.zeros(1, 8, 48))
    assert f0.tolist() == [0] * 4 + [1] * 4 and w0.tolist() == [0, 1] * 4
    V.set_grid(m, 32, 32)
    f1, h1, w1 = att.get_position_ids(torch.zeros(1, 8, 48))
    assert (f1.tolist(), h1.tolist(), w1.tolist()) == (f0.tolist(), h0.tolist(), w0.tolist())   # 정사각 입력은 같음
    with pytest.raises(ValueError):
        V.set_grid(m, 30, 64)
    # teacher cache 지문: vjepa2 는 rope 판이 들어감 (옛 정사각 cache 는 다시 계산), VideoMAEv2 는 그대로
    assert R.teacher_fp("vjepa2", "x", None, 17, 256, 448, 1)["rope"] == "patch_grid_hw v1"
    assert "rope" not in R.teacher_fp("VideoMAEv2", "x", None, 17, 256, 448, 1)


def test_aux_data_duplicate_stems_refused(tmp_path):
    from utils_local.jepa_reward import aux_data as AD
    assert AD.dup_stems(["a/c0.mp4", "b/c0.mp4", "c1.mp4"]) == [("c0", ["a/c0.mp4", "b/c0.mp4"])]
    clips = tmp_path / "clips.csv"; clips.write_text("path,caption\na/c0.mp4,x\nb/c0.mp4,y\n")
    ck = tmp_path / "ck"; ck.mkdir()
    with pytest.raises(SystemExit, match="같은 stem"):
        AD.main(["--ckpt", str(ck), "--clips", str(clips), "--root", str(tmp_path), "--out", str(tmp_path / "out")])
    assert not list((tmp_path / "out").glob("*.pt"))
