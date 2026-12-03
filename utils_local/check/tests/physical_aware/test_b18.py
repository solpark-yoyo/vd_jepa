"""B18 (vjs_infonce · vjs_infonce_temporal) CPU 시험: InfoNCE (K=1 = 보통 InfoNCE, multi-positive 식), gradient 방향 (positive cos ↑, negative cos ↓),
partner 고르기 (자기 먼저·batch·bank), x̂0 = Wan 식, anchor 별 누적 gradient = 전체 autograd (가짜 VAE·V-JEPA), 학습기 (stratified batch,
negative 는 FM 대상 아님, gradnorm λ, resume, conf 지킴), split (VJS·temporal) · 표 · probe."""
import csv
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from utils_local.jepa_reward import wan
from utils_local.lora_train import backbone as BB
from utils_local.lora_train.losses import vjs_infonce as C
from utils_local.lora_train.losses.aprx_vjs import clamp_frames
from utils_local.lora_train.losses.vjs_dpo import lora_modules
from utils_local.physical_aware import b18_report as RP
from utils_local.physical_aware import b18_train as TR
from utils_local.check.tests.physical_aware.test_b12 import FakeWan


# ---------------------------------------------------------------- InfoNCE 식
def test_k1_equals_standard_infonce_and_multipos():
    g = torch.Generator().manual_seed(0)
    z = F.normalize(torch.randn(6, generator=g), dim=0)
    zp = F.normalize(torch.randn(3, 6, generator=g), dim=-1); zn = F.normalize(torch.randn(2, 6, generator=g), dim=-1)
    lo, st = C.infonce(z, zp[:1], zn, 0.1)
    ce = F.cross_entropy((torch.cat([zp[:1], zn]) @ z / 0.1)[None], torch.tensor([0]))      # 보통 InfoNCE = target 0 의 cross-entropy
    assert torch.allclose(lo, ce, atol=1e-6) and abs(st["cos_self"] - float(zp[0] @ z)) < 1e-6
    lo3, _ = C.infonce(z, zp, zn, 0.1)                                                       # multi-positive: −(1/K) Σ log(e_j / (Σ_pos + Σ_neg))
    e = torch.exp(torch.cat([zp, zn]) @ z / 0.1)
    assert torch.allclose(lo3, -torch.log(e[:3] / e.sum()).mean(), atol=1e-5)
    lo0, st0 = C.infonce(z, zp[:1], zn[:0], 0.1)                                             # negative 없음 → K=1 이면 0
    assert abs(float(lo0)) < 1e-6 and math.isnan(st0["cos_neg"])


def test_gradient_raises_pos_lowers_neg():
    g = torch.Generator().manual_seed(1)
    zp = F.normalize(torch.randn(3, 6, generator=g), dim=-1); zn = F.normalize(torch.randn(2, 6, generator=g), dim=-1)
    for K in (1, 3):                                            # logit 수준: ∂L/∂cos_pos < 0 (내리막 = ↑), ∂L/∂cos_neg > 0 (내리막 = ↓)
        cp = (torch.rand(K, generator=g) * 2 - 1).requires_grad_(True); cn = (torch.rand(2, generator=g) * 2 - 1).requires_grad_(True)
        sp, sn = cp / 0.1, cn / 0.1
        lo = -(sp - torch.logsumexp(torch.cat([sp, sn]), 0)).mean()
        gp, gn = torch.autograd.grad(lo, [cp, cn])
        assert float(gp.sum()) < 0 and bool((gn > 0).all())
    dP, dN = [], []
    for _ in range(200):                                        # feature 수준 (정규화 전 u 에서 한 걸음, z = normalize(u)): 평균 cos_pos ↑, cos_neg ↓
        u = torch.randn(6, generator=g).requires_grad_(True)
        z = F.normalize(u, dim=0)
        lo, _ = C.infonce(z, zp[:1], zn, 0.1)
        gu = torch.autograd.grad(lo, u)[0]
        z1 = F.normalize(u.detach() - 1e-3 * gu, dim=0)
        dP.append(float(zp[0] @ z1 - zp[0] @ z.detach())); dN.append(float((zn @ z1 - zn @ z.detach()).mean()))
    assert sum(dP) / len(dP) > 0 and sum(x >= -1e-6 for x in dP) >= 0.95 * len(dP)   # K=1: 자기 positive 쪽 cos 오름 (거의 늘)
    assert sum(dN) / len(dN) < 0
    with pytest.raises(SystemExit):
        C.VjsInfoNCELoss(SimpleNamespace(tau=0.0))
    with pytest.raises(SystemExit):
        C.VjsInfoNCELoss(SimpleNamespace(n_pos=0))
    L = C.VjsInfoNCELoss(SimpleNamespace())
    assert L.tau == 0.1 and L.K == 1 and L.lambda_mode == "gradnorm" and L.lambda0 == 0.1 and abs(L.lam(2.0, 4.0) - 0.05) < 1e-12


def test_pick_partners():
    assert C.pick_partners(1, [5, 2, 9], [0, 1, 2, 3], 1) == ([2], 0)
    assert C.pick_partners(1, [5, 2, 9], [0, 1, 2, 3], 3) == ([2, 5, 9], 0)
    assert C.pick_partners(0, [5, 2], [2, 7, 5, 1], 4) == ([5, 2, 7, 1], 2)                 # batch 로 모자라면 bank (겹치지 않게)
    assert C.pick_partners(0, [0], [0, 1], 5) == ([0, 1], 1)                                 # 전역 positive 가 모자라면 있는 만큼


# ---------------------------------------------------------------- 가짜 VAE · V-JEPA
class FakeVJ:
    def __init__(self):
        g = torch.Generator().manual_seed(7); self.W = torch.randn(3, 6, generator=g)

    def get_vision_features(self, x):
        B, T = x.shape[:2]
        p = F.adaptive_avg_pool2d(x.reshape(B * T, 3, x.shape[-2], x.shape[-1]), 4)
        tok = p.reshape(B, T, 3, 16).permute(0, 1, 3, 2).reshape(B, T * 16, 3)
        return torch.tanh(tok @ self.W)


_DW = torch.randn(3, 48, generator=torch.Generator().manual_seed(11)) * 0.05


def fake_decode(z):
    """정규화 latent [B, 48, F, 4, 4] → [-1, 1] video [B, 3, 4(F−1)+1, 8, 8] (Wan 의 frame ↔ latent frame 대응)."""
    n = (z.shape[2] - 1) * 4 + 1
    lf = [0 if t == 0 else 1 + (t - 1) // 4 for t in range(n)]
    x = torch.einsum("oc,bcfhw->bofhw", _DW, z[:, :, lf])
    return torch.tanh(x.repeat_interleave(2, -1).repeat_interleave(2, -2))


def fake_vjp(z, gu, iu):
    zz = z.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        fr = ((fake_decode(zz)[:, :, iu] + 1) / 2).permute(0, 2, 1, 3, 4)
        return torch.autograd.grad((fr * gu).sum(), zz)[0]


def _fake_load(self, dev):
    self.vae, self.vj = "fake", FakeVJ()
    self.decode = fake_decode
    self.decode_vjp = fake_vjp


def test_x0hat_and_per_anchor_grads_equal_joint_autograd(monkeypatch):
    monkeypatch.setattr(C.VjsInfoNCELoss, "load", _fake_load)
    bk = BB.WanBackend(SimpleNamespace(ckpt="", shift=5.0, lora_alpha=None))
    g = torch.Generator().manual_seed(2)
    x0 = torch.randn(3, 48, 2, 4, 4, generator=g); eps = torch.randn(3, 48, 2, 4, 4, generator=g)
    b = bk.prepare({"x0": x0, "eps": eps, "sig": torch.tensor([0.7, 0.3, 0.5])}, torch.device("cpu"))
    assert torch.allclose(bk.x0hat(b, eps - x0), x0, atol=1e-5)                          # v* = ε − x0 → x̂0 = x0 (Wan 규약 x̂0 = x_t − σv)
    assert torch.allclose(bk.x0hat(b, torch.zeros_like(x0)), b["xt"])
    torch.manual_seed(0)
    tr = FakeWan(); wan.inject(tr, 4)
    for m in lora_modules(tr):
        torch.nn.init.normal_(m.up.weight, std=0.05)
    params = [p for p in tr.parameters() if p.requires_grad]
    L = C.VjsInfoNCELoss(SimpleNamespace(jepa_T=4, jepa_stride=2, offload_transformer=0, n_pos=2, batch_clips=4, n_neg_batch=1))
    lat = [torch.randn(48, 2, 4, 4, generator=g) for _ in range(6)]
    L.setup({"dev": torch.device("cpu"), "pos_lat": lat[:4], "neg_lat": lat[4:]})
    assert L.idx == [0, 4, 4, 4]                                                          # 반복 frame (merge_repeated 경로)
    b.update({"pos_ids": [2, 0, 3], "neg_ids": [1], "bank": [1, 0, 2, 3]})
    c = torch.randn(3, 3, 4, generator=g)
    g_fm, g_con, fv, cv, st = L.step({"bk": bk, "tr": tr, "dev": torch.device("cpu")}, b, c, params)
    v = bk.forward(tr, b, c, True, torch.device("cpu"))                                   # 전체 (batch 한 번) autograd
    fm = bk.per_sample(v, b).mean()
    fr, _ = clamp_frames(fake_decode(bk.x0hat(b, v)), L.idx)
    zz = L.features(fr)
    lcs = [C.infonce(zz[i], L.zpos[C.pick_partners(i, [2, 0, 3], [1, 0, 2, 3], 2)[0]], L.zneg[[1]], 0.1)[0] for i in range(3)]
    con = torch.stack(lcs).mean()
    jf = torch.autograd.grad(fm, params, retain_graph=True); jc = torch.autograd.grad(con, params)
    rel = lambda A, B_: sum(float(((x - y) ** 2).sum()) for x, y in zip(A, B_)) ** 0.5 / sum(float((y ** 2).sum()) for y in B_) ** 0.5
    assert abs(fv - float(fm)) < 1e-5 and abs(cv - float(con)) < 1e-5
    assert rel(g_fm, jf) < 1e-4 and rel(g_con, jc) < 1e-3
    assert st["n_anchor"] == 3 and st["n_neg"] == 1 and st["n_from_bank"] == 0


# ---------------------------------------------------------------- 학습기
@pytest.fixture
def clip_data(tmp_path, monkeypatch):
    monkeypatch.setattr(wan, "load_transformer", lambda ckpt, dev: FakeWan())
    monkeypatch.setattr(C.VjsInfoNCELoss, "load", _fake_load)
    d = tmp_path / "lat"; d.mkdir()
    g = torch.Generator().manual_seed(0)
    stems = [f"c{i}" for i in range(7)]
    for s in stems:
        torch.save({"latents": torch.randn(48, 2, 4, 4, generator=g), "prompt_embeds": torch.randn(3, 4, generator=g).bfloat16(), "caption": s,
                    "stem": s, "T": 5, "H": 64, "W": 64}, d / f"{s}.pt")
    json.dump({"stems": stems, "src": {s: {"path": s} for s in stems}, "model_id": "m", "prep": "p"}, open(d / "manifest.json", "w"))
    sp = tmp_path / "split.csv"
    sp.write_text("stem,video,score_kind,score,vjs,vjs_shuffle,rank,label\n"
                  + "".join(f"{s},{s}.mp4,vjs,{i},{i},,{i + 1},{'neg' if i < 2 else 'pos'}\n" for i, s in enumerate(stems)))
    ck = tmp_path / "ckpt"; (ck / "scheduler").mkdir(parents=True)
    json.dump({"flow_shift": 5.0}, open(ck / "scheduler" / "scheduler_config.json", "w"))
    vj = tmp_path / "vjepa"; vj.mkdir(); (vj / "config.json").write_text("{}")
    return tmp_path, str(d), str(sp), str(ck), str(vj)


def _tr(cd, out, *ex):
    tmp, data, sp, ck, vj = cd
    return TR.main(["--ckpt", ck, "--data", data, "--split", sp, "--out", out, "--vjepa", vj, "--steps", "4", "--seed", "3",
                    "--device", "cpu", "--lr", "1e-2", "--jepa_T", "4", "--jepa_stride", "2", "--batch_clips", "3", "--n_neg_batch", "1", *ex])


def test_stratified_batch_and_log(clip_data):
    tmp = clip_data[0]
    pos = [torch.zeros(48, 2, 4, 4) + i for i in range(5)]
    b, b2 = TR.make_batch(pos, 2, 0, 4, 1, 3, 5.0), TR.make_batch(pos, 2, 0, 4, 1, 3, 5.0)
    assert torch.equal(b["eps"], b2["eps"]) and b["pos_ids"] == b2["pos_ids"] and b["neg_ids"] == b2["neg_ids"]
    assert len(b["pos_ids"]) == 3 == len(set(b["pos_ids"])) and len(b["neg_ids"]) == 1 and b["x0"].shape[0] == 3 == len(b["sig"])
    bb = TR.make_batch(pos, 1, 0, 4, 2, 3, 5.0)                                            # negative 가 모자라면 전부, positive = B − n_neg
    assert bb["neg_ids"] == [0] and len(bb["pos_ids"]) == 2
    o = str(tmp / "o"); assert _tr(clip_data, o) == 0
    rows = list(csv.DictReader(open(os.path.join(o, "train_log.csv"))))
    assert len(rows) == 4 and rows[0]["terms"] == "base con"
    for r in rows:
        anc, neg = r["clips"].split(" | ")
        assert not set(anc.split()) & {"c0", "c1"} and set(neg.split()) <= {"c0", "c1"} and len(anc.split()) == 2 and len(neg.split()) == 1
        assert "n_anchor=2" in r["aux_extra"] and float(r["aux"]) > 0
    lam = [float(r["lambda"]) for r in rows]; gb = [float(r["gnorm_base"]) for r in rows]; ga = [float(r["gnorm_aux"]) for r in rows]
    assert all(abs(l - 0.1 * x / y) < 1e-3 * l + 1e-12 for l, x, y in zip(lam, gb, ga))       # gradnorm × 0.1
    c = json.load(open(os.path.join(o, "conf.json")))
    assert c["neg"] == ["c0", "c1"] and c["tau"] == 0.1 and c["lambda0"] == 0.1 and c["n_pos"] == 1 and c["batch_clips"] == 3 and c["split_score"] == "vjs"
    f = torch.load(os.path.join(o, "clean_feats.pt"), weights_only=False)
    assert f["zpos"].shape[0] == 5 and f["zneg"].shape[0] == 2 and torch.allclose(f["zpos"].norm(dim=-1), torch.ones(5), atol=1e-5)


def test_resume_equals_uninterrupted_and_guards(clip_data):
    tmp, sp = clip_data[0], clip_data[2]
    a, b = str(tmp / "full"), str(tmp / "cut")
    _tr(clip_data, a); _tr(clip_data, b, "--stop_after", "2")
    assert not os.path.exists(os.path.join(b, "lora.safetensors"))
    lines = open(os.path.join(b, "train_log.csv")).read().splitlines()
    open(os.path.join(b, "train_log.csv"), "w").write("\n".join(lines[:-1]) + "\n2,")   # 저장 뒤 log 가 반쯤 쓰인 꼴
    _tr(clip_data, b)
    from safetensors.torch import load_file
    x, y = load_file(os.path.join(a, "lora.safetensors")), load_file(os.path.join(b, "lora.safetensors"))
    assert x.keys() == y.keys() and all(torch.allclose(x[k], y[k], atol=1e-6) for k in x)
    assert [int(r["step"]) for r in csv.DictReader(open(os.path.join(b, "train_log.csv")))] == [1, 2, 3, 4]
    assert _tr(clip_data, b) == 0
    for ex in (["--tau", "0.2"], ["--n_pos", "2"], ["--batch_clips", "4"], ["--n_neg_batch", "2"]):
        with pytest.raises(SystemExit):
            _tr(clip_data, b, *ex)
    with pytest.raises(SystemExit):
        _tr(clip_data, str(tmp / "t"), "--loss", "vjs_infonce_temporal")                    # split 점수 종류가 다르면 멈춤
    t = open(sp).read().replace("c2,c2.mp4,vjs,2,2,,3,pos", "c2,c2.mp4,vjs,2,2,,3,neg"); open(sp, "w").write(t)
    with pytest.raises(SystemExit):
        _tr(clip_data, b)                                                                     # split 이 바뀌면 멈춤


def test_manifest_guard(clip_data):
    tmp = clip_data[0]
    ck = tmp / "clips.csv"; ck.write_text("path,caption\n" + "".join(f"d/c{i}.mp4,x\n" for i in range(7)) + "d/extra.mp4,x\n")
    assert _tr(clip_data, str(tmp / "g1"), "--expect_clips", str(ck), "--expect_n", "7") == 0
    with pytest.raises(SystemExit):                                                            # 공용 manifest 가 csv 앞 n 과 다르면 학습 전에 멈춤
        _tr(clip_data, str(tmp / "g2"), "--expect_clips", str(ck), "--expect_n", "8")


def test_split_must_match_manifest(clip_data):
    sp = clip_data[2]
    t = open(sp).read().splitlines(); open(sp, "w").write("\n".join(t[:-1]) + "\n")
    with pytest.raises(SystemExit):
        _tr(clip_data, str(clip_data[0] / "x"))


# ---------------------------------------------------------------- split · 표 · probe
def test_split_vjs_and_temporal(tmp_path):
    lst = tmp_path / "list.csv"; sc = tmp_path / "vjs" / "scores.jsonl"; sh = tmp_path / "sh" / "scores.jsonl"
    sc.parent.mkdir(); sh.parent.mkdir()
    lst.write_text("video,stem,prompt_id\n" + "".join(f"v/{i}.mp4,s{i},all\n" for i in range(20)))
    vals = {i: float((i * 7) % 20) for i in range(20)}; shv = {i: (0.0 if i % 2 else 10.0) for i in range(20)}
    sc.write_text("".join(json.dumps({"id": f"v/{i}.mp4", "score": vals[i]}) + "\n" for i in range(20)))
    sh.write_text("".join(json.dumps({"id": f"v/{i}.mp4", "score": shv[i]}) + "\n" for i in range(20)))
    json.dump({"transform": "none", "T": 8}, open(sc.parent / "condition.json", "w"))
    json.dump({"transform": "shuffle", "T": 8}, open(sh.parent / "condition.json", "w"))
    out = tmp_path / "sp" / "split_vjs.csv"
    RP.main(["split", "--list", str(lst), "--scores", str(sc), "--neg_q", "0.1", "--out", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert sorted(r["stem"] for r in rows if r["label"] == "neg") == sorted(f"s{i}" for i in range(20) if vals[i] < 2) and {r["score_kind"] for r in rows} == {"vjs"}
    out2 = tmp_path / "sp" / "split_temporal.csv"
    RP.main(["split", "--list", str(lst), "--scores", str(sc), "--scores_shuffle", str(sh), "--out", str(out2)])
    rows2 = list(csv.DictReader(open(out2)))
    r = {i: vals[i] - shv[i] for i in range(20)}; want = sorted(range(20), key=lambda i: (r[i], f"s{i}"))[:2]
    assert sorted(x["stem"] for x in rows2 if x["label"] == "neg") == sorted(f"s{i}" for i in want) and {x["score_kind"] for x in rows2} == {"temporal"}
    assert RP.n_neg_of(20, 0.1) == 2 and RP.n_neg_of(8, 0.1) == 1 and RP.n_neg_of(5, 0.1) == 1 and RP.n_neg_of(11, 0.1) == 2   # 올림
    ck = tmp_path / "clips.csv"; ck.write_text("path,caption\n" + "".join(f"d/s{i}.mp4,c\n" for i in range(20)))
    json.dump({"transform": "none", "T": 8, "stride": 2, "window": "start"}, open(sc.parent / "condition.json", "w"))
    RP.main(["split", "--list", str(lst), "--scores", str(sc), "--out", str(out), "--expect_clips", str(ck), "--expect_n", "20", "--expect_T", "8", "--expect_stride", "2"])
    with pytest.raises(SystemExit):                                                            # 측정 창이 다름
        RP.main(["split", "--list", str(lst), "--scores", str(sc), "--out", str(out), "--expect_T", "16", "--expect_stride", "2"])
    ck.write_text("path,caption\n" + "".join(f"d/s{i}.mp4,c\n" for i in reversed(range(20))))
    with pytest.raises(SystemExit):                                                            # 목록이 clip csv 순서와 다름
        RP.main(["split", "--list", str(lst), "--scores", str(sc), "--out", str(out), "--expect_clips", str(ck), "--expect_n", "20"])
    json.dump({"transform": "none", "T": 8}, open(sh.parent / "condition.json", "w"))
    with pytest.raises(SystemExit):                                                            # shuffle 측정이 아님 → 멈춤
        RP.main(["split", "--list", str(lst), "--scores", str(sc), "--scores_shuffle", str(sh), "--out", str(out2)])
    sc.write_text("".join(json.dumps({"id": f"v/{i}.mp4", "score": vals[i]}) + "\n" for i in range(19)))
    with pytest.raises(SystemExit):
        RP.main(["split", "--list", str(lst), "--scores", str(sc), "--out", str(out)])


def test_table_fractions_and_categories(tmp_path):
    caps = ["A blender spins, mixing squeezed juice within it.", "Hand shaking salt shaker.", "Honey diffusing into warm milk."]
    pr = tmp_path / "p.txt"; pr.write_text("\n".join(caps) + "\n")
    ref = tmp_path / "ref.csv"
    ref.write_text('video_url,caption,states_of_matter\nx,"A blender spins, mixing squeezed juice within it.",solid_fluid\n'
                   "x,Hand shaking salt shaker.,solid_solid\nx,Honey diffusing into warm milk.,fluid_fluid\n")
    def arm(name, s1, s2):
        d = tmp_path / name; d.mkdir()
        for fn, s in (("videophy_per_video.csv", s1), ("videophy2_per_video.csv", s2)):
            with open(d / fn, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["video", "caption", "sa", "pc"])
                for i, (c, (a, b)) in enumerate(zip(caps, s)):
                    w.writerow([f"p{i:02d}_s42.mp4", c, a, b])
        return f"{name}={d}"
    out = str(tmp_path / "t" / "B18_table")
    res = RP.make_table([tuple(arm("base", [(0.6, 0.4), (0.5, 0.7), (0.1, 0.9)], [(4, 3), (5, 5), (2, 4)]).rsplit("=", 1))], str(pr), str(ref), out)
    r = res[0]
    assert abs(r["VideoPhy SA"] - 2 / 3) < 1e-9 and abs(r["VideoPhy PC"] - 2 / 3) < 1e-9
    assert abs(r["VideoPhy-2 SA"] - 2 / 3) < 1e-9 and abs(r["VideoPhy-2 PC"] - 2 / 3) < 1e-9
    assert r["Solid-Fluid SA"] == 1.0 and r["Solid-Fluid PC"] == 0.0 and r["Fluid-Fluid SA"] == 0.0 and r["Fluid-Fluid PC"] == 1.0
    md = open(out + ".md").read()
    assert "VideoPhy SA ↑" in md and "0.67" in md and "Solid-Solid PC ↑" in md
    pr.write_text("\n".join(caps[:2] + ["no category prompt"]) + "\n")
    with pytest.raises(SystemExit):
        RP.make_table([("base", str(tmp_path / "base"))], str(pr), str(ref), out)


def test_probe_split(tmp_path):
    rows = tmp_path / "rows"; rows.mkdir()
    def w(key, f):
        with open(rows / f"{key}.jsonl", "w") as fh:
            for c, clip in enumerate(["a", "b", "n"]):
                fh.write(json.dumps({"ci": c, "ni": 0, "si": 0, "clip": clip, "L_FM": f(clip), "m_pgml_loss": 0, "m_pgml_trans_loss": 0, "m_ours_trans_loss": 0}) + "\n")
    w("before", lambda c: 1.0); w("ours", lambda c: 0.5 if c != "n" else 1.5)
    models = tmp_path / "models.csv"
    models.write_text("key,loss,label,setting,source,lora,conf\nbefore,before,Wan,-,-,,\nours,vjs_contrastive,ours (vjs_contrastive),B18,B18,x,y\n")
    sp = tmp_path / "split.csv"; sp.write_text("stem,video,vjs,rank,label\na,a,3,3,pos\nb,b,2,2,pos\nn,n,1,1,neg\n")
    res = RP.make_probe_split(str(models), str(rows), str(sp), str(tmp_path / "o" / "ps"))
    r = res[0]
    assert r["pos_delta"] == -0.5 and r["neg_delta"] == 0.5 and r["delta_pos_minus_neg"] == -1.0 and r["pos_lower"] == 2 and r["neg_lower"] == 0


def test_same_cond_and_vp2_zero(tmp_path):
    def row(root, arm, nfe=20, vp2=(4.0, 0.0)):
        e = tmp_path / root / "eval" / arm; r = tmp_path / root / "record" / arm
        (r / "gen").mkdir(parents=True); (r / "videophy").mkdir(parents=True); e.mkdir(parents=True)
        json.dump({"ckpt_fp": "a", "H": 256, "W": 448, "T": 17, "nfe": nfe, "guidance": 5, "fps": 24, "negative_sha": "n", "max_sequence_length": 512},
                  open(r / "gen" / "gen_conf.json", "w"))
        for b in ("videophy", "videophy2"):
            json.dump({"ckpt": {"path": b, "files": 3}}, open(r / "videophy" / f"{b}_fingerprint.json", "w"))
        (e / "videophy_per_video.csv").write_text("video,caption,sa,pc\np00_s42.mp4,Hand shaking salt shaker.,0.6,0.4\n")
        (e / "videophy2_per_video.csv").write_text(f"video,caption,sa,pc\np00_s42.mp4,Hand shaking salt shaker.,{vp2[0]},{vp2[1]}\n")
        return str(e)
    a = row("A", "base"); b = row("B", "x/hp1")
    assert RP.record_of(b).endswith(os.path.join("B", "record", "x", "hp1"))
    pr = tmp_path / "p.txt"; pr.write_text("Hand shaking salt shaker.\n")
    ref = tmp_path / "ref.csv"; ref.write_text("video_url,caption,states_of_matter\nx,Hand shaking salt shaker.,solid_solid\n")
    res = RP.make_table([("base", a), ("ours (x)", b)], str(pr), str(ref), str(tmp_path / "t" / "T"), same=True)       # VideoPhy-2 0 점 허용
    assert res[1]["VideoPhy-2 PC"] == 0.0
    c = row("C", "y", nfe=50)
    with pytest.raises(SystemExit):
        RP.make_table([("base", a), ("y", c)], str(pr), str(ref), str(tmp_path / "t" / "T"), same=True)
    d = row("D", "z", vp2=(6.0, 1.0))
    with pytest.raises(SystemExit):                                                            # 범위 밖 점수
        RP.make_table([("z", d)], str(pr), str(ref), str(tmp_path / "t" / "T"))


def test_table_arm_method_dir_at_setting(tmp_path):
    """표시 이름=<method 폴더>@<평가 설정> → wd_layout 의 eval·record 자리에서 읽음 (vjs_infonce_lora_improves_phys.sh 의 기본 표)."""
    from utils_local.common import wd_layout as W
    S = "vp10_seed42_256x448x17"; cap = "Hand shaking salt shaker."
    def row(m, nfe=20):
        md = str(tmp_path / "workdir" / "online" / "exp_main" / "M" / m)
        rec = W.record_dir(md, S); os.makedirs(os.path.join(rec, "gen")); os.makedirs(os.path.join(rec, "videophy"))
        json.dump({"ckpt_fp": "a", "H": 256, "W": 448, "T": 17, "nfe": nfe, "guidance": 5, "fps": 24, "negative_sha": "n", "max_sequence_length": 512},
                  open(os.path.join(rec, "gen", "gen_conf.json"), "w"))
        for b, sc in (("videophy", "0.6,0.4"), ("videophy2", "4.0,3.0")):
            json.dump({"ckpt": {"path": b, "files": 3}}, open(os.path.join(rec, "videophy", f"{b}_fingerprint.json"), "w"))
            e = W.eval_dir(md, b, S); os.makedirs(e)
            open(os.path.join(e, f"{b}_per_video.csv"), "w").write(f"video,caption,sa,pc\nvabc_s42.mp4,{cap},{sc}\n")
        return md
    a, b = row("baseline"), row("base")
    pr = tmp_path / "p.txt"; pr.write_text(cap + "\n")
    ref = tmp_path / "ref.csv"; ref.write_text(f"video_url,caption,states_of_matter\nx,{cap},solid_solid\n")
    arms = [("baseline", f"{a}@{S}"), ("base", f"{b}@{S}")]
    res = RP.make_table(arms, str(pr), str(ref), str(tmp_path / "t" / "T"), same=True)
    assert [r["arm"] for r in res] == ["baseline", "base"] and res[0]["VideoPhy SA"] == 1.0 and res[0]["VideoPhy-2 PC"] == 0.0
    assert RP.arm_dirs(f"{a}@{S}")[1] == W.record_dir(a, S)
    open(os.path.join(b, "record", "videophy", "generation.txt"), "w").write("42_480x832x81\n")
    with pytest.raises(SystemExit, match="generation.txt"):
        RP.make_table(arms, str(pr), str(ref), str(tmp_path / "t" / "U"), same=True)
    assert not os.path.exists(str(tmp_path / "t" / "U.csv"))
