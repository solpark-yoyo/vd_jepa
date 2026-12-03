"""B12 (VJS-DPO LoRA) CPU 시험: Flow-DPO 식 = Diffusion-DPO 공식 꼴, ref = LoRA off, 짝 학습기 resume, 짝 만들기 (평가 겹침·margin·u_mag),
cache, B9 재사용 찾기·복사, b12_table (b9_table 판정 그대로), extra prompt 제외."""
import csv
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils_local.jepa_reward import wan
from utils_local.lora_train import losses as L
from utils_local.lora_train.losses import vjs_dpo as D
from utils_local.physical_aware import b12_pairs as P
from utils_local.physical_aware import b12_reuse as RU
from utils_local.physical_aware import b12_train as TR


# ---------------------------------------------------------------- 식
def official_dpo(model_losses, ref_losses, beta):
    """SalesforceAIResearch/DiffusionDPO train.py 의 꼴 그대로 (batch = [w; l])."""
    mw, ml = model_losses.chunk(2); rw, rl = ref_losses.chunk(2)
    inside = -0.5 * beta * ((mw - ml) - (rw - rl))
    return -1 * F.logsigmoid(inside).mean()


def test_dpo_matches_official_and_signs():
    g = torch.Generator().manual_seed(0)
    m = torch.rand(6, generator=g); r = torch.rand(6, generator=g)
    for beta in (1.0, 50.0, 5000.0):
        lo, st = D.dpo_terms(m[:3], m[3:], r[:3], r[3:], beta)
        assert torch.allclose(lo, official_dpo(m, r, beta))
    z = torch.tensor([0.3]); lo, st = D.dpo_terms(z, z + 0.1, z, z + 0.1, 5000.0)       # θ = ref → log 2
    assert abs(float(lo) - torch.log(torch.tensor(2.0)).item()) < 1e-6 and st["implicit_acc"] == 0.0
    lo2, st2 = D.dpo_terms(torch.tensor([0.29]), torch.tensor([0.4]), z, z + 0.1, 5000.0)  # winner 오차가 ref 보다 낮음 → loss < log 2
    assert float(lo2) < float(lo) and st2["implicit_acc"] == 1.0
    assert L.get("vjs_dpo") is D.VjsDpoLoss and D.BETA_DEFAULT == 5000.0
    with pytest.raises(SystemExit):
        D.VjsDpoLoss(SimpleNamespace(dpo_beta=0.0))
    with pytest.raises(SystemExit):                                       # train.py 의 단일 clip 학습으로는 안 돎
        D.VjsDpoLoss(SimpleNamespace()).setup({})


# ---------------------------------------------------------------- 가짜 transformer
class _Attn(nn.Module):
    def __init__(self, d):
        super().__init__(); self.to_q = nn.Linear(d, d)


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__(); self.attn1 = _Attn(d)

    def forward(self, x):
        return x + torch.tanh(self.attn1.to_q(x))


class FakeWan(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(123)
        self.inp = nn.Linear(48 * 4, 8); self.out = nn.Linear(8, 48 * 4)
        self.blocks = nn.ModuleList([_Block(8), _Block(8)])

    def enable_gradient_checkpointing(self):
        pass

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
        B, C, Fr, H, W = hidden_states.shape
        x = hidden_states.float().reshape(B, C, Fr, H // 2, 2, W // 2, 2).permute(0, 2, 3, 5, 1, 4, 6).reshape(B, Fr * (H // 2) * (W // 2), C * 4)
        x = self.inp(x) + timestep.float()[..., None] / 1000 + encoder_hidden_states.float().mean(dim=(1, 2))[:, None, None]
        for b in self.blocks:
            x = b(x)
        return (self.out(x).reshape(B, Fr, H // 2, W // 2, C, 2, 2).permute(0, 4, 1, 2, 5, 3, 6).reshape(B, C, Fr, H, W),)


def test_lora_off_equals_base_and_restores():
    m = FakeWan(); x = torch.randn(1, 48, 2, 4, 4); ts = torch.zeros(1, 8); c = torch.zeros(1, 3, 4)
    y0 = m(x, ts, c)[0]
    wan.inject(m, 4)
    for mod in D.lora_modules(m):
        nn.init.normal_(mod.up.weight)
    assert not torch.allclose(m(x, ts, c)[0], y0)
    with D.lora_off(m):
        assert torch.allclose(m(x, ts, c)[0], y0, atol=1e-6)
    assert all(mod.scale == 1.0 for mod in D.lora_modules(m))
    with pytest.raises(RuntimeError):
        with D.lora_off(FakeWan()):
            pass


# ---------------------------------------------------------------- 짝 학습기
@pytest.fixture
def pair_data(tmp_path, monkeypatch):
    monkeypatch.setattr(wan, "load_transformer", lambda ckpt, dev: FakeWan())
    d = tmp_path / "cache"; d.mkdir()
    g = torch.Generator().manual_seed(0)
    ids = ["b11_p0", "b11_p1", "b11_p2"]
    for i in ids:
        torch.save({"w": torch.randn(48, 2, 4, 4, generator=g).bfloat16(), "l": torch.randn(48, 2, 4, 4, generator=g).bfloat16(),
                    "prompt_embeds": torch.randn(3, 4, generator=g).bfloat16()}, d / f"{i}.pt")
    json.dump({"pairs": ids, "src": {i: {"w": i} for i in ids}}, open(d / "manifest.json", "w"))
    ck = tmp_path / "ckpt"; (ck / "scheduler").mkdir(parents=True)
    json.dump({"flow_shift": 5.0}, open(ck / "scheduler" / "scheduler_config.json", "w"))
    return tmp_path, str(d), str(ck)


def _tr(ck, data, out, *ex):
    return TR.main(["--ckpt", ck, "--data", data, "--out", out, "--steps", "4", "--batch_size", "2", "--seed", "3", "--device", "cpu", "--lr", "1e-2", *ex])


def test_pair_batch_shared_noise_and_first_step_log2(pair_data):
    tmp, data, ck = pair_data
    dd = [torch.load(os.path.join(data, f"b11_p{i}.pt")) for i in range(3)]
    b = TR.make_pair_batch(dd, 0, 2, 3, 5.0); b2 = TR.make_pair_batch(dd, 0, 2, 3, 5.0)
    assert b["eps"].shape == b["xw"].shape and torch.equal(b["eps"], b2["eps"]) and torch.equal(b["sig"], b2["sig"])
    o = str(tmp / "o"); assert _tr(ck, data, o) == 0
    rows = list(csv.DictReader(open(os.path.join(o, "train_log.csv"))))
    assert len(rows) == 4 and rows[0]["terms"] == "base dpo"
    assert abs(float(rows[0]["aux"]) - 0.693147) < 1e-4                    # 처음엔 LoRA up = 0 → θ = ref → log 2
    assert any(abs(float(r["aux"]) - 0.693147) > 1e-4 for r in rows[1:])   # 학습이 움직임


def test_pair_train_resume_equals_uninterrupted_and_conf_guard(pair_data):
    tmp, data, ck = pair_data
    a, b = str(tmp / "full"), str(tmp / "cut")
    _tr(ck, data, a); _tr(ck, data, b, "--stop_after", "2")
    assert not os.path.exists(os.path.join(b, "lora.safetensors"))
    _tr(ck, data, b, "--stop_after", "2")
    from safetensors.torch import load_file
    x, y = load_file(os.path.join(a, "lora.safetensors")), load_file(os.path.join(b, "lora.safetensors"))
    assert x.keys() == y.keys() and all(torch.allclose(x[k], y[k], atol=1e-6) for k in x)
    assert _tr(ck, data, b) == 0                                            # 끝난 것은 건너뜀
    with pytest.raises(SystemExit):
        _tr(ck, data, b, "--dpo_beta", "100")                               # 설정이 다르면 멈춤
    q = os.path.join(data, "b11_p0.pt"); x = torch.load(q, weights_only=False); x["w"] = x["w"] + 1; torch.save(x, q)   # 짝 파일 내용만 바뀜
    with pytest.raises(SystemExit):
        _tr(ck, data, b)                                                    # 짝 data 가 바뀌면 멈춤


def test_pair_train_log_restored_from_resume_and_gnorm_aux(pair_data):
    tmp, data, ck = pair_data
    o = str(tmp / "o")
    _tr(ck, data, o, "--stop_after", "2")
    log = os.path.join(o, "train_log.csv")
    lines = open(log).read().splitlines()
    open(log, "w").write("\n".join(lines[:-1]) + "\n")                      # resume.pt (step 2) 뒤 log 행 전에 끊긴 꼴
    _tr(ck, data, o)
    rows = list(csv.DictReader(open(log)))
    assert [int(r["step"]) for r in rows] == [1, 2, 3, 4]
    o2 = str(tmp / "o2")
    _tr(ck, data, o2, "--stop_after", "2")
    log2 = os.path.join(o2, "train_log.csv"); lines = open(log2).read().splitlines()
    open(log2, "w").write("\n".join(lines[:-1]) + "\n2,")                   # 마지막 행이 반쯤 쓰인 꼴 (Codex r3)
    _tr(ck, data, o2)
    rows = list(csv.DictReader(open(log2)))
    assert [int(r["step"]) for r in rows] == [1, 2, 3, 4] and all(len(r) == len(rows[0]) and None not in r.values() for r in rows)
    assert all(r["gnorm_base"] == "0" and float(r["gnorm_aux"]) >= 0 for r in rows)


# ---------------------------------------------------------------- 짝 만들기
def _pool(tmp, name, spec):
    """spec: {pid: (prompt, [(vjs, u_mag), …])} → gen dir (list.csv, latents, emb), vjs dir, metrics jsonl."""
    g = tmp / name / "gen"; (g / "latents").mkdir(parents=True); (g / "emb").mkdir()
    vj = tmp / name / "vjs"; vj.mkdir()
    rows, sc, me = [], [], []
    for pid, (prompt, vids) in spec.items():
        torch.save(torch.randn(3, 4).bfloat16(), g / "emb" / f"{pid}.pt")
        for s, (v, u) in enumerate(vids):
            st = f"{pid}_s{s}"
            rows.append(f"videos/{st}.mp4,{pid},{s},{prompt}")
            torch.save(torch.randn(48, 2, 4, 4).bfloat16(), g / "latents" / f"{st}.pt")
            if v is not None:
                sc.append(json.dumps({"id": f"videos/{st}.mp4", "score": v}))
            if u is not None:
                me.append(json.dumps({"id": f"videos/{st}.mp4", "u_mag": u, "valid_frac": 1.0}))
    (g / "list.csv").write_text("video,prompt_id,seed,prompt\n" + "\n".join(rows) + "\n")
    (vj / "scores.jsonl").write_text("\n".join(sc) + "\n")
    (tmp / name / "m.jsonl").write_text("\n".join(me) + "\n")
    return f"{name}={g},{vj},{tmp / name / 'm.jsonl'}"


def test_build_pairs_rules(tmp_path):
    ev = tmp_path / "eval.txt"; ev.write_text("Eval prompt A\nother eval\nnot in limit\n")
    spec = {"vp0": ("eval  prompt a", [(1, 1), (5, 1)]),                  # 평가와 겹침 → 뺌
            "vp1": ("p1", [(1.0, 1.0), (9.0, 1.1), (5.0, 3.0)]),          # w = s1, l = s0, Δu 0.1 → 남음
            "vp2": ("p2", [(1.0, 1.0), (9.0, 9.0)]),                      # Δu 8 → u_mag 로 빠짐
            "vp3": ("p3", [(4.0, 1.0), (4.1, 1.0)]),                      # ΔVJS 0.1 → margin 으로 빠짐
            "vp4": ("p4", [(2.0, 1.0)]),                                  # 영상 1 → 후보 아님
            "vp5": ("not in limit", [(1.0, 1.0), (8.0, 1.0)])}            # 평가 limit 2 밖 → 남음
    pool = _pool(tmp_path, "b11", spec)
    oc, oj = str(tmp_path / "pairs.csv"), str(tmp_path / "p.json")
    P.main(["build", "--pool", pool, "--eval_prompts", str(ev), "--eval_limit", "2", "--margin_q", "0.5", "--umag_filter", "median",
            "--min_pairs", "3", "--out_csv", oc, "--out_json", oj])
    rows = {r["prompt_id"]: r for r in csv.DictReader(open(oc))}
    s = json.load(open(oj))
    assert "vp0" not in rows and s["n_videos_eval_overlap_dropped"] == 2
    assert rows["vp1"]["kept"] == "1" and rows["vp1"]["w_stem"] == "vp1_s1" and rows["vp1"]["l_stem"] == "vp1_s0"
    assert rows["vp2"]["reason"] == "umag" and rows["vp3"]["reason"] == "margin" and rows["vp4"]["reason"] == "valid_vjs<2"
    assert rows["vp5"]["kept"] == "1" and rows["vp1"]["pair_id"] == "b11__vp1"
    # 평가와 모두 겹치면 짝 0 (멈추지 않고 need_more → extra pool 로)
    allev = tmp_path / "all.txt"; allev.write_text("\n".join(p for p, _ in spec.values()) + "\n")
    P.main(["build", "--pool", pool, "--eval_prompts", str(allev), "--out_csv", oc, "--out_json", oj])
    assert json.load(open(oj))["n_pairs"] == 0 and json.load(open(oj))["need_more"] is True
    with pytest.raises(SystemExit):
        P.main(["build", "--pool", pool.replace("b11=", "b_1="), "--out_csv", oc, "--out_json", oj])
    assert s["n_pairs"] == 2 and s["need_more"] is True
    P.main(["build", "--pool", pool, "--eval_prompts", str(ev), "--eval_limit", "2", "--margin_q", "0", "--umag_filter", "none",
            "--out_csv", oc, "--out_json", oj])
    assert json.load(open(oj))["n_pairs"] == 4                             # 거르기 없음: vp1·vp2·vp3·vp5
    # vjs_sign −1: 작을수록 좋음 → winner·loser 가 뒤집힘
    P.main(["build", "--pool", pool, "--vjs_sign", "-1", "--margin_q", "0", "--umag_filter", "none", "--out_csv", oc, "--out_json", oj])
    rows = {r["prompt_id"]: r for r in csv.DictReader(open(oc))}
    assert rows["vp1"]["w_stem"] == "vp1_s0"
    # cache: 남은 짝만, 같은 입력이면 건너뜀
    P.main(["build", "--pool", pool, "--margin_q", "0", "--umag_filter", "none", "--out_csv", oc, "--out_json", oj])
    cd = str(tmp_path / "cache")
    P.main(["cache", "--pairs", oc, "--out", cd])
    man = json.load(open(os.path.join(cd, "manifest.json")))
    kept = [r["pair_id"] for r in csv.DictReader(open(oc)) if r["kept"] == "1"]
    assert man["pairs"] == kept and all(os.path.exists(os.path.join(cd, f"{k}.pt")) for k in kept)
    x = torch.load(os.path.join(cd, kept[0] + ".pt"))
    assert set(x) >= {"w", "l", "prompt_embeds"} and x["w"].shape == x["l"].shape
    mt = os.path.getmtime(os.path.join(cd, kept[0] + ".pt"))
    P.main(["cache", "--pairs", oc, "--out", cd])
    assert os.path.getmtime(os.path.join(cd, kept[0] + ".pt")) == mt


def test_umag_valid_frac_gate_latest_row(tmp_path):
    m = tmp_path / "m.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in [
        {"id": "videos/a.mp4", "u_mag": 1.0, "valid_frac": 0.5},
        {"id": "videos/a.mp4", "u_mag": 2.0, "valid_frac": 0.0},                # 최신 행이 무효 → 없음 (옛 유효 값을 쓰지 않음)
        {"id": "videos/b.mp4", "u_mag": 0.0, "valid_frac": 0.0},                # 측정 불가 → 없음
        {"id": "videos/c.mp4", "u_mag": 3.0},                                   # valid_frac 누락 → 없음
        {"id": "videos/d.mp4", "u_mag": 4.0, "valid_frac": 0.05}]) + "\n")
    assert P.read_umag(str(m)) == {"d": 4.0}
    spec = {"vp1": ("p1", [(1.0, 1.0), (9.0, 1.1)]), "vp2": ("p2", [(1.0, 1.0), (9.0, 1.0)])}
    pool = _pool(tmp_path, "b11", spec)
    mp = pool.split(",")[-1]
    lines = open(mp).read().splitlines()
    lines.append(json.dumps({"id": "videos/vp2_s1.mp4", "u_mag": 1.0, "valid_frac": 0.0}))   # vp2 winner 의 u_mag 무효
    open(mp, "w").write("\n".join(lines) + "\n")
    oc, oj = str(tmp_path / "pairs.csv"), str(tmp_path / "p.json")
    P.main(["build", "--pool", pool, "--margin_q", "0", "--umag_filter", "median", "--out_csv", oc, "--out_json", oj])
    rows = {r["prompt_id"]: r for r in csv.DictReader(open(oc))}
    assert rows["vp1"]["kept"] == "1" and rows["vp2"]["reason"] == "umag_missing"


def test_extra_prompts_exclude(tmp_path):
    src = tmp_path / "src.txt"; src.write_text("\n".join(f"prompt {i}" for i in range(30)) + "\n")
    b11 = tmp_path / "b11.csv"; b11.write_text("id,prompt,src_index\nvp010,Prompt 10,10\n")
    out = str(tmp_path / "x.csv")
    P.main(["extra", "--src", str(src), "--n", "5", "--exclude", str(src), "--eval_limit", "8", "--exclude_csv", str(b11), "--out", out])
    got = [r["prompt"] for r in csv.DictReader(open(out))]
    assert len(got) == 5 and not ({f"prompt {i}" for i in range(8)} | {"prompt 10"}) & set(got)
    with pytest.raises(SystemExit):
        P.main(["extra", "--src", str(src), "--n", "29", "--exclude", str(src), "--eval_limit", "8", "--out", out])
    v2 = tmp_path / "v2.csv"; v2.write_text("caption,upsampled_caption\nA b,long\nA  B,long2\nC d,x\n")
    P.main(["extra", "--src", str(v2), "--n", "2", "--out", out])
    assert [r["prompt"] for r in csv.DictReader(open(out))] == ["A b", "C d"]     # 같은 본문은 한 번


# ---------------------------------------------------------------- B9 재사용·표
def _arm(cond, arm, vals, met="metrics.jsonl"):
    rec, ev, res = (os.path.join(cond, x, arm) for x in ("record", "eval", "results"))
    for d in (os.path.join(rec, "gen"), os.path.join(rec, "vjs"), ev, os.path.dirname(os.path.join(ev, met)), res):
        os.makedirs(d, exist_ok=True)
    n = len(vals)
    open(os.path.join(rec, "gen", "list.csv"), "w").write("video,prompt_id,seed,prompt\n" + "".join(f"videos/p{i}_s0.mp4,p{i},0,x\n" for i in range(n)))
    open(os.path.join(rec, "vjs", "scores.jsonl"), "w").write("".join(json.dumps({"id": f"videos/p{i}_s0.mp4", "score": v["vjs"]}) + "\n" for i, v in enumerate(vals)))
    open(os.path.join(ev, met), "w").write("".join(json.dumps({"id": f"videos/p{i}_s0.mp4", "u_mag": v["u"], "valid_frac": 1.0}) + "\n" for i, v in enumerate(vals)))
    for b, k in (("videophy", "pc"), ("videophy2", "pc2")):
        open(os.path.join(ev, f"{b}_per_video.csv"), "w").write("video,caption,sa,pc\n" + "".join(f"p{i}_s0.mp4,x,{v['sa']},{v[k]}\n" for i, v in enumerate(vals)))
    for i in range(n):
        open(os.path.join(res, f"p{i}_s0.mp4"), "wb").write(b"x")


def _fp(cond, arm, ck, benches=("videophy", "videophy2")):
    """videophy_eval.check_fingerprint 와 같은 꼴의 지문 (평가기 ckpt + video 마다 video_fp)."""
    from utils_local.physbench.videophy_eval import FP_VERSION, ckpt_id, video_fp
    res = os.path.join(cond, "results", arm); d = os.path.join(cond, "record", arm, "videophy"); os.makedirs(d, exist_ok=True)
    caps = {os.path.basename(r["video"]): r["prompt"] for r in csv.DictReader(open(os.path.join(cond, "record", arm, "gen", "list.csv")))}
    for b in benches:
        vids = {os.path.join(os.path.abspath(res), k): video_fp(os.path.join(res, k), c) for k, c in caps.items()}
        json.dump({"bench": b, "ckpt": {"path": ck, "files": ckpt_id(ck), "fp_version": FP_VERSION}, "videos": vids},
                  open(os.path.join(d, f"{b}_fingerprint.json"), "w"))


def test_reuse_find_copy(tmp_path):
    b9 = tmp_path / "B9"; c = b9 / "condA"
    _arm(str(c), "base", [{"vjs": 1, "u": 1, "sa": 0.5, "pc": 0.5, "pc2": 3}] * 4, "pg/metrics.jsonl")
    (c / "record" / "base" / "train_settings.txt").write_text("loss=base\nlora_dir=/x/y\n")
    (c / "record" / "cond.txt").write_text("GEN_H=256\nSTEPS=40\neval_prompts=abc\n")
    f = lambda **w: RU.find(str(b9), "base", w, 4, "pg/metrics.jsonl")
    assert f(GEN_H="256", STEPS="40") == str(c)
    assert f(GEN_H="256", STEPS="3") is None and f(NFE="20") is None          # 값이 다르거나 key 가 없으면 아님
    assert RU.find(str(b9), "base", {"GEN_H": "256"}, 5, "pg/metrics.jsonl") is None   # 영상 수가 다르면 아님
    assert RU.find(str(b9), "base", {"GEN_H": "256"}, 4, "other.jsonl") is None
    dst = tmp_path / "B12"
    RU.copy(str(c), str(dst), "base", 4, "pg/metrics.jsonl")
    assert (dst / "results" / "base" / "p0_s0.mp4").exists() and (dst / "record" / "base" / "reused_from.txt").read_text().strip() == str(c)
    assert (dst / "eval" / "base" / "pg" / "metrics.jsonl").exists()
    RU.copy(str(c), str(dst), "base", 4, "pg/metrics.jsonl")                 # 다시 해도 안전
    assert RU.find(str(b9), "base", {"GEN_H": "256"}, 4, "pg/metrics.jsonl", ckpts={"videophy": str(tmp_path)}) is None   # 평가기 지문 없음 → 아님
    # id 가 다르면 (개수는 같아도) 완전하지 않음
    open(c / "record" / "base" / "vjs" / "scores.jsonl", "a").write(json.dumps({"id": "videos/zz_s0.mp4", "score": 1.0}) + "\n")
    assert RU.find(str(b9), "base", {"GEN_H": "256"}, 4, "pg/metrics.jsonl") is None
    with pytest.raises(SystemExit):
        RU.copy(str(c), str(tmp_path / "B12b"), "../x", 4, "pg/metrics.jsonl")      # 경로 문자 arm 은 거부


def test_reuse_r2_fingerprint_latest_row_resume_check(tmp_path):
    b9 = tmp_path / "B9"; c = str(b9 / "condA"); ck = tmp_path / "vp"; ck.mkdir(); (ck / "w.bin").write_bytes(b"w")
    cks = {"videophy": str(ck), "videophy2": str(ck)}
    _arm(c, "base", [{"vjs": 1, "u": 1, "sa": 0.5, "pc": 0.5, "pc2": 3}] * 4, "pg/metrics.jsonl")
    (b9 / "condA" / "record" / "cond.txt").write_text("GEN_H=256\n")
    _fp(c, "base", str(ck))
    f = lambda: RU.find(str(b9), "base", {"GEN_H": "256"}, 4, "pg/metrics.jsonl", ckpts=cks)
    assert f() == c
    # 영상 내용이 바뀌면 (id·개수는 같아도) 옛 VideoPhy 점수를 가져오지 않음
    mp4 = os.path.join(c, "results", "base", "p0_s0.mp4"); open(mp4, "wb").write(b"y")
    assert f() is None
    open(mp4, "wb").write(b"x"); assert f() == c
    # 지표 jsonl: 최신 행의 u_mag 가 NaN 이면 (옛 행이 유한해도) 완전하지 않음; valid_frac 누락도
    met = os.path.join(c, "eval", "base", "pg", "metrics.jsonl"); keep = open(met).read()
    open(met, "a").write('{"id": "videos/p1_s0.mp4", "u_mag": NaN, "valid_frac": 1.0}\n'); assert f() is None
    open(met, "w").write(keep + json.dumps({"id": "videos/p2_s0.mp4", "u_mag": 1.0}) + "\n"); assert f() is None
    open(met, "w").write(keep); assert f() == c
    # 끊긴 복사 (results 만 rename 됨) → 같은 명령으로 이어 감
    dst = tmp_path / "B12"
    os.makedirs(dst / "record", exist_ok=True)
    fp = {pt: RU._tree_fp(os.path.join(c, pt, "base")) for pt in RU.PARTS}
    json.dump({"src": os.path.abspath(c), "arm": "base", "fp": fp}, open(dst / "record" / ".reuse_base.json", "w"))
    import shutil
    shutil.copytree(os.path.join(c, "results", "base"), dst / "results" / "base")
    # 이미 rename 된 폴더의 내용이 (크기는 같게) 바뀌면 이어 가지 않음 (Codex r3)
    pv = dst / "results" / "base" / "p0_s0.mp4"; pv.write_bytes(b"z")
    with pytest.raises(SystemExit):
        RU.copy(c, str(dst), "base", 4, "pg/metrics.jsonl", ckpts=cks)
    pv.write_bytes(b"x")
    # 출처 csv 가 끊긴 뒤 (크기 같게) 바뀌어도 멈춤
    vp = os.path.join(c, "eval", "base", "videophy_per_video.csv"); old_csv = open(vp).read()
    open(vp, "w").write(old_csv.replace("0.5", "0.1"))
    with pytest.raises(SystemExit):
        RU.copy(c, str(dst), "base", 4, "pg/metrics.jsonl", ckpts=cks)
    open(vp, "w").write(old_csv)
    RU.copy(c, str(dst), "base", 4, "pg/metrics.jsonl", ckpts=cks)
    assert (dst / "record" / "base" / "reused_from.txt").exists() and not (dst / "record" / ".reuse_base.json").exists()
    chk = ["check", "--dst", str(dst), "--arm", "base", "--n_videos", "4", "--metrics_name", "pg/metrics.jsonl", "--vp_ckpt", str(ck), "--vp2_ckpt", str(ck)]
    assert RU.main(chk) == 0
    # 완료 표시만 남고 결과가 빠지면 check 실패, copy 도 성공으로 넘기지 않음
    os.rename(dst / "results" / "base" / "p3_s0.mp4", tmp_path / "moved.mp4")
    assert RU.main(chk) == 1
    with pytest.raises(SystemExit):
        RU.copy(c, str(dst), "base", 4, "pg/metrics.jsonl", ckpts=cks)
    # 진행 파일 없이 대상이 있으면 섞지 않음
    with pytest.raises(SystemExit):
        dst2 = tmp_path / "B12c"; shutil.copytree(os.path.join(c, "eval", "base"), dst2 / "eval" / "base")
        RU.copy(c, str(dst2), "base", 4, "pg/metrics.jsonl", ckpts=cks)


def test_reuse_train_ident(tmp_path):
    from utils_local.lora_train import train as T
    data = tmp_path / "data"; data.mkdir()
    torch.save({"latents": torch.zeros(2)}, data / "c1.pt")
    json.dump({"stems": ["c1"], "clips": ""}, open(data / "manifest.json", "w"))
    ck = tmp_path / "wan"; ck.mkdir(); (ck / "model_index.json").write_text("{}")
    ta = f"--loss base --ckpt '{ck}' --data '{data}' --steps 40"
    cond = str(tmp_path / "B9" / "c")
    _arm(cond, "base", [{"vjs": 1, "u": 1, "sa": 0.5, "pc": 0.5, "pc2": 3}] * 2)
    assert not RU.train_ident_ok(cond, "base", ta)                                   # conf.json 없음 → 아님
    json.dump({"ident": RU.current_ident(ta)}, open(os.path.join(cond, "record", "base", "conf.json"), "w"))
    assert RU.train_ident_ok(cond, "base", ta) and RU.train_ident_ok(cond, "base", "")
    torch.save({"latents": torch.ones(2)}, data / "c1.pt")                            # 같은 경로, latent 내용만 바뀜
    assert not RU.train_ident_ok(cond, "base", ta)


def test_pool_source_fingerprint(tmp_path, monkeypatch):
    from utils_local.jepa_reward import wan as W
    from utils_local.jepa_score import measure as M
    g = tmp_path / "gen"; g.mkdir(); v = tmp_path / "vjs"; v.mkdir()
    monkeypatch.setattr(W, "ckpt_fp", lambda ckpt, subs=None: "fpA")
    monkeypatch.setattr(M, "model_fingerprint", lambda k: {"model.safetensors": "m1"})
    with pytest.raises(SystemExit):
        P.check_pool_source("b11", str(g), str(v), "wan", "")                        # gen_conf 없음
    json.dump({"ckpt_fp": "fpA", "lora_sha": None}, open(g / "gen_conf.json", "w"))
    P.check_pool_source("b11", str(g), str(v), "wan", "")
    with pytest.raises(SystemExit):
        P.check_pool_source("b11", str(g), str(v), "wan", "vj")                      # source.json 없음
    json.dump({"model_fingerprint": {"model.safetensors": "m1"}}, open(v / "source.json", "w"))
    P.check_pool_source("b11", str(g), str(v), "wan", "vj")
    monkeypatch.setattr(W, "ckpt_fp", lambda ckpt, subs=None: "fpB")
    with pytest.raises(SystemExit):
        P.check_pool_source("b11", str(g), str(v), "wan", "vj")                      # Wan 가중치가 바뀜
    monkeypatch.setattr(W, "ckpt_fp", lambda ckpt, subs=None: "fpA")
    monkeypatch.setattr(M, "model_fingerprint", lambda k: {"model.safetensors": "m2"})
    with pytest.raises(SystemExit):
        P.check_pool_source("b11", str(g), str(v), "wan", "vj")                      # V-JEPA 가 바뀜


def test_b12_table_verdict_and_names(tmp_path):
    from utils_local.physical_aware import b12_table as T
    cond = str(tmp_path / "B12"); n = 8
    same = [{"vjs": 0.0, "u": 1.0, "sa": 0.6, "pc": 0.4, "pc2": 3} for _ in range(n)]
    _arm(cond, "baseline", same); _arm(cond, "base", same); _arm(cond, "videorepa", same)
    _arm(cond, "vjs_dpo", [{"vjs": 1.0 + i, "u": 1.0 + 0.1 * i, "sa": 0.6, "pc": 0.6 + 0.01 * i, "pc2": 4} for i in range(n)])
    assert T.main(["--cond_dir", cond, "--arms", "baseline,base,videorepa,vjs_dpo"]) == 0
    ev = os.path.join(cond, "eval")
    assert all(os.path.exists(os.path.join(ev, f"B12_{x}")) for x in ("table.csv", "table.json", "pairs.csv"))
    assert not any(f.startswith("B9_") for f in os.listdir(ev)) and not os.path.exists(os.path.join(ev, ".b12_table.tmp"))
    r = json.load(open(os.path.join(ev, "B12_table.json")))
    assert r["verdict"]["verdict"] == "예" and r["verdict"]["arm"] == "vjs_dpo"
    assert ("vjs_dpo", "videorepa") in {(x["arm"], x["ref"]) for x in r["comparisons"]}
    _arm(cond, "vjs_dpo", [{"vjs": 1.0, "u": 1.0, "sa": 0.6, "pc": 0.6, "pc2": 4} for _ in range(5)])
    for a in ("baseline", "base", "videorepa"):
        _arm(cond, a, same[:5])
    T.main(["--cond_dir", cond, "--arms", "baseline,base,videorepa,vjs_dpo"])
    assert json.load(open(os.path.join(ev, "B12_table.json")))["verdict"]["verdict"] == "판단 불가"   # 짝 5 < 6
