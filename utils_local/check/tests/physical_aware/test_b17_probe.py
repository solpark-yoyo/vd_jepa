"""B17 고정 probe 시험 (CPU, 가짜 transformer): L_FM·motion 값이 train.py 와 같은지, resume·설정 확인·표."""
import csv
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lora_train"))
from test_lora_train import FakeWan  # noqa: E402

from utils_local.lora_train import train as TR  # noqa: E402
from utils_local.physical_aware import b17_probe as P  # noqa: E402


class FakeWanPS(FakeWan):
    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
        return tuple(torch.cat([FakeWan.forward(self, hidden_states[i:i + 1], timestep[i:i + 1], encoder_hidden_states[i:i + 1])[0]
                                for i in range(len(hidden_states))]) for _ in [0])


@pytest.fixture
def env(tmp_path, monkeypatch):
    from utils_local.jepa_reward import wan
    monkeypatch.setattr(wan, "load_transformer", lambda ckpt, dev: FakeWan())
    d = tmp_path / "data"; d.mkdir()
    stems = ["c0", "c1", "c2"]
    g = torch.Generator().manual_seed(0)
    for s in stems:
        torch.save({"latents": torch.randn(48, 5, 16, 16, generator=g), "prompt_embeds": torch.randn(3, 4, generator=g).bfloat16(),
                    "caption": s, "stem": s, "T": 17, "H": 256, "W": 256}, d / f"{s}.pt")
    json.dump({"stems": stems, "T": 17, "H": 256, "W": 256, "clips": "none.csv"}, open(d / "manifest.json", "w"))
    ck = tmp_path / "ckpt"; (ck / "scheduler").mkdir(parents=True)
    json.dump({"flow_shift": 5.0}, open(ck / "scheduler" / "scheduler_config.json", "w"))
    return tmp_path, str(d), str(ck)


def _train(ck, data, out, loss, steps):
    assert TR.main(["--loss", loss, "--ckpt", ck, "--data", data, "--out", out, "--steps", str(steps), "--batch_size", "1", "--seed", "0",
                    "--device", "cpu"]) == 0
    return list(csv.DictReader(open(os.path.join(out, "train_log.csv"))))


def _fake_tr(lora=""):
    from types import SimpleNamespace
    from utils_local.lora_train import backbone as BB
    bk = BB.WanBackend(SimpleNamespace(ckpt="x", shift=5.0, lora_alpha=None))
    tr = FakeWan()
    for p in tr.parameters():
        p.requires_grad_(False)
    torch.manual_seed(0); bk.inject(tr, 16); tr.eval()
    P.set_lora(tr, lora, 16)
    return tr, bk


@pytest.mark.parametrize("loss", ["base", "pgml_loss"])
def test_values_equal_train_step1(env, loss):
    """train.py step 1 (LoRA up = 0 = 바탕 모델) 의 L_base·L_motion = probe 의 before 값 (같은 x0·ε·σ)."""
    tmp, data, ck = env
    log = _train(ck, data, str(tmp / loss), loss, 1)
    stems = json.load(open(os.path.join(data, "manifest.json")))["stems"]
    dl = [torch.load(os.path.join(data, s + ".pt"), weights_only=False) for s in stems]
    b = TR.make_batch(dl, 0, 1, 0, 5.0)
    tr, bk = _fake_tr("")
    c = torch.stack([dl[i]["prompt_embeds"] for i in b["idx"]]).to(torch.bfloat16)
    (l, m), = P.eval_batch(tr, bk, b["x0"], b["eps"], b["sig"], c, torch.device("cpu"), P.motion_fns())
    assert l == pytest.approx(float(log[0]["base"]), abs=2e-6)
    if loss == "pgml_loss":
        assert m["pgml_loss"] == pytest.approx(float(log[0]["aux"]), rel=1e-6, abs=1e-8)


def test_before_equals_plain_model(env):
    tr, bk = _fake_tr("")
    plain = FakeWan()
    x = torch.randn(2, 48, 5, 16, 16); t = torch.full((2, 5 * 8 * 8), 300.0); c = torch.randn(2, 3, 4)
    with torch.no_grad():
        assert torch.equal(tr(hidden_states=x, timestep=t, encoder_hidden_states=c)[0], plain(hidden_states=x, timestep=t, encoder_hidden_states=c)[0])


def test_sigma_grid_quantiles():
    s = P.sigma_grid(8, 5.0)
    u = (torch.arange(8) + 0.5) / 8
    assert torch.allclose(s, 5 * u / (1 + 4 * u)) and bool((s[1:] > s[:-1]).all())


def _models(tmp, lora):
    m = tmp / "models.csv"
    P._wcsv(str(m), P.MODEL_COLS, [{"key": "before", "loss": "before", "label": "x", "setting": "-", "source": "-", "lora": "", "conf": ""},
                                   {"key": "pgml_loss_tX", "loss": "pgml_loss", "label": "PGML", "setting": "s", "source": "B14", "lora": lora, "conf": ""}])
    return str(m)


def _probe(ck, data, models, rows, *extra, bs=4):
    return P.main(["probe", "--models", models, "--ckpt", ck, "--data", data, "--rows", rows, "--n_clips", "3", "--n_sigma", "3",
                   "--n_noise", "2", "--batch_size", str(bs), "--device", "cpu", *extra])


def _jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def test_probe_resume_report(env, monkeypatch):
    tmp, data, ck = env
    _train(ck, data, str(tmp / "lora"), "pgml_loss", 3)
    models = _models(tmp, str(tmp / "lora" / "lora.safetensors"))
    full, cut = str(tmp / "full"), str(tmp / "cut")
    assert _probe(ck, data, models, full) == 0
    assert _probe(ck, data, models, cut, "--stop_after_batches", "2") == 0
    assert len(_jl(os.path.join(cut, "before.jsonl"))) == 8 and not os.path.exists(os.path.join(cut, "pgml_loss_tX.jsonl"))
    with open(os.path.join(cut, "before.jsonl"), "a") as f:                # 끊겨 반쯤 쓴 줄
        f.write('{"ci": 2, "ni"')
    assert _probe(ck, data, models, cut) == 0
    for k in ("before", "pgml_loss_tX"):
        a = {P.ukey(r): r for r in _jl(os.path.join(full, k + ".jsonl"))}
        b = {P.ukey(r): r for r in _jl(os.path.join(cut, k + ".jsonl"))}
        assert len(a) == 18 and a.keys() == b.keys() and len(_jl(os.path.join(cut, k + ".jsonl"))) == 18
        for u in a:
            assert a[u]["L_FM"] == pytest.approx(b[u]["L_FM"], abs=1e-6)
    # after ≠ before (LoRA 를 실제로 불러옴), ε 는 σ 끼리 같고 model 끼리 같음
    a0 = {P.ukey(r): r for r in _jl(os.path.join(full, "before.jsonl"))}
    a1 = {P.ukey(r): r for r in _jl(os.path.join(full, "pgml_loss_tX.jsonl"))}
    assert any(abs(a0[u]["L_FM"] - a1[u]["L_FM"]) > 1e-7 for u in a0)
    # batch 크기에 값이 (거의) 안 바뀜 (표본끼리 독립인 가짜 model; FakeWan 은 prompt 평균을 batch 전체로 냄)
    from utils_local.jepa_reward import wan
    monkeypatch.setattr(wan, "load_transformer", lambda ckpt, dev: FakeWanPS())
    b1, b4 = str(tmp / "b1"), str(tmp / "b4")
    assert _probe(ck, data, models, b1, bs=1) == 0 and _probe(ck, data, models, b4, bs=4) == 0
    for k in ("before", "pgml_loss_tX"):
        c1 = {P.ukey(r): r for r in _jl(os.path.join(b1, k + ".jsonl"))}; c4 = {P.ukey(r): r for r in _jl(os.path.join(b4, k + ".jsonl"))}
        assert all(c1[u]["L_FM"] == pytest.approx(c4[u]["L_FM"], rel=1e-5) for u in c4)
        assert all(c1[u]["m_pgml_loss"] == pytest.approx(c4[u]["m_pgml_loss"], rel=1e-4, abs=1e-7) for u in c4)
    # 설정이 다르면 섞지 않고 멈춤
    with pytest.raises(SystemExit):
        _probe(ck, data, models, full, bs=2)
    with pytest.raises(SystemExit):
        _probe(ck, data, models, full, "--noise_base", "5")
    # 다 끝났으면 건너뜀 (transformer 도 안 읽음), status_only 는 끝남 0 / 남음 10 이고 아무것도 쓰지 않음
    assert _probe(ck, data, models, full) == 0
    assert _probe(ck, data, models, full, "--status_only", "1") == 0
    so = str(tmp / "so")
    assert _probe(ck, data, models, so, "--status_only", "1") == 10 and not os.path.exists(so)
    with open(os.path.join(cut, "before.jsonl"), "a") as f:
        f.write('{"ci": 2')
    sz = os.path.getsize(os.path.join(cut, "before.jsonl"))
    assert _probe(ck, data, models, cut, "--status_only", "1") == 0 and os.path.getsize(os.path.join(cut, "before.jsonl")) == sz
    assert _probe(ck, data, models, cut) == 0 and os.path.getsize(os.path.join(cut, "before.jsonl")) < sz     # writer 가 고침
    out = str(tmp / "eval" / "B17_probe")
    assert P.main(["report", "--models", models, "--rows", full, "--out", out]) == 0
    r = list(csv.DictReader(open(out + ".csv")))
    assert len(r) == 1 and r[0]["motion_term"] == "pgml_loss"
    fb = sum(v["L_FM"] for v in a0.values()) / 18; fa = sum(v["L_FM"] for v in a1.values()) / 18
    assert float(r[0]["L_FM_before"]) == pytest.approx(fb, abs=1e-6) and float(r[0]["L_FM_after"]) == pytest.approx(fa, abs=1e-6)
    ps = list(csv.DictReader(open(out + "_per_sigma.csv")))
    assert len(ps) == 3 and "↓" in open(out + ".md").read()
    tj = json.load(open(out + "_table.json"))["arms"][0]
    assert tj["L_FM"]["after"] == pytest.approx(fa) and tj["L_FM_down"] == (fa < fb)
    assert a0[(1, 1, 0)]["noise_seed"] == 17000 + 1000003 + 1
    # rows 만 있고 conf 가 없으면 / 유한하지 않은 값이 있으면 이어 하지 않고, 표도 만들지 않음
    import shutil
    nc = str(tmp / "noconf"); shutil.copytree(full, nc); os.remove(os.path.join(nc, "before.conf.json"))
    with pytest.raises(SystemExit):
        _probe(ck, data, models, nc)
    nf = str(tmp / "nonfinite"); shutil.copytree(full, nf)
    L_ = open(os.path.join(nf, "before.jsonl")).read().splitlines(); r0 = json.loads(L_[0]); r0["L_FM"] = float("nan")
    open(os.path.join(nf, "before.jsonl"), "w").write("\n".join([json.dumps(r0)] + L_[1:]) + "\n")
    with pytest.raises(SystemExit):
        _probe(ck, data, models, nf)
    with pytest.raises(SystemExit):
        P.main(["report", "--models", models, "--rows", nf, "--out", str(tmp / "x" / "t")])
    # 다른 LoRA 로 바뀐 models.csv 로는 표를 만들지 않음
    shutil.copy(str(tmp / "lora" / "lora.safetensors"), str(tmp / "l2.safetensors")); shutil.copy(str(tmp / "lora" / "lora.safetensors.json"), str(tmp / "l2.safetensors.json"))
    with pytest.raises(SystemExit):
        P.main(["report", "--models", _models(tmp, str(tmp / "l2.safetensors")), "--rows", full, "--out", out])
    models = _models(tmp, str(tmp / "lora" / "lora.safetensors"))
    # 덜 끝난 rows 로는 표를 만들지 않음
    with pytest.raises(SystemExit):
        P.main(["report", "--models", models, "--rows", str(tmp / "nothing"), "--out", out])


def test_lora_key_mismatch_stops(env, tmp_path):
    from safetensors.torch import save_file
    p = str(tmp_path / "bad.safetensors")
    save_file({"x.down.weight": torch.zeros(1)}, p)
    json.dump({"rank": 16}, open(p + ".json", "w"))
    tr, _ = _fake_tr("")
    with pytest.raises(SystemExit):
        P.set_lora(tr, p, 16)


def test_discover(env, tmp_path):
    tmp, data, ck = env
    root = tmp / "lc"
    h = P.train_data_hash(data)
    for loss, hp in (("base", "r16_steps40_clips8_x_t11111111"), ("aprx_vjs_loss", "r16_steps40_clips8_y_t22222222")):
        d = root / "ours" / P.BASE_MODEL / loss / "B9" / hp / "seed=0"; d.mkdir(parents=True)
        (d / "lora.safetensors").write_bytes(b"x")
        c = {"loss": loss, "rank": 16, "steps": 40, "lr": 1e-4, "data": "d:c0,c1", "ident": {"data": {"hash": h}}}
        json.dump({"conf": c}, open(d / "lora.safetensors.json", "w")); json.dump(c, open(d / "conf.json", "w"))
    rec = tmp / "rec"
    for i, t in enumerate(("aaaaaaaa", "bbbbbbbb")):                    # B14 같은 설정 두 판 → 늦은 것
        d = root / "ours" / P.BASE_MODEL / "pgml_loss" / "B14" / f"r16_t{t}" / "seed=0"; d.mkdir(parents=True)
        (d / "lora.safetensors").write_bytes(b"x")
        c = {"loss": "pgml_loss", "rank": 16, "steps": 40, "lr": 1e-4, "lambda0": 0.1, "lambda_mode": "sched", "data": "d:c0,c1",
             "ident": {"data": {"hash": h}}}
        json.dump({"conf": c}, open(d / "lora.safetensors.json", "w")); json.dump(c, open(d / "conf.json", "w"))
        os.utime(d / "conf.json", (1000 + i, 1000 + i))
        r = rec / f"pgml_loss_t{t}"; r.mkdir(parents=True)
        (r / "train_settings.txt").write_text(f"loss=pgml_loss\nlr=1e-4\nlambda_mode=sched\nlambda0=0.1\nmotion_src={t}\nlora_dir={d}\n")
    models, excl, stems = P.discover(str(root), str(rec), data, 2, require=("base", "pgml_loss"))
    assert stems == ["c0", "c1"]
    assert [m["key"] for m in models] == ["before", "base_t11111111", "pgml_loss_tbbbbbbbb", "aprx_vjs_loss_t22222222"]
    assert [m["label"] for m in models[1:]] == ["base", "PGML", "ours (aprx_vjs)"] and models[2]["setting"] == "λ0=0.1 (sched), lr=1e-4"
    assert len(excl) == 1 and "aaaaaaaa" in excl[0]["lora"]
    with pytest.raises(SystemExit):
        P.discover(str(root), str(rec), data, 2, require=("base", "videorepa"))   # 필수 arm 없음
    with pytest.raises(SystemExit):
        P.discover(str(root), str(rec), data, 3, require=())             # 학습 clip (c0,c1) ≠ probe clip → 모두 제외 → 비교 arm 0 개
    c = json.load(open(d / "conf.json")); c["ident"]["data"]["hash"] = "other"
    json.dump({"conf": c}, open(d / "lora.safetensors.json", "w"))
    with pytest.raises(SystemExit):
        P.discover(str(root), str(rec), data, 2, require=())             # 학습 latent ≠ 지금 latent
    with pytest.raises(SystemExit):
        P.discover(str(root), str(rec), data, 4)                           # manifest clip 3 개 < 4
