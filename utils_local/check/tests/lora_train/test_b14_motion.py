"""B14 motion loss arm (pgml_loss · pgml_trans_loss · ours_trans_loss) 시험 (CPU, 가짜 transformer)."""
import csv
import json
import os

import pytest
import torch

from test_lora_train import FakeWan
from utils_local.lora_train import losses as L
from utils_local.lora_train import train as TR
from utils_local.lora_train.losses import motion as M
from utils_local.physical_aware import b5_losses as ML
from utils_local.physical_aware import b14_pgml_full as P

ARMS = ("pgml_loss", "pgml_trans_loss", "ours_trans_loss")
SRC = "/home/geonsoo/Desktop/Datasets/Parksol/vd_pgml/ori_vd_pgml_0/utils_local/motion_loss"


@pytest.fixture
def data16(tmp_path, monkeypatch):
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


def _run(ck, data, out, loss, *extra, steps=3, bs=1):
    return TR.main(["--loss", loss, "--ckpt", ck, "--data", data, "--out", out, "--steps", str(steps), "--batch_size", str(bs), "--seed", "0",
                    "--device", "cpu", *extra])


def _log(out):
    return list(csv.DictReader(open(os.path.join(out, "train_log.csv"))))


def test_registry_and_defaults():
    for n in ARMS:
        assert L.get(n).name == n
    a = TR.parser().parse_args(["--loss", "pgml_loss", "--ckpt", "x", "--data", "x", "--out", "x"])
    lo = L.get("pgml_loss")(a)
    assert lo.lambda_mode == "sched" and lo.lambda0 == 0.1
    assert lo.kwargs() == {"tau": 0.1, "detach_weights": False, "trans_kw": {}, "rot_kw": {"band": "hard"},
                           "scale_kw": {"u_min": 0.02, "ring_weight": "area"}}
    lo.sig = 0.3
    assert lo.lam(1.0, 1.0) == pytest.approx(0.1 * 0.7)                 # 주제 A lambda_s(t=300) = 0.1·(1 − 0.3)


@pytest.mark.skipif(not os.path.isdir(SRC), reason="주제 A 원본 없음")
def test_copies_identical_to_topic_a():
    a = open(os.path.join(SRC, "pgml_full.py")).read().replace("from utils_local.motion_loss.losses import",
                                                                "from utils_local.physical_aware.b5_losses import")
    b = open(P.__file__).read().split("\n", 2)[2]                       # 머리말 2 줄 뺌
    assert a == b
    a = open(os.path.join(SRC, "losses.py")).read()
    b = open(ML.__file__).read().split("\n", 2)[2]
    assert a == b


@pytest.mark.parametrize("arm", ARMS)
def test_aux_value_and_gradient_match_direct(arm):
    """surrogate = 주제 A 함수 (x̂0 = x_t − σ v) 그대로, θ gradient = autograd."""
    a = TR.parser().parse_args(["--loss", arm, "--ckpt", "x", "--data", "x", "--out", "x"])
    lo = L.get(arm)(a)
    g = torch.Generator().manual_seed(1)
    xt = torch.randn(1, 48, 5, 16, 16, generator=g)
    sd = torch.full((1, 1, 1, 1, 1), 0.4)
    w = torch.randn(1, 48, 5, 16, 16, generator=g).requires_grad_(True)
    v = 0.5 * w
    sur, val, extra = lo.aux({}, {"xt": xt, "sd": sd, "sig": torch.tensor([0.4])}, v)
    fn = {"pgml_loss": lambda V: P.pgml_motion_loss(V, components=("trans", "rot", "scale"), **M.pgml_kwargs()),
          "pgml_trans_loss": ML.pgml_translation_loss, "ours_trans_loss": ML.lpmc_translation_loss}[arm]
    w2 = w.detach().clone().requires_grad_(True)
    ref = fn(xt - sd * (0.5 * w2))["loss"]
    assert val == pytest.approx(float(ref), rel=1e-5, abs=1e-7)
    g1 = torch.autograd.grad(sur, w)[0]; g2 = torch.autograd.grad(ref, w2)[0]
    assert torch.allclose(g1, g2, rtol=1e-4, atol=1e-8) and float(g1.abs().sum()) > 0
    assert lo.lam(1.0, 1.0) == pytest.approx(0.1 * 0.6)


@pytest.mark.parametrize("arm", ARMS)
def test_train_logs_lambda_ref_and_resumes(data16, arm):
    tmp, data, ck = data16
    a, b = str(tmp / "full"), str(tmp / "cut")
    _run(ck, data, a, arm)
    _run(ck, data, b, arm, "--stop_after", "1")
    assert len(_log(b)) == 1 and not os.path.exists(os.path.join(b, "lora.safetensors"))
    _run(ck, data, b, arm)
    from safetensors.torch import load_file
    x, y = load_file(os.path.join(a, "lora.safetensors")), load_file(os.path.join(b, "lora.safetensors"))
    assert all(torch.allclose(x[k], y[k], atol=1e-6) for k in x)
    rows = _log(a)
    assert [r["step"] for r in rows] == ["1", "2", "3"]
    for r in rows:
        sig = float(r["sigma"]); lam = float(r["lambda"])
        assert lam == pytest.approx(0.1 * (1 - sig), abs=1e-4)          # sigma 는 소수 3 자리로 기록
        ex = dict(kv.split("=", 1) for kv in r["aux_extra"].split(";"))
        assert float(ex["d"]) == pytest.approx(float(r["aux"]) - float(ex["ref"]), abs=1e-5)
        assert float(r["total"]) == pytest.approx(float(r["base"]) + lam * float(r["aux"]), abs=1e-4)
    ex1 = dict(kv.split("=", 1) for kv in rows[0]["aux_extra"].split(";"))
    assert abs(float(ex1["d"])) < 1e-6                                   # step 1: LoRA up = 0 → 바탕 모델과 같음
    assert json.load(open(os.path.join(a, "conf.json")))["motion_space"] == "latent_x0hat"
    with pytest.raises(SystemExit):
        _run(ck, data, a, arm, "--lambda0", "0.2")                       # 설정이 다르면 멈춤


def test_ref_restores_lora_scale(data16):
    tmp, data, ck = data16
    out = str(tmp / "o")
    _run(ck, data, out, "pgml_trans_loss", "--motion_ref", "0", steps=2)
    _run(ck, data, str(tmp / "o2"), "pgml_trans_loss", steps=2)          # ref 를 켜도 학습 결과 (LoRA) 는 같음
    from safetensors.torch import load_file
    x, y = load_file(os.path.join(out, "lora.safetensors")), load_file(os.path.join(str(tmp / "o2"), "lora.safetensors"))
    assert all(torch.allclose(x[k], y[k], atol=1e-6) for k in x)


def test_report_loss_and_table(tmp_path):
    from utils_local.physical_aware import b14_report as BR
    log = tmp_path / "train_log.csv"
    with open(log, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step", "sigma", "total", "base", "aux", "lambda", "aux_extra"])
        for s in range(1, 21):
            w.writerow([s, "0.500", 1.0, 0.9, 1.0 - 0.01 * s, 0.05, f"ref=1.0;d={-0.01 * (s - 1):.4f}"])
    r = BR.loss_check(str(log), 0.1, 20)
    assert r["k"] == 2 and r["decreased_raw"] and r["decreased_d"] and r["first"]["d"] == pytest.approx(-0.005)
    with pytest.raises(SystemExit):
        BR.loss_check(str(log), 0.1, 40)                                   # 예정 step 수보다 짧은 log
    rows_ = open(log).read().splitlines(); open(log, "w").write("\n".join(rows_[:5] + rows_[6:]) + "\n")
    with pytest.raises(SystemExit):
        BR.loss_check(str(log), 0.1)                                       # 빠진 step



def test_trainer_log_truncated_on_resume(data16):
    """log 줄을 쓴 뒤·resume.pt 저장 전에 끊긴 경우 (resume.pt step < log 마지막 step) → 뒤 줄을 지우고 다시 해서 1..N 이 이어짐."""
    tmp, data, ck = data16
    out = str(tmp / "o")
    _run(ck, data, out, "pgml_trans_loss", "--stop_after", "2")
    st = torch.load(os.path.join(out, "resume.pt"), weights_only=False)
    _run(ck, data, str(tmp / "o1"), "pgml_trans_loss", "--stop_after", "1")
    os.replace(os.path.join(str(tmp / "o1"), "resume.pt"), os.path.join(out, "resume.pt"))   # resume.pt 를 step 1 로 되돌림 (log 는 2 줄)
    _run(ck, data, out, "pgml_trans_loss")
    assert [r["step"] for r in _log(out)] == ["1", "2", "3"] and st["step"] == 2


def test_same_cond(tmp_path):
    from utils_local.physical_aware import b14_report as BR

    def mk(name, nfe=20, cap="c"):
        d = tmp_path / "eval" / name; d.mkdir(parents=True)
        rec = tmp_path / "record" / name; (rec / "gen").mkdir(parents=True); (rec / "videophy").mkdir()
        json.dump({k: 1 for k in BR.GEN_KEYS} | {"nfe": nfe}, open(rec / "gen" / "gen_conf.json", "w"))
        for b in ("videophy", "videophy2"):
            json.dump({"ckpt": {"path": b, "files": "x"}}, open(rec / "videophy" / f"{b}_fingerprint.json", "w"))
            open(d / f"{b}_per_video.csv", "w").write(f"video,caption,sa,pc\np00_s42.mp4,{cap},0.1,0.2\n")
        return str(d)
    a, b = mk("a"), mk("b")
    BR.same_cond([a, b])
    with pytest.raises(SystemExit):
        BR.same_cond([a, mk("c", nfe=50)])
    with pytest.raises(SystemExit):
        BR.same_cond([a, mk("d", cap="other")])
