"""--lazy_data 1 경로 (64,000 clip 용) 시험 (CPU, 가짜 작은 model, tmp_path 만 씀). 틀은 test_backends_e2e_cpu.py 의 Env·B18Env 를 그대로 씀.

확인: lazy = eager 같은 LoRA, 기본 경로 conf 그대로, 1 epoch 에 모든 clip 정확히 한 번, 끊고 이어도 같은 결과, RAM 캐시 크기 제한, 빠른 지문,
     motion sched batch > 1 의 λ_i, repa teacher 디스크 읽기, shard 합치기 (aux_data·cogvideox prep), infonce clean feature 디스크 cache."""
import csv
import json
import os
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from utils_local.check.tests.lora_train import test_backends_e2e_cpu as E
from utils_local.jepa_reward import aux_data as AD
from utils_local.jepa_reward import wan
from utils_local.lora_train import cogvideox as CG
from utils_local.lora_train import lazy_data as LD
from utils_local.lora_train import train as TR
from utils_local.lora_train.losses import motion as MO
from utils_local.lora_train.losses import repa as R
from utils_local.lora_train.losses.vjs_infonce import VjsInfoNCELoss
from utils_local.physical_aware import b18_train as B18

LAZY = ("--lazy_data", "1")


@pytest.fixture(autouse=True)
def _no_plot(monkeypatch):
    from utils_local.jepa_reward import plot_loss
    monkeypatch.setattr(plot_loss, "plot", lambda *a, **k: None)


def _conf(out):
    return json.load(open(os.path.join(out, "conf.json")))


def _lora(env, out):
    return E._load(os.path.join(out, env.lora_name))


# ---------------------------------------------------------------- lazy = eager
@pytest.mark.parametrize("bb", E.BACKBONES)
@pytest.mark.parametrize("loss", ("base", "vjs_rw", "repa"))
def test_lazy_equals_eager(bb, loss, tmp_path, monkeypatch):
    env = E.Env(bb, tmp_path, monkeypatch, n=4)
    if loss == "repa":
        env.patch_teacher()
    a, b = str(tmp_path / "eager"), str(tmp_path / "lazy")
    assert env.run(loss, a) == 0 and env.run(loss, b, *LAZY, "--lazy_cache", "2") == 0
    E.assert_same_lora(_lora(env, a), _lora(env, b))
    ra, rb = E._log(a), E._log(b)
    assert [(r["clips"], r["sigma"], r["total"]) for r in ra] == [(r["clips"], r["sigma"], r["total"]) for r in rb]


def test_default_conf_has_no_lazy_keys_and_full_content_hash(tmp_path, monkeypatch):
    """--lazy_data 0 의 conf = 옛 판과 같은 key·값 (끝난 LoRA 를 그대로 씀)."""
    env = E.Env("wan", tmp_path, monkeypatch)
    out = str(tmp_path / "o")
    assert env.run("base", out) == 0
    c = _conf(out)
    assert set(c) == {"loss", "steps", "batch_size", "lr", "rank", "seed", "ckpt", "data", "shift", "ident"}
    assert c["data"] == "data:c0,c1,c2" and set(c["ident"]["data"]) == {"path", "hash"}
    lat = [[s, {"sha256": E.hashlib.sha256(open(os.path.join(env.data, s + ".pt"), "rb").read()).hexdigest()[:16]}] for s in env.stems]
    assert c["ident"]["data"]["hash"] == TR._h([lat, {}, None, None])


def test_lazy_conf_is_small_and_uses_quick_fingerprint(tmp_path, monkeypatch):
    env = E.Env("wan", tmp_path, monkeypatch, n=4)
    out = str(tmp_path / "o")
    assert env.run("vjs_rw", out, *LAZY) == 0
    c = _conf(out)
    assert "c0" not in c["data"] and c["lazy_data"] == 1 and c["ident"]["data"]["fp"] == LD.FP_KIND
    assert "rw_weights" not in c and c["rw_weights_n"] == 3
    # 지문은 앞뒤 1 MiB·크기·이름만 읽음: 파일을 통째로 읽지 않음
    big = tmp_path / "big.pt"
    big.write_bytes(b"a" * (3 << 20))
    fp0 = LD.quick_ids(str(tmp_path), ["big"])[0]
    raw = bytearray(big.read_bytes()); raw[(3 << 20) // 2] = 98; big.write_bytes(bytes(raw))
    assert LD.quick_ids(str(tmp_path), ["big"])[0] == fp0                # 가운데만 바뀜 = 같은 지문 (의도한 근사)
    raw[0] = 98; big.write_bytes(bytes(raw))
    assert LD.quick_ids(str(tmp_path), ["big"])[0] != fp0
    with pytest.raises(SystemExit):
        LD.quick_ids(str(tmp_path), ["none"])


def test_lazy_refuses_changed_latent_on_resume(tmp_path, monkeypatch):
    env = E.Env("wan", tmp_path, monkeypatch, n=4)
    out = str(tmp_path / "o")
    assert env.run("base", out, *LAZY, stop_after=2) == 0
    p = os.path.join(env.data, "c1.pt"); d = torch.load(p); d["latents"] = d["latents"] + 1; torch.save(d, p)
    with pytest.raises(SystemExit):
        env.run("base", out, *LAZY)


# ---------------------------------------------------------------- 캐시 크기
def test_lazy_clips_cache_is_bounded(tmp_path):
    for i in range(6):
        torch.save({"latents": torch.full((2,), float(i))}, tmp_path / f"s{i}.pt")
    c = LD.LazyClips(str(tmp_path), [f"s{i}" for i in range(6)], cache=2)
    assert len(c) == 6 and float(c[-1]["latents"][0]) == 5.0 and float(c[0]["latents"][0]) == 0.0
    for i in range(6):
        assert float(c[i]["latents"][0]) == i and len(c.lru.d) <= 2
    n = c.lru.n_loads
    c[5]; assert c.lru.n_loads == n                                      # 캐시에서
    with pytest.raises(IndexError):
        c[6]
    v = LD.ClipView(c, [4, 1], "latents", lambda x: x + 1)
    assert len(v) == 2 and float(v[1][0]) == 2.0


def test_training_never_holds_all_clips(tmp_path, monkeypatch):
    env = E.Env("wan", tmp_path, monkeypatch, n=6)
    seen, orig = [], LD.LazyClips.__getitem__

    def spy(self, i):
        r = orig(self, i); seen.append(len(self.lru.d)); return r
    monkeypatch.setattr(LD.LazyClips, "__getitem__", spy)
    assert env.run("base", str(tmp_path / "o"), *LAZY, "--lazy_cache", "2", bs=2) == 0
    assert seen and max(seen) <= 2


# ---------------------------------------------------------------- 1 epoch
@pytest.mark.parametrize("n,bs,want", [(5, 2, 3), (6, 2, 3), (7, 3, 3)])
def test_epoch_batches_cover_every_clip_exactly_once(n, bs, want):
    got = [i for s in range(want) for i in LD.epoch_batch(n, s, bs, 3)]
    assert sorted(got) == list(range(n)) and LD.steps_per_epoch(n, bs) == want
    assert [LD.epoch_batch(n, s, bs, 3) for s in range(want)] == [LD.epoch_batch(n, s, bs, 3) for s in range(want)]


@pytest.mark.parametrize("bb", E.BACKBONES)
def test_one_epoch_trains_each_clip_once_and_records_steps(bb, tmp_path, monkeypatch):
    env = E.Env(bb, tmp_path, monkeypatch, n=5)
    out = str(tmp_path / "o")
    assert env.run("base", out, *LAZY, "--epochs", "1", steps=99, bs=2) == 0
    rows = E._log(out)
    assert len(rows) == 3 and _conf(out)["steps"] == 3 and _conf(out)["epochs"] == 1
    assert Counter(s for r in rows for s in r["clips"].split()) == Counter(env.stems)
    if bb == "cogvideox":
        assert _conf(out)["optim"]["total"] == 3                        # 공식 lr schedule 의 총 step 도 계산한 값


def test_epoch_resume_gives_same_result(tmp_path, monkeypatch):
    env = E.Env("wan", tmp_path, monkeypatch, n=5)
    a, b = str(tmp_path / "full"), str(tmp_path / "cut")
    ep = (*LAZY, "--epochs", "1")
    assert env.run("base", a, *ep, bs=2) == 0
    assert env.run("base", b, *ep, bs=2, stop_after=1) == 0 and len(E._log(b)) == 1
    assert env.run("base", b, *ep, bs=2) == 0
    E.assert_same_lora(_lora(env, a), _lora(env, b))
    assert [r["clips"] for r in E._log(a)] == [r["clips"] for r in E._log(b)]


def test_epochs_requires_lazy(tmp_path, monkeypatch):
    env = E.Env("wan", tmp_path, monkeypatch)
    with pytest.raises(SystemExit):
        env.run("base", str(tmp_path / "o"), "--epochs", "1")


# ---------------------------------------------------------------- motion sched batch > 1
@pytest.mark.parametrize("arm", E.MOTION)
def test_motion_sched_batch_gradient_is_per_sample_lambda(arm, monkeypatch):
    base = {"pgml_loss": MO.PgmlLoss, "pgml_trans_loss": MO.PgmlTransLoss, "ours_trans_loss": MO.OursTransLoss}[arm]
    monkeypatch.setattr(base, "fn", staticmethod(lambda V, **k: (lambda p: {"loss": p.mean(), "per_video": p})((V ** 2).mean(dim=(1, 2, 3, 4)))))
    a = SimpleNamespace(lambda_mode="sched", lambda0=0.1, batch_size=2, motion_ref=0, loss=arm, lazy_data=1)
    lo = TR.loss_class(a)(a)
    assert lo.a.batch_size == 2 and lo.conf()["lambda_sched"].startswith("per_sample")
    sig = torch.tensor([0.2, 0.7])
    x = torch.randn(2, 4, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    v = torch.zeros_like(x).requires_grad_(True)
    b = {"xt": x, "sd": sig.view(-1, 1, 1, 1, 1), "sig": sig}
    sur, val, _ = lo.aux({"bk": None}, b, v)
    lam = lo.lam(1.0, 1.0)
    got = torch.autograd.grad(lam * sur, v)[0]
    v2 = torch.zeros_like(x).requires_grad_(True)
    per = ((x - b["sd"] * v2) ** 2).mean(dim=(1, 2, 3, 4))
    want = torch.autograd.grad((0.1 * (1 - sig) * per).mean(), v2)[0]
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-8) and lam == pytest.approx(0.1 * (1 - float(sig.mean())))
    assert lam * val == pytest.approx(float((0.1 * (1 - sig) * per).mean()), rel=1e-5)


def test_motion_sched_batch1_keeps_original_class():
    a = SimpleNamespace(lambda_mode=None, lambda0=None, batch_size=1, motion_ref=0, loss="pgml_trans_loss", lazy_data=1)
    assert TR.loss_class(a) is MO.PgmlTransLoss and "lambda_sched" not in MO.PgmlTransLoss(a).conf()


def test_motion_sched_batch2_still_stops_without_lazy(tmp_path, monkeypatch):
    env = E.Env("wan", tmp_path, monkeypatch, hw=16, n=4)
    with pytest.raises(SystemExit):
        env.run("pgml_trans_loss", str(tmp_path / "o"), bs=2)


@pytest.mark.parametrize("bb", ("wan", "cogvideox"))
def test_motion_sched_batch2_e2e(bb, tmp_path, monkeypatch):
    env = E.Env(bb, tmp_path, monkeypatch, hw=16, n=4)
    out = str(tmp_path / "o")
    assert env.run("pgml_trans_loss", out, *LAZY, bs=2) == 0
    for r in E._log(out):
        if bb == "wan":                                                  # log 의 sigma 는 3 자리로 반올림
            s = [float(x) for x in r["sigma"].split()]
            assert len(s) == 2 and float(r["lambda"]) == pytest.approx(0.1 * (1 - sum(s) / 2), abs=2e-3)
        assert E._fin(r["aux"]) and float(r["gnorm_aux"]) > 0


# ---------------------------------------------------------------- repa teacher
def test_repa_teacher_read_from_disk_when_lazy(tmp_path, monkeypatch):
    class FakeT:
        dim = 3

        def __init__(self, *a):
            pass

        def __call__(self, x):
            return x.mean(dim=(1, 2, 3, 4), keepdim=False)[:, None, None].repeat(1, 2, 3)
    monkeypatch.setattr(R, "Teacher", FakeT)
    stems = [f"s{i}" for i in range(5)]
    reader = lambda p, T, H, W: torch.full((T, 3, H, W), float(p))
    kw = dict(batch_size=2, reader=reader, px=32)
    args = ("VideoMAEv2", "x", stems, {s: str(i) for i, s in enumerate(stems)}, str(tmp_path / "c"), 5, 64, 64, 1, torch.device("cpu"))
    eager, dim = R.cache_teacher(*args, **kw)
    lazy, dim2 = R.cache_teacher(*args, lazy_cache=2, **kw)             # 이미 있는 cache 를 그대로 읽음
    assert isinstance(eager, dict) and isinstance(lazy, LD.LazyTeacher) and dim == dim2 == 3
    for s in stems:
        assert torch.equal(lazy[s], eager[s]) and len(lazy.lru.d) <= 2
    fresh, _ = R.cache_teacher(*args[:4], str(tmp_path / "c2"), *args[5:], lazy_cache=2, **kw)     # 새로 계산해도 manifest 를 끝에 씀
    assert set(json.load(open(tmp_path / "c2" / "manifest.json"))) == set(stems) and torch.equal(fresh["s3"], eager["s3"])


# ---------------------------------------------------------------- shard 합치기
class AuxEnv:
    def __init__(self, tmp, mon, short=()):
        self.tmp, self.short = tmp, set(short)
        self.ck = str(tmp / "ck"); os.makedirs(self.ck)
        self.rows = [(f"v/c{i}.mp4", f"cap {i}") for i in range(5)]
        self.csv = str(tmp / "clips.csv")
        with open(self.csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["path", "caption"]); w.writerows(self.rows)
        self.encoded = []
        mon.setattr(AD, "read_clip", lambda p, T, H, W: None if os.path.basename(p)[:-4] in self.short else torch.ones(T, 3, H, W))

        def mk(a):
            def enc(x, cap):
                self.encoded.append(cap)
                return torch.full((4, 2, 2, 2), float(cap.split()[-1])), torch.ones(3, 4)
            return enc
        mon.setattr(AD, "make_encoder", mk)

    def run(self, out, *extra):
        return AD.main(["--ckpt", self.ck, "--clips", self.csv, "--out", str(self.tmp / out), "--root", str(self.tmp), "--T", "5", *extra])


def test_aux_shards_then_merge_equals_single_run(tmp_path, monkeypatch):
    env = AuxEnv(tmp_path, monkeypatch)
    assert env.run("one") == 0
    m1 = json.load(open(tmp_path / "one" / "manifest.json"))
    env.encoded.clear()
    assert env.run("sh", "--num_shards", "2", "--shard_id", "0") == 0
    assert sorted(env.encoded) == ["cap 0", "cap 2", "cap 4"] and not (tmp_path / "sh" / "manifest.json").exists()
    with pytest.raises(SystemExit):                                      # shard 1 이 아직 → 멈춤, manifest 없음
        env.run("sh", "--merge_only", "1")
    assert not (tmp_path / "sh" / "manifest.json").exists()
    assert env.run("sh", "--num_shards", "2", "--shard_id", "1") == 0
    assert env.run("sh", "--merge_only", "1") == 0
    m2 = json.load(open(tmp_path / "sh" / "manifest.json"))
    assert m2["stems"] == m1["stems"] == [f"c{i}" for i in range(5)] and m2["src"] == m1["src"] and m2["model_id"] == m1["model_id"]
    for s in m1["stems"]:
        a, b = torch.load(tmp_path / "one" / f"{s}.pt"), torch.load(tmp_path / "sh" / f"{s}.pt")
        assert torch.equal(a["latents"], b["latents"]) and a["caption"] == b["caption"]


def test_aux_done_does_not_load_finished_pt(tmp_path, monkeypatch):
    env = AuxEnv(tmp_path, monkeypatch)
    assert env.run("o") == 0
    env.encoded.clear()
    monkeypatch.setattr(AD.torch, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("끝난 .pt 를 읽음")))
    assert env.run("o") == 0 and env.encoded == []


def test_aux_old_pt_without_meta_still_counts_as_done(tmp_path, monkeypatch):
    env = AuxEnv(tmp_path, monkeypatch)
    assert env.run("o") == 0
    for f in os.listdir(tmp_path / "o" / "_meta"):
        os.remove(tmp_path / "o" / "_meta" / f)
    env.encoded.clear()
    assert env.run("o") == 0 and env.encoded == [] and len(os.listdir(tmp_path / "o" / "_meta")) == 5


def test_aux_merge_leaves_out_short_clips(tmp_path, monkeypatch):
    env = AuxEnv(tmp_path, monkeypatch, short={"c2"})
    assert env.run("sh", "--num_shards", "2", "--shard_id", "0") == 0 and env.run("sh", "--num_shards", "2", "--shard_id", "1") == 0
    n = len(env.encoded)
    assert env.run("sh", "--num_shards", "2", "--shard_id", "0") == 0 and len(env.encoded) == n     # 다시 돌아도 부족한 clip 을 다시 읽지 않음
    assert env.run("sh", "--merge_only", "1") == 0
    assert json.load(open(tmp_path / "sh" / "manifest.json"))["stems"] == ["c0", "c1", "c3", "c4"]


def test_shard_args_checked(tmp_path, monkeypatch):
    env = AuxEnv(tmp_path, monkeypatch)
    with pytest.raises(SystemExit):
        env.run("o", "--num_shards", "2", "--shard_id", "2")


def test_cog_prep_shards_then_merge(tmp_path, monkeypatch):
    env = AuxEnv(tmp_path, monkeypatch)
    monkeypatch.setattr(wan, "ckpt_fp", lambda *a, **k: "fp")
    monkeypatch.setattr(CG, "read_clip", lambda p, T, H, W: torch.ones(T, 3, H, W))
    calls = []

    def mk(a):
        def enc(xs, caps, stems):
            calls.extend(stems)
            return torch.ones(len(xs), 16, 3, 4, 4), torch.ones(len(xs), 5, 8).bfloat16()
        return enc
    monkeypatch.setattr(CG, "make_encoder", mk)

    def run(out, *x):
        return CG.main(["prep", "--ckpt", env.ck, "--clips", env.csv, "--out", str(tmp_path / out), "--root", str(tmp_path), "--T", "9", "--H", "32", "--W", "32", *x])
    assert run("c", "--num_shards", "2", "--shard_id", "1") == 0
    assert sorted(calls) == ["c1", "c3"] and not (tmp_path / "c" / "manifest.json").exists()
    with pytest.raises(SystemExit):
        run("c", "--merge_only", "1")
    assert run("c", "--num_shards", "2", "--shard_id", "0") == 0 and run("c", "--merge_only", "1") == 0
    m = json.load(open(tmp_path / "c" / "manifest.json"))
    assert m["stems"] == [f"c{i}" for i in range(5)] and m["backbone"] == "cogvideox" and set(m["src"]) == set(m["stems"])
    calls.clear()
    monkeypatch.setattr(CG.torch, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("끝난 .pt 를 읽음")))
    assert run("c") == 0 and calls == []                                 # 기본 실행도 기록으로 건너뜀


# ---------------------------------------------------------------- vjs_infonce
@pytest.mark.parametrize("bb", E.BACKBONES)
def test_infonce_lazy_equals_eager_and_caches_on_disk(bb, tmp_path, monkeypatch):
    env = E.B18Env(bb, tmp_path, monkeypatch)
    a, b = str(tmp_path / "eager"), str(tmp_path / "lazy")
    assert env.run("vjs_infonce", a) == 0
    n, orig = [], VjsInfoNCELoss.clean_feats
    monkeypatch.setattr(VjsInfoNCELoss, "clean_feats", lambda s, lat, dev: (n.append(len(lat)), orig(s, lat, dev))[1])
    at_load = []
    if bb == "cogvideox":
        olt = CG.load_tr
        monkeypatch.setattr(CG, "load_tr", lambda ck, dev: (at_load.append(len(n)), olt(ck, dev))[1])
    else:
        olt = wan.load_transformer
        monkeypatch.setattr(wan, "load_transformer", lambda ck, dev: (at_load.append(len(n)), olt(ck, dev))[1])
    assert env.run("vjs_infonce", b, *LAZY, "--lazy_cache", "2") == 0
    assert at_load == [0]                                                # 시작할 때 clean feature 를 계산하지 않음
    E.assert_same_lora(_lora(env, a), _lora(env, b))
    assert [r["total"] for r in E._log(a)] == [r["total"] for r in E._log(b)]
    files = sorted(os.listdir(os.path.join(b, "clean_feats")))
    assert files and len(files) == len(n) and not any(".tmp" in f for f in files)   # clip 마다 한 번만 계산
    assert not os.path.exists(os.path.join(b, "clean_feats.pt"))


def test_infonce_clean_feature_reused_and_recomputed_on_other_input(tmp_path, monkeypatch):
    env = E.B18Env("wan", tmp_path, monkeypatch)
    out = str(tmp_path / "o")
    assert env.run("vjs_infonce", out, *LAZY, stop_after=2) == 0
    n, orig = [], VjsInfoNCELoss.clean_feats
    monkeypatch.setattr(VjsInfoNCELoss, "clean_feats", lambda s, lat, dev: (n.append(1), orig(s, lat, dev))[1])
    have = set(os.listdir(os.path.join(out, "clean_feats")))
    assert env.run("vjs_infonce", out, *LAZY) == 0
    assert len(n) == len(set(os.listdir(os.path.join(out, "clean_feats"))) - have)      # 이어 할 때 있는 것은 다시 계산하지 않음


def test_clean_feats_recomputed_when_fingerprint_differs(tmp_path):
    from utils_local.lora_train.losses.vjs_infonce import CleanFeats
    calls = []

    class Fake:
        def clean_feats(self, lat, dev):
            calls.append(1)
            return torch.ones(1, 3) * len(calls)
    lat = [torch.zeros(4, 5, 8, 8)]
    mk = lambda fp: CleanFeats(Fake(), lat, ["a"], str(tmp_path), fp, torch.device("cpu"))
    z = mk("fp1")[[0]]
    assert len(calls) == 1 and z.shape == (1, 3) and mk("fp1")[:0].shape == (0, 3)
    assert torch.equal(mk("fp1")[[0]], z) and len(calls) == 1             # 디스크에서 다시 읽음
    assert float(mk("fp2")[[0]][0, 0]) == 2.0 and len(calls) == 2         # 다른 입력의 feature 는 쓰지 않음
    assert os.listdir(tmp_path) == ["a.pt"]


def test_infonce_bank_is_fixed_subset_and_epoch_covers_positives(tmp_path, monkeypatch):
    s1, s2 = B18.bank_ids(50, 8, 3), B18.bank_ids(50, 8, 3)
    assert s1 == s2 and len(s1) == 8 and B18.bank_ids(5, 256, 3) == set(range(5))
    pos = [torch.zeros(4, 5, 8, 8)] * 50
    for step in range(3):
        b = B18.make_batch(pos, 4, step, 3, 1, 3, 5.0, bank_set=s1)
        assert set(b["bank"]) == s1 and len(b["neg_ids"]) == 1
    env = E.B18Env("wan", tmp_path, monkeypatch)
    out = str(tmp_path / "o")
    assert env.run("vjs_infonce", out, *LAZY, "--epochs", "1", steps=99) == 0
    rows = E._log(out)
    assert len(rows) == 2 and _conf(out)["steps"] == 2 and _conf(out)["pos"]["n"] == 3 and "c0" not in json.dumps(_conf(out)["pos"])
    assert Counter(s for r in rows for s in r["clips"].split("|")[0].split()) == Counter(["c0", "c1", "c2"])
    assert all(r["clips"].split("|")[1].split() == ["c3"] for r in rows)
