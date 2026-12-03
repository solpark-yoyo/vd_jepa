"""motive.finetune (CPU, 가짜 transformer): lora 이어 하기 = 한 번에 돈 것 (bitwise), full N=1 vs N=2 (gloo, replicate 경로) 같음,
다른 N 으로 이어 하기 (dcp), noise 가 global 자리에만 달림, done·conf 확인."""
import csv
import json
import os

import pytest
import torch
from safetensors.torch import load_file

from utils_local.motive import finetune as FT

FAKE = "utils_local.check.tests.motive.ft_fakes:make"


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("MOTIVE_FT_FACTORY", FAKE)
    monkeypatch.delenv("RANK", raising=False); monkeypatch.delenv("WORLD_SIZE", raising=False)
    lat = tmp_path / "lat"; lat.mkdir()
    g = torch.Generator().manual_seed(1)
    ids = [f"c{k}" for k in range(5)]
    for i in ids:
        torch.save({"latents": torch.randn(4, 2, 4, 4, generator=g), "prompt_embeds": torch.randn(3, 6, generator=g).to(torch.bfloat16),
                    "id": i, "caption": "x"}, lat / f"{i}.pt")
    sel = tmp_path / "selected.csv"
    with open(sel, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "rank"]); w.writerows([[i, k + 1] for k, i in enumerate(ids)])
    ck = tmp_path / "ckpt"; (ck / "scheduler").mkdir(parents=True)
    json.dump({"flow_shift": 3.0}, open(ck / "scheduler" / "scheduler_config.json", "w"))
    return tmp_path, lat, sel, ck


def argv(d, out, mode, n=1, extra=()):
    tmp, lat, sel, ck = d
    return ["--ckpt", str(ck), "--lat_dir", str(lat), "--selected", str(sel), "--out", str(tmp / out), "--log_dir", str(tmp / out / "rec"),
            "--mode", mode, "--lr", "1e-2", "--repeat", "3", "--global_batch", "2", "--seed", "0", "--num_gpus", str(n),
            "--save_every", "0", "--device", "cpu", "--save_dtype", "fp32", "--rank", "2"] + list(extra)


def log_losses(p):
    return [r["loss"] for r in csv.DictReader(open(p))]


def test_schedule_noise_pure():
    o1, o2 = FT.schedule(5, 3, 0), FT.schedule(5, 3, 0)
    assert o1 == o2 and sorted(o1) == sorted(list(range(5)) * 3) and o1 != FT.schedule(5, 3, 1)
    assert FT.n_steps(15, 2) == 8 and FT.n_steps(15, 2, 3) == 3 and FT.n_steps(16, 4) == 4
    for b, N in [(4, 2), (3, 2), (4, 4), (1, 2)]:
        got = sorted(sum((FT.rank_positions(b, r, N) for r in range(N)), []))
        assert got == list(range(b))
    e1, s1 = FT.sample_noise(0, 7, (4, 2, 4, 4), 3.0)
    _ = FT.sample_noise(0, 3, (4, 2, 4, 4), 3.0)                          # 다른 자리를 먼저 불러도 영향 없음
    e2, s2 = FT.sample_noise(0, 7, (4, 2, 4, 4), 3.0)
    assert torch.equal(e1, e2) and torch.equal(s1, s2)
    e3, s3 = FT.sample_noise(0, 8, (4, 2, 4, 4), 3.0)
    assert not torch.equal(e1, e3)
    g = torch.Generator().manual_seed(7); u = torch.rand(1, generator=g)   # 정의 그대로: u 먼저, 그 다음 ε
    assert torch.equal(s1, 3.0 * u / (1 + 2.0 * u)) and torch.equal(e1, torch.randn((4, 2, 4, 4), generator=g))


def test_lora_resume_bitwise(data):
    tmp = data[0]
    assert FT.main(argv(data, "a", "lora")) == 0
    assert FT.main(argv(data, "b", "lora", extra=["--stop_after", "3"])) == 0
    assert not (tmp / "b" / "done.json").exists() and (tmp / "b" / "resume" / "step_3" / "resume.json").exists()
    assert FT.main(argv(data, "b", "lora")) == 0
    A, B = load_file(tmp / "a" / "lora.safetensors"), load_file(tmp / "b" / "lora.safetensors")
    assert A.keys() == B.keys() and len(A) > 0
    assert all(torch.equal(A[k], B[k]) for k in A)
    assert any(float(A[k].abs().sum()) > 0 for k in A if ".up." in k)     # 실제로 학습됨 (up 이 0 에서 움직임)
    assert log_losses(tmp / "a" / "rec" / "train_log.csv") == log_losses(tmp / "b" / "rec" / "train_log.csv")
    assert len(log_losses(tmp / "a" / "rec" / "train_log.csv")) == 8
    meta = json.load(open(tmp / "a" / "lora.safetensors.json"))
    assert meta["conf"]["shift"] == 3.0 and meta["rank"] == 2
    # done 이 같은 conf → 아무것도 안 함; 다른 설정 → 멈춤
    assert FT.main(argv(data, "a", "lora")) == 0
    with pytest.raises(SystemExit):
        FT.main(argv(data, "a", "lora", extra=["--lr", "2e-2"]))


def _params(p):
    return load_file(os.path.join(p, "transformer", "diffusion_pytorch_model.safetensors"))


def test_full_n1_vs_n2_and_cross_n_resume(data):
    tmp = data[0]
    assert FT.main(argv(data, "f1", "full", 1)) == 0
    assert FT.main(argv(data, "f2", "full", 2)) == 0
    P1, P2 = _params(tmp / "f1"), _params(tmp / "f2")
    assert P1.keys() == P2.keys()
    init = FT.load_model("", "cpu").state_dict()
    assert any(float((P1[k] - init[k]).abs().max()) > 1e-4 for k in P1)   # 학습됨
    assert max(float((P1[k] - P2[k]).abs().max()) for k in P1) < 1e-6
    l1, l2 = log_losses(tmp / "f1" / "rec" / "train_log.csv"), log_losses(tmp / "f2" / "rec" / "train_log.csv")
    assert len(l1) == len(l2) == 8 and all(abs(float(x) - float(y)) < 1e-5 for x, y in zip(l1, l2))
    # N=2 로 3 step 뒤 멈춤 → N=1 로 이어 감 (dcp checkpoint 를 다른 N 으로 읽음)
    assert FT.main(argv(data, "f3", "full", 2, ["--stop_after", "3"])) == 0
    assert (tmp / "f3" / "resume" / "step_3" / "resume.json").exists()
    assert FT.main(argv(data, "f3", "full", 1)) == 0
    P3 = _params(tmp / "f3")
    assert max(float((P1[k] - P3[k]).abs().max()) for k in P1) < 1e-6
    assert json.load(open(tmp / "f3" / "done.json"))["step"] == 8


def test_save_every_keeps_last(data):
    tmp = data[0]
    assert FT.main(argv(data, "k", "lora", extra=["--save_every", "2", "--stop_after", "5"])) == 0
    steps = sorted(int(d[5:]) for d in os.listdir(tmp / "k" / "resume"))
    assert steps == [5]                                                   # 4 는 5 가 끝난 뒤 지움 (keep_ckpt 1)
    with pytest.raises(SystemExit):                                       # 다른 conf 로 이어 하기 → 멈춤
        FT.main(argv(data, "k", "lora", extra=["--save_every", "2", "--seed", "1"]))


def test_uneven_gb_relative_paths(data, monkeypatch):
    """GB = 3, N = 2 (나누어떨어지지 않음) = N = 1. N = 2 는 cwd 기준 상대 경로로 줌 (부모가 절대 경로로 바꿔 자식에 넘김)."""
    tmp = data[0]
    assert FT.main(argv(data, "u1", "full", 1, ["--global_batch", "3"])) == 0
    monkeypatch.chdir(tmp)
    rel = ["--ckpt", "ckpt", "--lat_dir", "lat", "--selected", "selected.csv", "--out", "u2", "--log_dir", "u2/rec"]
    a2 = argv(data, "u2", "full", 2, ["--global_batch", "3"])
    for k in range(0, len(rel), 2):
        a2[a2.index(rel[k]) + 1] = rel[k + 1]
    assert FT.main(a2) == 0
    P1, P2 = _params(tmp / "u1"), _params(tmp / "u2")
    assert max(float((P1[k] - P2[k]).abs().max()) for k in P1) < 1e-6
    assert len(log_losses(tmp / "u1" / "rec" / "train_log.csv")) == 5                  # ceil(15 / 3)
    assert FT.abs_argv(["--out", "x", "--lr", "1", "--lat_dir=y"]) == ["--out", os.path.abspath("x"), "--lr", "1", "--lat_dir=" + os.path.abspath("y")]


def test_latent_full_sha(data):
    """latent 중간 byte 가 바뀌면 (크기 같음) 끝난 결과를 쓰지 않고 멈춤 (앞뒤만 보는 지문이 아님)."""
    tmp, lat = data[0], data[1]
    big = lat / "c0.pt"
    torch.save({"latents": torch.zeros(4, 2, 64, 64), "prompt_embeds": torch.zeros(3, 6, dtype=torch.bfloat16)}, big)   # > 2 MiB
    assert FT.main(argv(data, "s", "lora", extra=["--max_steps", "1"])) == 0
    assert FT.main(argv(data, "s", "lora", extra=["--max_steps", "1"])) == 0             # 같음 → 아무것도 안 함
    b = bytearray(big.read_bytes()); mid = len(b) // 2; b[mid] ^= 0xFF
    st = os.stat(big); big.write_bytes(bytes(b))
    os.utime(big, ns=(st.st_atime_ns, st.st_mtime_ns))                                  # 크기·mtime·inode 같음 → cache 로는 못 잡음 (완료 확인은 다시 해시)
    with pytest.raises(SystemExit):
        FT.main(argv(data, "s", "lora", extra=["--max_steps", "1"]))


def test_done_files_sha_and_out_path(data, monkeypatch):
    """done.json 의 최종 가중치 sha256: 없거나 바뀌면 다시 학습하지 않고 멈춤; 출력은 허용 root 밖이면 멈춤 (Codex r3)."""
    tmp = data[0]
    assert FT.main(argv(data, "d", "lora", extra=["--max_steps", "1"])) == 0
    dj = json.load(open(tmp / "d" / "done.json"))
    assert set(dj["files_sha256"]) == {"lora.safetensors", "lora.safetensors.json"}
    assert FT.main(argv(data, "d", "lora", extra=["--max_steps", "1"])) == 0
    (tmp / "d" / "lora.safetensors").write_bytes(b"broken")
    with pytest.raises(SystemExit, match="sha256"):
        FT.main(argv(data, "d", "lora", extra=["--max_steps", "1"]))
    assert (tmp / "d" / "lora.safetensors").read_bytes() == b"broken"           # 다시 학습하지 않음
    monkeypatch.setenv("MOTIVE_ALLOW_OUT", str(tmp / "only"))
    with pytest.raises(SystemExit, match="밖"):
        FT.main(argv(data, "e", "lora", extra=["--max_steps", "1"]))


def test_outpath_rules(tmp_path, monkeypatch):
    """allow root: workdir 만 (finetune --out 은 + ckpt/lora_ckpt), MOTIVE_ALLOW_OUT 은 pytest 안 (PYTEST_CURRENT_TEST) 에서만 (Codex r4)."""
    from utils_local.motive import outpath as OP
    wd = os.path.join(OP.ROOT, "workdir", "x"); lc = os.path.join(OP.ROOT, "ckpt", "lora_ckpt", "x"); ck = os.path.join(OP.ROOT, "ckpt", "x")
    assert OP.check_out(wd) == wd and OP.check_out(lc, allow_ckpt=True) == lc
    for p, k in [(lc, False), (ck, True), (str(tmp_path / "zz"), False)]:
        monkeypatch.setenv("MOTIVE_ALLOW_OUT", str(tmp_path / "only"))
        with pytest.raises(SystemExit):
            OP.check_out(p, allow_ckpt=k)
    monkeypatch.setenv("MOTIVE_ALLOW_OUT", str(tmp_path))
    assert OP.check_out(str(tmp_path / "a"))
    monkeypatch.delenv("PYTEST_CURRENT_TEST")                                     # 실험 shell 에 env 가 새도 무시
    with pytest.raises(SystemExit):
        OP.check_out(str(tmp_path / "a"))


def test_symlink_under_out_and_ckpt_fp(data):
    """--out 아래 symlink (예: resume → 밖) → 멈춤; ckpt 지문 = 전체 sha256 (중간 byte 가 바뀌면 다른 conf)."""
    tmp, ck = data[0], data[3]
    (tmp / "s").mkdir(); (tmp / "elsewhere").mkdir()
    os.symlink(tmp / "elsewhere", tmp / "s" / "resume")
    with pytest.raises(SystemExit, match="symlink"):
        FT.main(argv(data, "s", "lora", extra=["--max_steps", "1"]))
    (ck / "transformer").mkdir()
    w = ck / "transformer" / "w.safetensors"; w.write_bytes(bytes(5 << 20))
    f1 = FT.ckpt_ident(str(ck))
    b = bytearray(w.read_bytes()); b[len(b) // 2] = 1; w.write_bytes(bytes(b))       # 앞뒤 1 MiB 는 같음
    assert FT.ckpt_ident(str(ck)) != f1
