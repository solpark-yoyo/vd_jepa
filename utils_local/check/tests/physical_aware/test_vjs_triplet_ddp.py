"""VJS triplet multi-GPU (2026-11-27) CPU 시험: gloo 2 process 에서 (그룹·영상) 단위를 나눠 계산한 LoRA gradient (gather_fill + SUM all-reduce)
가 1 process 계산과 같음 (그룹 손실·DPO 가중), 그리고 encode 조각 합치기 (_load_merged·_merge_parts) 가 N 과 무관."""
import json
import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

from utils_local.physical_aware import vjs_group_train as GT
from utils_local.physical_aware import vjs_triplet_ddp as DDP


def _model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Linear(6, 1, bias=False)


def _errs(m, x):                      # 가짜 "오차" = (모델 출력)^2 평균, 단위마다
    return (m(x).squeeze(-1) ** 2)


def _ref_grad(x, vjs):
    m = _model(); e = _errs(m, x); r = torch.zeros_like(e)
    lo, _ = GT.group_loss(e, r, vjs, 50.0, "adv"); lo.backward()
    return m.weight.grad.clone(), float(lo)


def _worker(rank, world, port, x, vjs, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    import torch.distributed as dist
    dist.init_process_group("gloo", rank=rank, world_size=world)
    m = _model(); K = x.shape[0]
    ks = [k for k in range(K) if k % world == rank]
    e_l = _errs(m, x[ks]) if ks else torch.zeros(0)
    e = DDP.gather_fill(e_l, ks, K, world, torch.device("cpu"))
    lo, _ = GT.group_loss(e, torch.zeros(K), vjs, 50.0, "adv")
    if lo.requires_grad:
        lo.backward()
    DDP.allreduce_grads([m.weight], world)
    q.put((rank, m.weight.grad.clone().tolist(), float(lo)))
    dist.destroy_process_group()


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


@pytest.mark.parametrize("world", [2, 3])
def test_group_grad_ddp_equals_single(world):
    torch.manual_seed(1)
    x = torch.randn(4, 6); vjs = [1.0, 3.0, 2.0, 0.5]
    g1, l1 = _ref_grad(x, vjs)
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    port = _free_port()
    ps = [ctx.Process(target=_worker, args=(r, world, port, x, vjs, q)) for r in range(world)]
    for p in ps:
        p.start()
    out = [q.get(timeout=120) for _ in ps]
    for p in ps:
        p.join(timeout=60)
    for _, g, l in out:
        assert torch.allclose(torch.tensor(g), g1, atol=1e-6) and abs(l - l1) < 1e-6      # 모든 rank 가 같은 (= 1 process) gradient


def test_shard_merge_manifest_any_n(tmp_path):
    from utils_local.common import shard as SH
    from utils_local.physical_aware import vjs_triplet_real as RE
    mfp = str(tmp_path / "inputs.json")
    json.dump({"v:a": "1"}, open(mfp, "w"))
    json.dump({"v:b": "2"}, open(SH.part_path(mfp, 0, 2), "w"))          # N = 2 로 끊긴 조각
    json.dump({"v:c": "3"}, open(SH.part_path(mfp, 1, 4), "w"))          # 그 뒤 N = 4 로 끊긴 조각
    assert RE._load_merged(mfp) == {"v:a": "1", "v:b": "2", "v:c": "3"}
    RE._merge_parts(mfp)
    assert json.load(open(mfp)) == {"v:a": "1", "v:b": "2", "v:c": "3"} and SH.part_paths(mfp) == []
    items = [f"s{i}" for i in range(7)]
    for n in (1, 2, 3, 4):                                                # 어느 N 이든 조각의 합 = 전체, 겹침 없음
        parts = [SH.shard_items(items, i, n) for i in range(n)]
        assert sorted(sum(parts, [])) == sorted(items)


def test_num_gpus_exceeds_visible_exit2(monkeypatch):
    from utils_local.common import multi_gpu as MG
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    with pytest.raises(SystemExit) as e:
        MG.check_num_gpus(2)
    assert e.value.code == 2


def test_dpo_trainer_has_num_gpus_not_in_conf():
    from utils_local.physical_aware import vjs_triplet_dpo_train as DT
    a = DT.parser().parse_args(["--ckpt", "x", "--data", "d", "--out", "o", "--num_gpus", "4"])
    assert a.num_gpus == 4
    import inspect
    src = inspect.getsource(DT.main)
    assert "num_gpus" not in inspect.getsource(__import__("utils_local.physical_aware.b12_train", fromlist=["make_conf"]).make_conf)


def test_launch_torchrun_gloo_selftest():
    """부모 → torchrun 2 process (gloo, CPU) → all-reduce 합 = 1 + 2 (launch 경로; Codex multigpu r1 CRITICAL)."""
    import subprocess, sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", TP_DDP_BACKEND="gloo", PYTHONPATH=root, MG_SKIP_CUDA_CHECK="1")   # GPU 없는 곳에서도
    r = subprocess.run([sys.executable, "-m", "utils_local.physical_aware.vjs_triplet_ddp", "--num_gpus", "2"], cwd=root, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "world 2 sum 3.0" in r.stdout
