"""motive.fastfood: Hadamard·직교성·결정성·흘려 넣기 = 평평하게·JL 오차 (CPU)."""
import random

import torch

from utils_local.motive import fastfood as FF


def test_hash_int64_matches_python():
    rng = random.Random(0)
    xs = [rng.randrange(2 ** 32) for _ in range(2000)] + [0, 2 ** 32 - 1]
    t = torch.tensor(xs, dtype=torch.int64)
    assert FF.fmix32(t).tolist() == [FF._fmix32_int(x) for x in xs]
    for c in (0x85EBCA6B, 0xC2B2AE35, 0x9E3779B1, 0xFFFFFFFF):
        assert FF._mul32(t, c).tolist() == [(x * c) & FF.M32 for x in xs]


def test_hadamard_involution():
    for n in (1, 2, 8, 256):
        H = FF.fwht(torch.eye(n, dtype=torch.float64))
        assert torch.allclose(H @ H, torch.eye(n, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(H, H.T)


def test_block_map_without_gauss_is_orthogonal():
    P = FF.FastfoodProjector(d=16, seed=3, block=128)
    for c in (0, 5):
        M = P.transform(torch.eye(128), c, use_gauss=False)
        assert torch.allclose(M @ M.T, torch.eye(128), atol=1e-5)
        assert sorted(P.perm(c).tolist()) == list(range(128))          # Π 전단사
        assert len(set(P.rows(c).tolist())) == 16


def test_deterministic_and_streaming_equals_flat():
    P = FF.FastfoodProjector(d=32, seed=1, block=256)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1000, generator=g)
    y = P.project_flat(x)
    assert torch.equal(y, P.project_flat(x))
    assert torch.equal(y, FF.FastfoodProjector(d=32, seed=1, block=256).project_flat(x))
    for cuts in ([1000], [3, 253, 1, 600, 143], [256, 256, 256, 232], [999, 1]):
        P.begin(); k = 0
        for c in cuts:
            P.add(x[k:k + c].view(-1, 1) if c % 2 else x[k:k + c]); k += c
        assert torch.equal(P.finish(), y), cuts
    assert not torch.equal(y, FF.FastfoodProjector(d=32, seed=2, block=256).project_flat(x))


def test_skip_equals_zeros_and_dense_matrix():
    P = FF.FastfoodProjector(d=24, seed=0, block=64)
    x = torch.randn(150)
    x[40:110] = 0
    P.begin(); P.add(x[:40]); P.skip(70); P.add(x[110:])
    assert torch.equal(P.finish(), P.project_flat(x))
    A = P.project_dense_matrix(150)
    assert A.shape == (24, 150)
    assert torch.allclose(A @ x, P.project_flat(x), atol=1e-5)


def test_jl_norm_and_inner_products():
    P = FF.FastfoodProjector(d=512, seed=0, block=2048)
    g = torch.Generator().manual_seed(1)
    X = torch.randn(40, 5000, generator=g)
    X[20:] = X[:20] + 0.7 * torch.randn(20, 5000, generator=g)         # 상관 있는 짝
    Y = torch.stack([P.project_flat(x) for x in X])
    r = Y.norm(dim=1) / X.norm(dim=1)
    assert abs(float(r.pow(2).mean()) - 1) < 0.05 and float((r - 1).abs().max()) < 0.25
    cx = torch.nn.functional.normalize(X, dim=1) @ torch.nn.functional.normalize(X, dim=1).T
    cy = torch.nn.functional.normalize(Y, dim=1) @ torch.nn.functional.normalize(Y, dim=1).T
    assert float((cx - cy).abs().max()) < 0.2
    assert float((cx - cy).abs().mean()) < 0.05


def test_cache_same_result():
    x = torch.randn(3000)
    a = FF.FastfoodProjector(d=32, seed=4, block=512).project_flat(x)
    P = FF.FastfoodProjector(d=32, seed=4, block=512, cache_gb=1e-3)
    assert torch.equal(P.project_flat(x), a) and len(P._cache) > 0
    assert torch.equal(P.project_flat(x), a)


def test_S_diag_paper_eq8():
    x = torch.randn(3000)
    P = FF.FastfoodProjector(d=32, seed=4, block=256)                  # use_S 기본 True (논문)
    P0 = FF.FastfoodProjector(d=32, seed=4, block=256, use_S=False)
    assert P.fingerprint()["S"] is True and P0.fingerprint()["S"] is False
    y = P.project_flat(x)
    assert torch.equal(y, P.project_flat(x))
    P.begin(); P.add(x[:7]); P.add(x[7:2000]); P.add(x[2000:]); assert torch.equal(P.finish(), y)
    assert not torch.equal(y, P0.project_flat(x))
    # 행 비 = s_i/‖G‖ 는 1 근처 (block 256: 상대 흩어짐 ≈ 1/√(2n))
    rows = P.rows(0); r = P.s_diag(0, rows, P.gauss(0))
    assert float((r - 1).abs().max()) < 0.3
    # chi(n): E s² ≈ n
    Pb = FF.FastfoodProjector(d=4096, seed=0, block=4096)
    s = Pb.chi(0, torch.arange(4096))
    assert abs(float(s.double().pow(2).mean()) / 4096 - 1) < 0.01


def test_jl_with_and_without_S():
    g = torch.Generator().manual_seed(2)
    X = torch.randn(30, 4000, generator=g)
    for use_S in (True, False):
        P = FF.FastfoodProjector(d=512, seed=1, block=1024, use_S=use_S)
        Y = torch.stack([P.project_flat(x) for x in X])
        r2 = (Y.norm(dim=1) / X.norm(dim=1)).pow(2)
        assert abs(float(r2.mean()) - 1) < 0.05
        cx = torch.nn.functional.normalize(X, dim=1) @ torch.nn.functional.normalize(X, dim=1).T
        cy = torch.nn.functional.normalize(Y, dim=1) @ torch.nn.functional.normalize(Y, dim=1).T
        assert float((cx - cy).abs().max()) < 0.2
