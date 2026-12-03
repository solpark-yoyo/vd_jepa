import torch

from utils_local.physical_aware import vjs_grad_bench as B


def _setup(K=4, N=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(16, N, generator=g, dtype=torch.float64)
    W2 = torch.randn(K, 16, generator=g, dtype=torch.float64)
    model = lambda x: W2 @ torch.tanh(W1 @ x.reshape(-1))                    # f: R^N → R^K
    embed = lambda m, x: m(x).reshape(1, -1)                                  # [1, K]
    x = torch.randn(1, N, generator=g, dtype=torch.float64)
    return model, embed, x


def _vjs(model, x, eps=B.EPS):
    J = torch.autograd.functional.jacobian(model, x, create_graph=True).reshape(-1, x.numel())
    s = torch.linalg.svdvals(J)
    return torch.log(s.clamp(min=eps)).sum(), J


def test_exact_grad_matches_autograd():
    model, embed, x = _setup()
    xx = x.clone().requires_grad_(True)
    S, J = _vjs(model, xx)
    g_true = torch.autograd.grad(S, xx)[0]
    for chunk in (1, 3):
        score, g, sig = B.exact_grad_from_J(model, embed, x, J.detach().float(), ref_chunk=chunk)
        assert abs(score - float(S)) < 1e-4
        cos = float((g.flatten() @ g_true.flatten()) / (g.norm() * g_true.norm()))
        assert cos > 0.9999, cos
        assert torch.allclose(g.double(), g_true, rtol=1e-3, atol=1e-6)


def test_parse_methods():
    assert B.parse_methods("exact,rsvd_k8") == ["exact", "rsvd_k8"]
    for bad in ("rsvd_k0", "foo", "exact,exact"):
        try:
            B.parse_methods(bad)
        except SystemExit:
            continue
        raise AssertionError(bad)


def _cos(a, b):
    return float((a.flatten() @ b.flatten()) / (a.norm() * b.norm()))


def test_hutch_cg_close_to_exact():
    model, embed, x = _setup(K=4, N=12, seed=1)
    xx = x.clone().requires_grad_(True)
    S, J = _vjs(model, xx)
    g_true = torch.autograd.grad(S, xx)[0]
    gen = torch.Generator().manual_seed(0)
    g, info = B.hutch_cg_grad(model, embed, x, m=400, iters=20, damp=1e-12, gen=gen)
    assert info["cg_rel_res_max"] < 1e-6
    assert _cos(g, g_true) > 0.95, _cos(g, g_true)


def test_fwd_grad_oracle_direction():
    g = torch.randn(1, 50, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    est = B.fwd_grad_oracle(g, 5000, torch.Generator().manual_seed(3))
    assert _cos(est, g) > 0.6


def test_repair_tail(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('{"a": 1}\n{"b": 2')
    assert B.repair_tail(str(p)) > 0
    assert p.read_text() == '{"a": 1}\n'
    assert B.repair_tail(str(p)) == 0


def test_eig_terms_full_equals_exact():
    model, embed, x = _setup(K=4, N=12, seed=4)
    xx = x.clone().requires_grad_(True)
    S, J = _vjs(model, xx)
    g_true = torch.autograd.grad(S, xx)[0]
    Jd = J.detach()
    for chunk in (1, 2):
        score, g, used = B.eig_terms_grad(model, embed, x, Jd @ Jd.T, None, 1.0, ref_chunk=chunk)
        assert used == 4 and abs(score - float(S)) < 1e-8
        assert torch.allclose(g, g_true, rtol=1e-6, atol=1e-9)


def test_eig_terms_sample_unbiased():
    model, embed, x = _setup(K=6, N=12, seed=5)
    xx = x.clone().requires_grad_(True)
    S, J = _vjs(model, xx)
    g_true = torch.autograd.grad(S, xx)[0]
    A = J.detach() @ J.detach().T
    acc = torch.zeros_like(g_true)
    gen = torch.Generator().manual_seed(0)
    R = 3000
    for _ in range(R):
        pick = torch.randperm(6, generator=gen)[:2]
        acc += B.eig_terms_grad(model, embed, x, A, pick, 6 / 2)[1]
    assert _cos(acc / R, g_true) > 0.999


def test_null_projection_removes_structural_zero():
    # f = mean over 3 "tokens" of LayerNorm(W x_t) with γ: J has left null vector ∝ 1/γ
    g_ = torch.Generator().manual_seed(7)
    K, N = 5, 9
    W = torch.randn(3, K, N, generator=g_, dtype=torch.float64)
    gam = torch.rand(K, generator=g_, dtype=torch.float64) + 0.5
    ln = torch.nn.LayerNorm(K, elementwise_affine=True).double()
    with torch.no_grad():
        ln.weight.copy_(gam); ln.bias.copy_(torch.randn(K, generator=g_, dtype=torch.float64))
    model = lambda x: ln(torch.einsum("tkn,n->tk", W, x.reshape(-1))).mean(0)
    embed = lambda m, x: m(x).reshape(1, -1)
    x = torch.randn(1, N, generator=g_, dtype=torch.float64)
    J = torch.autograd.functional.jacobian(model, x).reshape(K, N)
    n = (1 / gam) / (1 / gam).norm()
    assert float((n @ J).abs().max()) < 1e-10
    noisy = J + 1e-5 * torch.randn(J.shape, generator=g_, dtype=torch.float64)      # float32 잡음 흉내: 0 이던 σ 가 eps 위로
    info = {}
    score, g, sig = B.exact_grad_from_J(model, embed, x, noisy, n=n, info=info)
    assert info["raw_sig_min"] > B.EPS and info["null_align"] > 0.99
    assert len(sig) == K - 1 and float(sig[-1]) > B.EPS                               # 영방향은 빠지고 나머지는 남음
    clean_score, clean_g, _ = B.exact_grad_from_J(model, embed, x, J, n=n)
    assert _cos(g, clean_g) > 0.999


def test_merge_parts_and_all_rows(tmp_path):
    import json, os
    from utils_local.common import shard as SH
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"id": "a", "method": "exact", "ok": True}) + "\n")
    p0, p1 = SH.part_path(str(rows), 0, 2), SH.part_path(str(rows), 1, 2)
    open(p0, "w").write(json.dumps({"id": "b", "method": "exact", "ok": True}) + "\n" + '{"id": "c"')   # 끊긴 줄
    open(p1, "w").write(json.dumps({"id": "c", "method": "exact", "ok": True}) + "\n")
    assert {r["id"] for r in B.all_rows(str(rows))} == {"a", "b", "c"}
    assert B.merge_parts(str(rows)) == 2
    assert not os.path.exists(p0) and not os.path.exists(p1)
    got = [json.loads(l)["id"] for l in rows.read_text().splitlines()]
    assert sorted(got) == ["a", "b", "c"] and len(got) == 3


def test_take_lock_exclusive(tmp_path):
    f1 = B.take_lock(str(tmp_path), 0, 1, "t")
    assert f1 is not None
    assert B.take_lock(str(tmp_path), 0, 1, "t") is None          # 같은 .lock 은 하나만
    assert B.take_lock(str(tmp_path), 1, 2, "t") is not None       # worker shard lock 은 따로
