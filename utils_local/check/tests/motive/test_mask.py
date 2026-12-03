"""motive.mask: min-max·latent 묶음·모양 (CPU)."""
import os

import pytest
import torch

from utils_local.motive import mask as MK


def test_minmax_range_constant_zeta():
    M = torch.rand(9, 5, 7) * 30 + 2
    N = MK.minmax(M)
    assert float(N.min()) == 0 and 0.999 < float(N.max()) <= 1
    assert torch.equal(MK.minmax(torch.full((3, 4, 4), 5.0)), torch.zeros(3, 4, 4))
    assert torch.allclose(MK.minmax(torch.tensor([0.0, 1.0]), zeta=1.0), torch.tensor([0.0, 0.5]))


def test_latent_groups():
    g = MK.latent_frame_groups(81, 21)
    assert len(g) == 21 and g[0] == [0] and g[1] == [1, 2, 3, 4] and g[-1] == [77, 78, 79, 80]
    assert sum(len(x) for x in g) == 81
    g = MK.latent_frame_groups(33, 9)
    assert len(g) == 9 and g[-1] == [29, 30, 31, 32]
    with pytest.raises(ValueError):
        MK.latent_frame_groups(80, 21)


def test_to_latent_and_motion_mask():
    W = torch.rand(33, 64, 96)
    L = MK.to_latent(W, 9, 4, 6)
    assert L.shape == (9, 4, 6)
    Wc = torch.zeros(33, 64, 96); Wc[1:5] = 1.0
    L = MK.to_latent(Wc, 9, 4, 6)
    assert torch.allclose(L[1], torch.ones(4, 6)) and float(L[0].abs().max()) == 0 and float(L[2:].abs().max()) == 0
    fl = torch.randn(33, 64, 96, 2); fl[0] = 5
    for mode in ("track0", "delta"):
        m, st = MK.motion_mask(fl, mode, 9, 4, 6)
        assert m.shape == (9, 4, 6) and float(m.min()) >= 0 and float(m.max()) <= 1
        assert st["mag_min"] == 0 and st["mag_max"] > st["mag_mean"] > 0
    M = MK.magnitude(fl, "track0")
    assert float(M[0].abs().max()) == 0 and torch.allclose(M[3], fl[3].norm(dim=-1))
    Md = MK.magnitude(fl, "delta")
    assert torch.allclose(Md[1], fl[1].norm(dim=-1)) and torch.allclose(Md[4], (fl[4] - fl[3]).norm(dim=-1))


def test_sha_cache_guard_and_key(tmp_path, monkeypatch):
    from utils_local.motive import common as C
    f = tmp_path / "a.bin"; f.write_bytes(b"abc")
    import hashlib
    assert C.content_sha(str(f)) == hashlib.sha256(b"abc").hexdigest()
    st = os.stat(f)
    import time; time.sleep(0.05)                                         # ctime 해상도 (coarse clock) 를 넘기게
    f.write_bytes(b"xyz"); os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))  # 같은 크기·mtime 으로 바꿔도 (ctime 이 바뀜) 다시 읽음
    assert C.content_sha(str(f)) == hashlib.sha256(b"xyz").hexdigest()
    monkeypatch.delenv("MOTIVE_ALLOW_OUTSIDE")
    with pytest.raises(SystemExit):
        C.sha_cache_path()
    monkeypatch.delenv("MOTIVE_SHA_CACHE")
    assert C.sha_cache_path().startswith(os.path.join(C.ROOT, "workdir"))
