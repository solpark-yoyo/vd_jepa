"""vjepa_proxy CPU 시험: window 자리, 무작위 mask 결정성, shard 나눔, plugin 계약, grid 순위."""
import numpy as np
import pytest

from utils_local.physical_aware.vjepa_proxy import extract as EX
from utils_local.physical_aware.vjepa_proxy import grid as GR
from utils_local.physical_aware.vjepa_proxy import plugins as PL


def test_windows_match_official_unfold():
    import torch
    for n in (96, 97, 112, 30):
        for s in (1, 2, 3, 4, 6):
            L = len(range(0, n, s))
            want = list(range(0, L - 16 + 1, 4)) if L >= 16 else []
            assert EX.windows(n, s) == want
            if L >= 16:   # 공식 unfold(2, 16, 4) 의 window 수와 같음
                assert torch.zeros(1, 1, L).unfold(2, 16, 4).shape[2] == len(want)


def test_rand_mask_deterministic_and_partition():
    a = EX.rand_mask("v.mp4", "s1f_rand", 4, 2048, 0.75); b = EX.rand_mask("v.mp4", "s1f_rand", 4, 2048, 0.75)
    assert all((x == y).all() for x, y in zip(a, b))
    keep, pred = a
    assert len(pred) == int(2048 * 0.75) and len(set(keep.tolist()) | set(pred.tolist())) == 2048
    c = EX.rand_mask("v.mp4", "s1f_rand", 8, 2048, 0.75)
    assert not (a[1] == c[1]).all()


def test_registry_contract():
    for k, v in PL.REGISTRY.items():
        assert v["round"] >= 1 and v["label"] and all(ord(ch) < 128 for ch in v["en"]), k
    assert not any("intphys" in k.lower() or "ip2" in k.lower() for k in PL.REGISTRY)


class FakeCtx:
    def __init__(self, n=30, seed=0):
        rng = np.random.default_rng(seed); self.n = n; self.db = "gen"; self.videos = [f"v{i}.mp4" for i in range(n)]
        self._raw = []
        for _ in range(n):
            r = {}
            for c in EX.CONFIGS_V1 + EX.CONFIGS_V2 + EX.CONFIGS_V3:
                name, s, rev, (mode, arg) = c[:4]
                W = 5; P = (8 - arg // 2) if mode == "causal" else 8
                r[f"mean_{name}"] = rng.random(W)
                r[f"err_{name}"] = rng.random((W, P, 16, 16)).astype(np.float16)
                if mode == "causal":
                    r[f"pers_{name}"] = (rng.random((W, P, 16, 16)) + 0.5).astype(np.float16)
            r["l1_s4f_c8_v3"] = rng.random((5, 4)); r["rel_s4f_c8_v3"] = rng.random((5, 7))
            r["tok_s4f_c8_v3"] = rng.random((5, 8, 4, 4, 32)).astype(np.float16)
            for c in EX.CONFIGS_V1 + EX.CONFIGS_V2:
                r[EX.feat_key(c[1], c[2], EX.wstride(c))] = rng.random((5, 8, 32)).astype(np.float16)
            self._raw.append(r)
        self.captions = [f"cap {i}" for i in range(n)]; self.meta = {}
        self._cols = {"full_vjs": rng.random(n), "frame_diff": rng.random(n), "png_bpp": rng.random(n), "wmreward": rng.random(n)}

    def raw(self, i, ver="v1"):
        return self._raw[i]

    def pool_items(self):
        return [(f"pool{i}.mp4", f"pool cap {i}") for i in range(12)]

    def pool_raw(self, vid, pert="none"):
        i = int(vid[4:-4]); r = dict(self._raw[i])
        if pert != "none":
            r["tok_s4f_c8_v3"] = (r["tok_s4f_c8_v3"] * 0.5).astype(np.float16)
        return r

    def col(self, k):
        return self._cols[k].copy()


@pytest.mark.parametrize("key", [k for k, v in PL.REGISTRY.items() if v["round"] >= 2 and k != "phyprobe_official"])
def test_raw_plugins_finite(key, monkeypatch):
    PL._POOL.clear()
    monkeypatch.setattr(PL, "_clip_text", lambda texts: np.random.default_rng(len(texts)).random((len(texts), 8)))
    x = np.asarray(PL.REGISTRY[key]["fn"](FakeCtx()), dtype=float)
    assert x.shape == (30,) and np.all(np.isfinite(x))


def test_top_bottom_ties_by_name():
    t, b = GR.top_bottom(["b", "a", "c", "d"], [1.0, 1.0, 0.0, 2.0], 2)
    assert t == ["d", "a"] and b == ["c", "a"]


def test_v1_condition_unchanged():
    """v2 를 더해도 v1 의 설정·condition 꼴은 그대로 (이미 뽑은 v1 원자료를 계속 씀)."""
    EX.use("v1")
    assert EX.CFG_NAMES[0] == "s1f_c8" and all(len(c) == 4 for c in EX.CONFIGS)
    assert [[c[0], c[1], c[2], list(c[3])] + list(c[4:]) for c in EX.CONFIGS] == [[c[0], c[1], c[2], list(c[3])] for c in EX.CONFIGS_V1]
    EX.use("v2"); assert EX.RAW_VER == "v2" and "s5f_c8" in EX.CFG_NAMES
    EX.use("v1")
