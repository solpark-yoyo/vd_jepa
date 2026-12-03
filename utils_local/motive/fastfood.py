"""block Fastfood JL 투영 (DESIGN.md §2). 평평한 gradient x (named_parameters 순서로 이어 붙인 것; 길이 D) → y ∈ R^d.

  x 를 길이 n (= block, 2 의 거듭제곱) 의 block 들로 자르고 (마지막 block 은 0 padding), block c 마다
    y_c = √(n/d) · R_c S_c Hₙ G_c Π_c Hₙ B_c x_c,   y = Σ_c y_c (block 순서대로 fp32 누적)   (논문 Eq.8 P = (1/(ξ√D')) S Q G Π Q B)
  Hₙ = 정규화 Walsh–Hadamard (Sylvester, Hₙ Hₙ = I), B_c = ±1 대각, Π_c: (Π z)[i] = z[(a·i + b) mod n] (a 홀수 → 전단사),
  G_c = 가우시안 대각 (Box–Muller, E g² = 1), R_c = 다른 affine 순열의 앞 d 개 행.
  S_c = 대각 (Le et al. 2013 Fastfood): S_ii = s_i / ‖G_c‖_F, s_i ~ chi(n) (hash 정규 난수 → Wilson–Hilferty 근사 chi²(n) ≈ n(1 − 2/(9n) + z√(2/(9n)))³).
    정규화 H 에서 Hₙ G Π Hₙ B 의 행 norm² = ‖G‖²_F / n 이므로 S 를 곱하면 행 norm² = s_i²/n (E = 1) — 행 길이가 가우시안 행렬의 행처럼 흩어짐.
    n = 2^22 이면 s_i/‖G‖ ≈ 1 ± 1/√(2n) (차이가 아주 작음). use_S=False (--proj_S 0) = S 없는 판.
  ξ (정규화): √(n/d) (block 마다; R 이 n 행 중 d 개만 고르므로) → E‖y‖² = ‖x‖². L2 정규화 뒤에는 상수배라 cos 에 영향 없음.
난수: counter-based 정수 hash (murmur3 fmix32; (seed, block, 역할, index) → 32 bit). int64 tensor 로 32 bit 곱을 16 bit 반쪽으로 나눠 하므로
  overflow 가 없고 CPU·GPU·GPU 수와 무관하게 정수가 같음 (B·Π·R 는 bit 단위로 같음; G 는 float64 log·cos 뒤 fp32 → 장치 간 차이는 많아야 1 ulp).
행렬을 저장하지 않음 (block 마다 다시 만듦; n = 2^22 이면 block 하나에 int64 4M 개 몇 번).

  P = FastfoodProjector(d=512, seed=0, block=2**22, device="cuda", cache_gb=0)   # cache_gb: block 난수를 장치에 남겨 둘 한도 (결과는 같음)
  y = P.project_flat(x)                         # x 1-D
  P.begin(); P.add(t1); P.add(t2); P.skip(k); y = P.finish()   # 여러 tensor 를 순서대로 (block 이 tensor 경계를 넘어 채워짐) — project_flat 과 bit 단위로 같음
"""
import math

import torch

M32 = 0xFFFFFFFF
ROLE_B, ROLE_PA, ROLE_PB, ROLE_G1, ROLE_G2, ROLE_RA, ROLE_RB, ROLE_S1, ROLE_S2 = range(1, 10)


def _fmix32_int(h):
    """python int 판 fmix32 (key 만들기용)."""
    h &= M32
    h ^= h >> 16; h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13; h = (h * 0xC2B2AE35) & M32
    h ^= h >> 16
    return h


def _mul32(h, c):
    """(h · c) mod 2^32, h = int64 tensor ∈ [0, 2^32), c = python int 상수. c 를 16 bit 반쪽으로 나눠 int64 overflow 없이."""
    lo, hi = c & 0xFFFF, (c >> 16) & 0xFFFF
    return (h * lo + (((h * hi) & 0xFFFF) << 16)) & M32


def fmix32(h):
    h = h & M32
    h = h ^ (h >> 16); h = _mul32(h, 0x85EBCA6B)
    h = h ^ (h >> 13); h = _mul32(h, 0xC2B2AE35)
    return h ^ (h >> 16)


def _key(seed, block, role):
    k = _fmix32_int(seed * 0x9E3779B1 + 0x7F4A7C15)
    k = _fmix32_int(k ^ ((block * 0x85EBCA77) & M32))
    return _fmix32_int(k ^ ((role * 0xC2B2AE3D) & M32))


def hash_u32(seed, block, role, idx):
    """idx int64 tensor → 32 bit 정수 (int64 tensor). (seed, block, role) 마다 다른 수열."""
    k = _key(seed, block, role)
    h = fmix32(_mul32(idx & M32, 0x9E3779B1) ^ k)
    return fmix32(h ^ _fmix32_int(k + 0x165667B1))


def hash_int(seed, block, role):
    """스칼라 하나 (affine 순열 계수)."""
    return int(hash_u32(seed, block, role, torch.zeros(1, dtype=torch.int64))[0])


def fwht(x):
    """정규화 Walsh–Hadamard (마지막 축, 길이 2^k; Sylvester 순서, H·H = I). butterfly 를 reshape 로 vectorise."""
    n = x.shape[-1]
    if n & (n - 1):
        raise ValueError(f"[fastfood] FWHT 길이 {n} 은 2 의 거듭제곱이어야 함")
    lead = x.shape[:-1]
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.view(-1, n // (2 * h), 2, h)
        a, b = y[:, :, 0], y[:, :, 1]
        y = torch.stack((a + b, a - b), dim=2).view(-1, n)
        h *= 2
    return (y * (1.0 / math.sqrt(n))).view(*lead, n)


class FastfoodProjector:
    def __init__(self, d=512, seed=0, block=2 ** 22, device="cpu", cache_gb=0.0, use_S=True):
        if block < 1 or block & (block - 1):
            raise ValueError(f"[fastfood] block {block} 은 2 의 거듭제곱")
        if d > block:
            raise ValueError(f"[fastfood] d {d} > block {block}")
        self.d, self.seed, self.n, self.device = int(d), int(seed), int(block), torch.device(device)
        self.use_S = bool(use_S)
        self._buf = None
        self.cache_bytes, self._cache, self._used = int(cache_gb * 2 ** 30), {}, 0     # block 마다 (B int8, G fp32) 를 남겨 둠 (값은 같음; 속도만)

    def fingerprint(self):
        return {"kind": "block_fastfood_v1", "d": self.d, "seed": self.seed, "block": self.n, "S": self.use_S}

    # ------------------------------------------------------------ block c 의 난수
    def _idx(self):
        return torch.arange(self.n, dtype=torch.int64, device=self.device)

    def signs(self, c):
        return 1.0 - 2.0 * (hash_u32(self.seed, c, ROLE_B, self._idx()) & 1).float()

    def perm(self, c):
        a = (hash_int(self.seed, c, ROLE_PA) % self.n) | 1
        b = hash_int(self.seed, c, ROLE_PB) % self.n
        return (a * self._idx() + b) % self.n

    def _normal(self, c, r1, r2, i):
        """hash 균등 두 개 → Box–Muller (float64)."""
        u1 = (hash_u32(self.seed, c, r1, i).double() + 0.5) / 2.0 ** 32          # (0, 1)
        u2 = (hash_u32(self.seed, c, r2, i).double() + 0.5) / 2.0 ** 32
        return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)

    def gauss(self, c):
        return self._normal(c, ROLE_G1, ROLE_G2, self._idx()).float()

    def chi(self, c, rows):
        """s_i ~ chi(n) (행 index rows 의 것만; Wilson–Hilferty)."""
        z = self._normal(c, ROLE_S1, ROLE_S2, rows)
        k = 2.0 / (9.0 * self.n)
        return torch.sqrt(self.n * torch.clamp(1.0 - k + z * math.sqrt(k), min=0.0) ** 3).float()

    def s_diag(self, c, rows, G):
        """S 의 고른 행 (rows) 값 = s_i / ‖G‖_F."""
        return self.chi(c, rows) / G.double().norm().float()

    def rows(self, c):
        a = (hash_int(self.seed, c, ROLE_RA) % self.n) | 1
        b = hash_int(self.seed, c, ROLE_RB) % self.n
        return (a * torch.arange(self.d, dtype=torch.int64, device=self.device) + b) % self.n

    def _bg(self, c):
        """(B, G) of block c — cache_gb > 0 이면 한도 안에서 남겨 둠 (clip 마다 같은 P 를 다시 만드는 hash 계산을 줄임)."""
        hit = self._cache.get(c)
        if hit is not None:
            return hit[0].float(), hit[1]
        B, G = self.signs(c), self.gauss(c)
        need = self.n * 5
        if self._used + need <= self.cache_bytes:
            self._cache[c] = (B.to(torch.int8), G); self._used += need
        return B, G

    def transform(self, x, c, use_gauss=True, BG=None):
        """x [..., n] → Hₙ G Π Hₙ B x (행 고르기·scale 전; use_gauss=False 면 G = 1 → 직교 사상, 시험용)."""
        B, G = BG if BG is not None else self._bg(c)
        z = fwht(x * B)
        z = z[..., self.perm(c)]
        if use_gauss:
            z = z * G
        return fwht(z)

    def block_project(self, x, c):
        """x [..., n] (block c) → y_c [..., d]."""
        rows, BG = self.rows(c), self._bg(c)
        y = self.transform(x, c, BG=BG)[..., rows] * math.sqrt(self.n / self.d)
        if self.use_S:
            y = y * self.s_diag(c, rows, BG[1])
        return y

    # ------------------------------------------------------------ 흘려 넣기
    def begin(self):
        self._buf = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        self._fill, self._c, self._total = 0, 0, 0
        self._y = torch.zeros(self.d, dtype=torch.float32, device=self.device)
        self._sq = 0.0

    def _flush(self):
        self._y += self.block_project(self._buf, self._c)
        self._c += 1; self._fill = 0
        self._buf.zero_()

    def add(self, t):
        """t 를 평평하게 (fp32) 이어 붙임. 전역 index = 지금까지 넣은 원소 수."""
        if self._buf is None:
            raise RuntimeError("[fastfood] begin() 먼저")
        x = t.detach().reshape(-1).to(device=self.device, dtype=torch.float32)
        self._sq += float(x.double().pow(2).sum())
        k, m = 0, x.numel()
        self._total += m
        while k < m:
            take = min(self.n - self._fill, m - k)
            self._buf[self._fill:self._fill + take] = x[k:k + take]
            self._fill += take; k += take
            if self._fill == self.n:
                self._flush()

    def skip(self, m):
        """0 을 m 개 넣은 것과 같음 (grad 가 없는 parameter)."""
        if self._buf is None:
            raise RuntimeError("[fastfood] begin() 먼저")
        self._total += m
        while m > 0:
            take = min(self.n - self._fill, m)
            self._fill += take; m -= take                  # buf 는 이미 0
            if self._fill == self.n:
                self._flush()

    def finish(self):
        """→ y [d] fp32 (마지막 block 은 0 padding). sq_norm (= ‖x‖², float64 누적) 은 self.last_sq_norm 에."""
        if self._buf is None:
            raise RuntimeError("[fastfood] begin() 먼저")
        if self._fill > 0:
            self._flush()
        y, self.last_sq_norm, self.last_len = self._y, self._sq, self._total
        self._buf = None
        return y

    def project_flat(self, x):
        self.begin(); self.add(x)
        return self.finish()

    def project_dense_matrix(self, n):
        """길이 n 입력의 사상을 행렬 [d, n] 으로 (시험용, 작은 n). 열 j = P e_j."""
        cols = []
        for c0 in range(0, n, self.n):
            k = min(self.n, n - c0)
            E = torch.zeros(k, self.n, dtype=torch.float32, device=self.device)
            E[torch.arange(k), torch.arange(k)] = 1.0
            cols.append(self.block_project(E, c0 // self.n).T)          # [d, k]
        return torch.cat(cols, dim=1)
