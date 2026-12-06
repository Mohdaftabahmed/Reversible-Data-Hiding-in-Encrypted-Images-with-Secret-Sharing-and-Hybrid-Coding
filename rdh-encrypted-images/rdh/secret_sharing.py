"""Stage 4 - (k, n) threshold secret sharing with the Chinese Remainder Theorem.

Asmuth-Bloom scheme (CRT based):
  * m0 = 257 (prime > 255) : the secret space, every pixel is a secret in [0,255]
  * m1 < m2 < ... < mn     : pairwise coprime primes (> m0)
  * condition              : m0 * (product of the k-1 LARGEST mi)  <  (product of the k SMALLEST mi)

  Share :  s'   = s + A*m0   (A random, s' < product of k smallest moduli)
           si   = s' mod mi
  Recover: any k shares -> CRT -> s' (unique) -> s = s' mod m0
  With fewer than k shares, s' is not determined, and because A is random every
  residue is (almost) uniform, so the pixel is not revealed.
"""
import numpy as np

M0 = 257
POOL = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049]


def _prod(xs):
    p = 1
    for x in xs:
        p *= x
    return p


class AsmuthBloom:
    def __init__(self, k: int, n: int):
        if not (2 <= k <= n <= len(POOL) and k <= 5):
            raise ValueError("Need 2 <= k <= n <= 8 and k <= 5")
        self.k, self.n, self.m0 = k, n, M0
        self.moduli = POOL[:n]
        self.alpha = _prod(self.moduli[:k])
        beta = _prod(self.moduli[-(k - 1):])
        if not self.m0 * beta < self.alpha:
            raise ValueError("Asmuth-Bloom condition violated for these moduli")

    def split(self, img: np.ndarray, seed=None):
        rng = np.random.default_rng(seed)
        amax = (self.alpha - 256) // self.m0
        A = rng.integers(0, amax, size=img.shape, dtype=np.int64)
        sp = img.astype(np.int64) + A * self.m0
        return [(sp % m).astype(np.uint16) for m in self.moduli]

    def reconstruct(self, shares: dict, allow_fewer: bool = False) -> np.ndarray:
        """shares: {share_index (0-based): array}. Needs >= k unless allow_fewer."""
        idx = sorted(shares)
        if len(idx) < self.k and not allow_fewer:
            raise ValueError(f"Need at least k={self.k} shares, got {len(idx)}.")
        idx = idx[:self.k]
        ms = [self.moduli[i] for i in idx]
        M = _prod(ms)
        x = np.zeros(shares[idx[0]].shape, dtype=np.int64)
        for i, m in zip(idx, ms):
            Mi = M // m
            inv = pow(Mi % m, -1, m)
            x += ((shares[i].astype(np.int64) * inv) % m) * Mi
        x %= M
        return (x % self.m0 % 256).astype(np.uint8)
