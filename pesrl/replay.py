"""Replay buffers: uniform and proportional prioritised replay (PER) with an HMM-aware priority.

Priority of transition i (generalises the paper's Eq. priority):

        p_i = |delta_i| + xi + kappa * h_i

   h_i = 0                                  -> standard PER                    (kappa = 0)
   h_i = A[z_i, z_i+1]                      -> the original paper's term       ("paper")
   h_i = min(KL(b_i+1 || A^T b_i)/(3*m),1)  -> Bayesian surprise of the HMM    ("surprise")
         (m = running mean of the KL; normalising makes kappa scale-free)

Sampling: P(i) = p_i^alpha / sum_k p_k^alpha ;  IS weights w_i = (N P(i))^-beta / max_batch.
(A flat array + cumsum is used instead of a sum-tree: for 10^5 transitions it costs ~0.1 ms and
is easier to verify.)
"""
from __future__ import annotations
import numpy as np


class Replay:
    def __init__(self, capacity, in_dim, rng, per=False, alpha=0.6, kappa=0.0, xi=1e-6):
        self.cap, self.rng, self.per, self.alpha, self.kappa, self.xi = capacity, rng, per, alpha, kappa, xi
        self.x = np.zeros((capacity, in_dim), np.float32)
        self.x2 = np.zeros((capacity, in_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.h = np.zeros(capacity, np.float32)       # HMM priority term h_i
        self.pa = np.zeros(capacity, np.float64)      # p_i ^ alpha
        self.p = np.zeros(capacity, np.float64)
        self.cnt = np.zeros(capacity, np.int32)       # how often each transition was replayed
        self.size = 0
        self.ptr = 0
        self.pmax = 1.0

    def add(self, x, a, r, x2, h):
        n = len(a)
        idx = (self.ptr + np.arange(n)) % self.cap
        self.x[idx], self.a[idx], self.r[idx], self.x2[idx], self.h[idx] = x, a, r, x2, h
        self.p[idx] = self.pmax                      # new transitions get the max priority (standard PER)
        self.pa[idx] = self.pmax ** self.alpha
        self.cnt[idx] = 0
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def sample(self, B, beta):
        if not self.per:
            idx = self.rng.integers(0, self.size, B)
            return idx, np.ones(B, np.float32)
        cs = np.cumsum(self.pa[:self.size])
        idx = np.searchsorted(cs, self.rng.random(B) * cs[-1])
        idx = np.minimum(idx, self.size - 1)
        P = self.pa[idx] / cs[-1]
        w = (self.size * P) ** (-beta)
        return idx, (w / w.max()).astype(np.float32)

    def update(self, idx, td):
        self.cnt[idx] += 1
        if not self.per:
            return
        p = np.abs(td) + self.xi + self.kappa * self.h[idx]
        self.p[idx] = p
        self.pa[idx] = p ** self.alpha
        self.pmax = max(self.pmax * 0.9999, float(p.max()))
