"""Tiny NumPy MLP + Adam.  No deep-learning framework needed: the networks here (13-128-64-32-2)
are so small that a framework/GPU adds overhead rather than speed."""
from __future__ import annotations
import numpy as np


class MLP:
    def __init__(self, sizes, rng):
        self.sizes = list(sizes)
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            self.W.append((rng.standard_normal((sizes[i], sizes[i + 1])) * np.sqrt(2.0 / sizes[i])).astype(np.float32))
            self.b.append(np.zeros(sizes[i + 1], np.float32))
        self.W[-1] *= 0.1

    def forward(self, x):
        acts = [x]
        h = x
        for i in range(len(self.W) - 1):
            h = np.maximum(h @ self.W[i] + self.b[i], 0.0)
            acts.append(h)
        return h @ self.W[-1] + self.b[-1], acts

    def predict(self, x):
        h = x
        for i in range(len(self.W) - 1):
            h = np.maximum(h @ self.W[i] + self.b[i], 0.0)
        return h @ self.W[-1] + self.b[-1]

    def backward(self, acts, dout):
        L = len(self.W)
        gW, gb = [None] * L, [None] * L
        d = dout
        for i in reversed(range(L)):
            gW[i] = acts[i].T @ d
            gb[i] = d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * (acts[i] > 0)
        return gW, gb

    def params(self):
        return self.W + self.b

    def copy_from(self, other):
        for p, q in zip(self.params(), other.params()):
            p[...] = q

    def state(self):
        return [p.copy() for p in self.params()]

    def load_state(self, st):
        for p, q in zip(self.params(), st):
            p[...] = q


class Adam:
    def __init__(self, params, lr=5e-4, b1=0.9, b2=0.999, eps=1e-8, clip=10.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.clip = params, lr, b1, b2, eps, clip
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        gn = np.sqrt(sum(float((g * g).sum()) for g in grads))
        if gn > self.clip:
            grads = [g * (self.clip / gn) for g in grads]
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)
