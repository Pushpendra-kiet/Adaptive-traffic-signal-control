"""Diagonal-Gaussian hidden Markov model (NumPy only).

* Baum-Welch (EM) in log space, vectorised over equal-length sequences, k-means initialisation
* online normalised forward filtering (vectorised over intersections)
* forward-backward smoothing (used only for offline evaluation)
"""
from __future__ import annotations
import numpy as np

LOG2PI = np.log(2 * np.pi)


def _kmeans(X, k, rng, iters=50):
    # k-means++ init
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.asarray(C)[None]) ** 2).sum(-1), axis=1)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    C = np.asarray(C)
    for _ in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        newC = np.asarray([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return C, lab


class GaussianHMM:
    def __init__(self, n_states=3, var_floor=1e-3, cols=None):
        self.K = n_states
        self.cols = None if cols is None else list(cols)     # which raw features are emissions
        self.var_floor = var_floor
        self.fitted = False

    # ----------------------------------------------------------- emission
    def _sel(self, X):
        X = np.asarray(X, float)
        return X if self.cols is None else X[..., self.cols]

    def _z(self, X):
        return (self._sel(X) - self.f_mu) / self.f_sd

    def log_emission(self, Xs):
        """Xs: standardised (..., M) -> (..., K) log N(x | mu_j, diag var_j)."""
        d = Xs[..., None, :] - self.mu                          # (..., K, M)
        return -0.5 * (d * d / self.var + np.log(self.var) + LOG2PI).sum(-1)

    # ----------------------------------------------------------- fit
    def fit(self, seqs, n_iter=100, tol=1e-4, seed=0, verbose=False):
        """seqs: array (N, T, M) of raw features (equal length)."""
        X = self._sel(seqs)
        N, T, M = X.shape
        flat = X.reshape(-1, M)
        self.f_mu, self.f_sd = flat.mean(0), flat.std(0) + 1e-8
        Z = (X - self.f_mu) / self.f_sd
        rng = np.random.default_rng(seed)
        C, lab = _kmeans(Z.reshape(-1, M), self.K, rng)
        self.mu = C.copy()
        self.var = np.maximum(np.asarray([Z.reshape(-1, M)[lab == j].var(0) if np.any(lab == j)
                                          else np.ones(M) for j in range(self.K)]), self.var_floor)
        self.A = np.full((self.K, self.K), 0.1 / (self.K - 1))
        np.fill_diagonal(self.A, 0.9)
        self.pi = np.full(self.K, 1.0 / self.K)
        prev = -np.inf
        self.ll_history = []
        for it in range(n_iter):
            logB = self.log_emission(Z)                           # (N,T,K)
            alpha, c = self._forward(logB)
            beta = self._backward(logB, c)
            gamma = alpha * beta                                  # (N,T,K)
            gamma /= gamma.sum(-1, keepdims=True)
            # xi summed over t
            Bt = np.exp(logB - logB.max(-1, keepdims=True))
            xi = (alpha[:, :-1, :, None] * self.A[None, None] * (Bt[:, 1:, None, :] * beta[:, 1:, None, :]))
            xi /= xi.sum((-1, -2), keepdims=True) + 1e-300
            xi_sum = xi.sum((0, 1))
            ll = np.log(c).sum() + logB.max(-1).sum()
            self.ll_history.append(ll / (N * T))
            if verbose:
                print(f"EM {it:3d} ll/step = {ll / (N * T):.5f}")
            if it > 0 and abs(ll - prev) / (N * T) < tol:
                break
            prev = ll
            # M-step
            self.pi = gamma[:, 0].mean(0)
            self.A = (xi_sum + 1e-3) / (xi_sum + 1e-3).sum(1, keepdims=True)
            w = gamma.reshape(-1, self.K)
            Zf = Z.reshape(-1, M)
            den = w.sum(0)[:, None] + 1e-12
            self.mu = (w.T @ Zf) / den
            self.var = np.maximum((w.T @ (Zf ** 2)) / den - self.mu ** 2, self.var_floor)
        # label states FF < MO < CG by ordering of mean total load (sum of standardised means)
        order = np.argsort(self.mu.sum(1))
        self.mu, self.var = self.mu[order], self.var[order]
        self.A = self.A[np.ix_(order, order)]
        self.pi = self.pi[order]
        self.fitted = True
        return self

    # ----------------------------------------------------------- forward / backward (batch)
    def _forward(self, logB):
        N, T, K = logB.shape
        Bt = np.exp(logB - logB.max(-1, keepdims=True))          # scaled emissions
        alpha = np.empty((N, T, K))
        c = np.empty((N, T))
        a = self.pi[None] * Bt[:, 0]
        c[:, 0] = a.sum(-1)
        alpha[:, 0] = a / c[:, [0]]
        for t in range(1, T):
            a = (alpha[:, t - 1] @ self.A) * Bt[:, t]
            c[:, t] = a.sum(-1)
            alpha[:, t] = a / c[:, [t]]
        return alpha, c

    def _backward(self, logB, c):
        N, T, K = logB.shape
        Bt = np.exp(logB - logB.max(-1, keepdims=True))
        beta = np.ones((N, T, K))
        for t in range(T - 2, -1, -1):
            beta[:, t] = (self.A @ (Bt[:, t + 1] * beta[:, t + 1]).T).T / c[:, [t + 1]]
        return beta

    # ----------------------------------------------------------- online filtering
    def initial_belief(self, x):
        """x: raw features (n, M) -> belief after the first observation, log c."""
        logB = self.log_emission(self._z(np.asarray(x, float)))
        b = self.pi[None] * np.exp(logB - logB.max(-1, keepdims=True))
        b /= b.sum(-1, keepdims=True)
        return b

    def filter_step(self, b_prev, x):
        """Normalised forward recursion (Eq. filter).  Returns (belief, bayesian_surprise, trans_term).
        bayesian_surprise = KL(b_new || A^T b_prev);  trans_term = A[argmax b_prev, argmax b_new]."""
        logB = self.log_emission(self._z(np.asarray(x, float)))
        prior = b_prev @ self.A
        post = prior * np.exp(logB - logB.max(-1, keepdims=True))
        post /= post.sum(-1, keepdims=True)
        kl = (post * (np.log(post + 1e-12) - np.log(prior + 1e-12))).sum(-1)
        tt = self.A[b_prev.argmax(-1), post.argmax(-1)]
        return post, kl, tt

    def online_update(self, post, x, lr):
        """Stochastic-EM step: nudge emission means/variances towards the data, weighted by the
        filtered posterior (post: (n,K), x: raw (n,*)).  Lets the filter track sensor drift."""
        z = self._z(np.asarray(x, float))[:, None, :]                 # (n,1,M)
        w = post[:, :, None]                                          # (n,K,1)
        d = z - self.mu[None]
        self.mu = self.mu + lr * (w * d).mean(0)
        self.var = np.maximum(self.var + lr * (w * (d * d - self.var[None])).mean(0), self.var_floor)

    def copy(self):
        import copy
        return copy.deepcopy(self)

    # ----------------------------------------------------------- offline evaluation helpers
    def filter_sequence(self, X):
        """X: (T, M) raw -> (T, K) filtered beliefs and per-step log c_t."""
        Z = self._z(np.asarray(X, float))
        logB = self.log_emission(Z)
        mx = logB.max(-1)
        alpha, c = self._forward(logB[None])
        return alpha[0], np.log(c[0]) + mx

    def smooth_sequence(self, X):
        Z = self._z(np.asarray(X, float))
        logB = self.log_emission(Z)[None]
        alpha, c = self._forward(logB)
        beta = self._backward(logB, c)
        g = alpha[0] * beta[0]
        return g / g.sum(-1, keepdims=True)

    def loglik(self, X):
        _, lc = self.filter_sequence(X)
        return float(lc.sum())

    # ----------------------------------------------------------- io
    def save(self, path):
        np.savez(path, cols=np.asarray(self.cols if self.cols is not None else [-1]), A=self.A, pi=self.pi, mu=self.mu, var=self.var, f_mu=self.f_mu, f_sd=self.f_sd,
                 ll=np.asarray(self.ll_history))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        cols = [int(c) for c in d["cols"]]
        h = cls(n_states=d["A"].shape[0], cols=None if cols == [-1] else cols)
        h.A, h.pi, h.mu, h.var, h.f_mu, h.f_sd = d["A"], d["pi"], d["mu"], d["var"], d["f_mu"], d["f_sd"]
        h.ll_history = list(d["ll"])
        h.fitted = True
        return h
