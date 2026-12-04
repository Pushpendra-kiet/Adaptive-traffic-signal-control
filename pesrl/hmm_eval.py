"""Sample-level evaluation of the HMM against the generator's TRUE regime (held-out test seeds)."""
from __future__ import annotations
import numpy as np
from .config import SEED_TEST, EVAL_SCENARIOS, SCENARIOS
from .controllers import MaxPressure, FixedTime
from .evaluate import run_episode
from .hmm import GaussianHMM
from .env import N_INT

NAMES = ("FF", "MO", "CG")


def confusion(true, pred, k=3):
    C = np.zeros((k, k), int)
    for a, b in zip(true, pred):
        C[a, b] += 1
    return C


def prf(C):
    tp = np.diag(C).astype(float)
    prec = tp / np.maximum(C.sum(0), 1)
    rec = tp / np.maximum(C.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return prec, rec, f1


def collect_test(n_per_scenario=6, scenarios=("off_peak", "low", "moderate", "peak", "emergency"), cfg_over=None):
    recs = []
    for sc in scenarios:
        for e in range(n_per_scenario):
            pol = MaxPressure() if e % 2 else FixedTime(3)
            _, r = run_episode(pol, sc, SEED_TEST + 500 + e, record=True, **(cfg_over or {}))
            recs.append(r)
    return recs


def evaluate_hmm(hmm: GaussianHMM, recs):
    ytrue, yf, ys, yn = [], [], [], []
    ll = 0.0
    n = 0
    for r in recs:
        for i in range(N_INT):
            f = r["feat"][:, i, :]
            al, lc = hmm.filter_sequence(f)
            ll += lc.sum(); n += len(lc)
            ytrue.append(r["true_state"]); yf.append(al.argmax(1)); ys.append(hmm.smooth_sequence(f).argmax(1))
            Z = hmm._z(f)
            yn.append(hmm.log_emission(Z).argmax(1))           # no temporal model: per-step max-likelihood
    ytrue, yf, ys, yn = map(np.concatenate, (ytrue, yf, ys, yn))
    maj = np.bincount(ytrue).argmax()
    out = {}
    for name, y in dict(filtered=yf, smoothed=ys, per_step_ml=yn).items():
        C = confusion(ytrue, y)
        p, rc, f1 = prf(C)
        out[name] = dict(acc=float(np.trace(C) / C.sum()), macro_f1=float(f1.mean()), conf=C.tolist(),
                         prec=p.tolist(), rec=rc.tolist(), f1=f1.tolist())
    out["majority_acc"] = float((ytrue == maj).mean())
    out["loglik_per_step"] = float(ll / n)
    out["n"] = int(len(ytrue))
    return out
