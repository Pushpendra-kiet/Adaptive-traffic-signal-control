"""Statistics: Welch t-test, Welch CI, Cohen's d, bootstrap CI, Mann-Whitney, Holm correction.
Unit of analysis = one independently trained agent (training seed), never one episode."""
from __future__ import annotations
import numpy as np
from scipy import stats as st


def t_ci(x, level=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan
    h = st.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def welch(a, b, level=0.95):
    """Compare a vs b (difference = mean(a)-mean(b)). Returns dict."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()
    se = np.sqrt(va / na + vb / nb)
    df = se ** 4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)) if se > 0 else na + nb - 2
    t = diff / se if se > 0 else 0.0
    p = 2 * st.t.sf(abs(t), df)
    h = st.t.ppf(0.5 + level / 2, df) * se
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    d = diff / sp if sp > 0 else 0.0
    try:
        mw = st.mannwhitneyu(a, b, alternative="two-sided").pvalue
    except ValueError:
        mw = np.nan
    return dict(diff=diff, lo=diff - h, hi=diff + h, t=t, df=df, p=p, d=d, p_mw=mw)


def bootstrap_diff(a, b, n=10000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia = rng.integers(0, len(a), (n, len(a)))
    ib = rng.integers(0, len(b), (n, len(b)))
    d = a[ia].mean(1) - b[ib].mean(1)
    return tuple(np.quantile(d, [(1 - level) / 2, 0.5 + level / 2]))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj
