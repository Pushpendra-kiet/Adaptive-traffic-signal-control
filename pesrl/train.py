"""HMM fitting and DQN training (one variant x one seed per call)."""
from __future__ import annotations
import time, json, os
import numpy as np

from .config import TRAIN_SCENARIOS, VAL_SCENARIOS, SEED_HMM, SEED_VAL
from .env import make_env, EnvConfig, OBS_DIM, N_INT
from .hmm import GaussianHMM
from .agents import DQNAgent, AgentPolicy, VARIANTS, AgentConfig, RANDOMIZE_RANGES
from .controllers import FixedTime, Actuated, MaxPressure, Policy
from .evaluate import run_episode

HMM_COLS = [0]       # emission features: total upstream-detector inflow (exogenous demand signal)


# ----------------------------------------------------------------------------- HMM
def fit_hmm(n_episodes=36, cols=HMM_COLS, seed=0, env_cfg: EnvConfig | None = None, verbose=False):
    """Fit the HMM once, offline, on rollouts of rule-based controllers (training seeds only)."""
    pols = [FixedTime(3), Actuated(), MaxPressure()]
    seqs = []
    for k in range(n_episodes):
        sc = TRAIN_SCENARIOS[k % len(TRAIN_SCENARIOS)]
        _, rec = run_episode(pols[k % 3], sc, SEED_HMM + k, cfg=env_cfg, record=True)
        for i in range(N_INT):
            seqs.append(rec["feat"][:, i, :])
    return GaussianHMM(cols=cols).fit(np.asarray(seqs), seed=seed, verbose=verbose)


# ----------------------------------------------------------------------------- probe set for TD error
class _RandomHold(Policy):
    """Behaviour policy for the probe set: fixed-time with 30% random phase changes."""
    name = "probe"

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.ft = FixedTime(3)

    def reset(self, out, env):
        self.ft.reset(out, env)

    def act(self, out, env):
        a = self.ft.act(out, env)
        r = self.rng.random(N_INT) < 0.3
        return np.where(r, self.rng.integers(0, 2, N_INT), a)


def collect_probe(env_cfg=None, n_episodes=4, seed=SEED_VAL + 500):
    """A fixed, policy-independent set of transitions (raw obs/feat sequences) held out from training."""
    seqs = []
    for k in range(n_episodes):
        sc = ("moderate", "peak")[k % 2]
        env = make_env(EnvConfig(**vars(env_cfg)) if env_cfg else EnvConfig())
        out = env.reset(sc, seed + k)
        pol = _RandomHold(seed + k)
        pol.reset(out, env)
        obs, feat, act, rew, hl = [out.obs.copy()], [out.feat.copy()], [], [], [out.health.copy()]
        while not out.done:
            a = pol.act(out, env)
            out = env.step(a)
            act.append(a); rew.append(out.reward.copy()); obs.append(out.obs.copy()); feat.append(out.feat.copy()); hl.append(out.health.copy())
        seqs.append(dict(obs=np.asarray(obs), feat=np.asarray(feat), a=np.asarray(act), r=np.asarray(rew), health=np.asarray(hl)))
    return seqs


def probe_inputs(cfg: AgentConfig, hmm, probe):
    """Build (x, a, r, x2) for a variant from the raw probe sequences."""
    X, A, R, X2 = [], [], [], []
    for s in probe:
        obs, feat = s["obs"], s["feat"]
        T1 = len(obs)
        xs = []
        b = hmm.initial_belief(feat[0]) if hmm is not None else None
        hist = np.repeat(obs[0][:, None, :], cfg.frames, axis=1)
        for t in range(T1):
            if t > 0:
                hist = np.concatenate([hist[:, 1:], obs[t][:, None, :]], axis=1)
                if hmm is not None:
                    b, _, _ = hmm.filter_step(b, feat[t])
            x = hist.reshape(N_INT, -1) if cfg.frames > 1 else obs[t]
            if cfg.use_belief:
                x = np.concatenate([x, b], axis=1)
            if cfg.use_health:
                x = np.concatenate([x, s["health"][t]], axis=1)
            xs.append(x)
        xs = np.asarray(xs, np.float32)
        X.append(xs[:-1].reshape(-1, xs.shape[-1])); X2.append(xs[1:].reshape(-1, xs.shape[-1]))
        A.append(s["a"].reshape(-1)); R.append(s["r"].reshape(-1))
    return np.concatenate(X), np.concatenate(A), np.concatenate(R).astype(np.float32), np.concatenate(X2)


# ----------------------------------------------------------------------------- training
def validate(agent, env_cfg, n_val=1):
    pol = AgentPolicy(agent)
    waits, rets = [], []
    for sc in VAL_SCENARIOS:
        for k in range(n_val):
            m = run_episode(pol, sc, SEED_VAL + k, cfg=env_cfg)
            waits.append(m["avg_wait_s"]); rets.append(m["return"])
    return float(np.mean(waits)), float(np.mean(rets))


def train_variant(variant: str, seed: int, episodes: int, hmm, out_dir: str, env_cfg: EnvConfig | None = None,
                  eval_every: int = 10, n_val: int = 1, probe=None, overrides: dict | None = None, log=print):
    cfg = VARIANTS[variant]
    if overrides:
        from dataclasses import replace
        cfg = replace(cfg, **overrides)
    agent = DQNAgent(cfg, hmm=hmm if (cfg.use_belief or cfg.prio != "none") else None, seed=seed,
                     total_episodes=episodes)
    rng = np.random.default_rng(seed + 12345)
    env = make_env(EnvConfig(**vars(env_cfg)) if env_cfg else EnvConfig())
    px = probe_inputs(cfg, hmm if cfg.use_belief else None, probe) if probe is not None else None

    hist = dict(ep=[], train_return=[], train_wait=[], eps=[], val_ep=[], val_wait=[], val_return=[], td_probe=[],
                time=[])
    best, best_w = agent.snapshot(), np.inf
    t0 = time.time()
    for ep in range(episodes):
        agent.episode = ep
        eps = agent.eps(ep, episodes)
        sc = TRAIN_SCENARIOS[int(rng.integers(len(TRAIN_SCENARIOS)))]
        ov = {k: float(rng.uniform(*r)) for k, r in RANDOMIZE_RANGES.items()} if cfg.randomize else {}
        out = env.reset(sc, (seed + 1) * 1_000_000 + ep, **ov)
        agent.begin_episode(out)
        ret = 0.0
        while not out.done:
            a = agent.act(eps)
            out = env.step(a)
            agent.observe(a, out, learn=True)
            ret += float(out.reward.sum())
        m = env.metrics()
        hist["ep"].append(ep); hist["train_return"].append(ret); hist["train_wait"].append(m["avg_wait_s"])
        hist["eps"].append(eps)
        if (ep + 1) % eval_every == 0 or ep == episodes - 1:
            w, r = validate(agent, env_cfg, n_val)
            hist["val_ep"].append(ep + 1); hist["val_wait"].append(w); hist["val_return"].append(r)
            hist["td_probe"].append(agent.td_error(*px) if px is not None else np.nan)
            hist["time"].append(time.time() - t0)
            if w < best_w and eps <= 0.3:           # only trust checkpoints once exploration has mostly decayed
                best_w, best = w, agent.snapshot()
            if log:
                log(f"[{variant} s{seed}] ep {ep + 1:4d}/{episodes} val_wait {w:6.1f}s  td {hist['td_probe'][-1]:.3f}"
                    f"  eps {eps:.2f}  {time.time() - t0:5.0f}s")
    if best_w == np.inf:
        best = agent.snapshot()
    final = agent.snapshot()
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{variant}_seed{seed}"
    diag = {}
    np.savez(os.path.join(out_dir, tag + ".npz"),
             **{f"W{i}": w for i, w in enumerate(best[:len(best) // 2])},
             **{f"b{i}": w for i, w in enumerate(best[len(best) // 2:])},
             **{f"hist_{k}": np.asarray(v, float) for k, v in hist.items()},
             **{f"diag_{k}": v for k, v in diag.items()}, best_val=best_w, train_seconds=time.time() - t0)
    return tag


def load_agent(path, variant, hmm, seed=0):
    cfg = VARIANTS[variant]
    agent = DQNAgent(cfg, hmm=hmm if (cfg.use_belief or cfg.prio != "none") else None, seed=seed)
    d = np.load(path)
    L = len(agent.net.W)
    agent.net.load_state([d[f"W{i}"] for i in range(L)] + [d[f"b{i}"] for i in range(L)])
    return agent
