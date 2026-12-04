"""Episode runner and metric collection (shared by training validation, testing and robustness)."""
from __future__ import annotations
import numpy as np
from .env import make_env, EnvConfig


def run_episode(policy, scenario, seed, cfg: EnvConfig | None = None, record=False, **env_overrides):
    """Run one episode with `policy` (rule-based or greedy learned). Returns metrics dict
    (and optionally a per-step record used for HMM evaluation)."""
    env = make_env(EnvConfig(**vars(cfg)) if cfg is not None else EnvConfig())
    out = env.reset(scenario, seed, **env_overrides)
    policy.reset(out, env)
    rec = dict(feat=[], true_state=[], regime=[]) if record else None
    ret = 0.0
    while not out.done:
        a = policy.act(out, env)
        out = env.step(a)
        ret += float(out.reward.sum())
        if record:
            rec["feat"].append(out.feat.copy())
            rec["true_state"].append(out.true_state)
            rec["regime"].append(out.regime)
    m = env.metrics()
    m["return"] = ret
    if record:
        rec = {k: np.asarray(v) for k, v in rec.items()}
        return m, rec
    return m
