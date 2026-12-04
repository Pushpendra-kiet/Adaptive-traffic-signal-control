"""Rule-based baselines.  All use only the *noisy* sensor readings the RL agents also see."""
from __future__ import annotations
import numpy as np
from .env import NXT, N_INT


class Policy:
    name = "policy"

    def reset(self, out, env): ...
    def act(self, out, env) -> np.ndarray: raise NotImplementedError


class FixedTime(Policy):
    """Two alternating phases, same plan everywhere, no offsets, no response to traffic."""

    def __init__(self, steps_per_phase: int = 3):
        self.n = steps_per_phase
        self.name = f"fixed_{10 * steps_per_phase}s"

    def reset(self, out, env):
        self.k = 0

    def act(self, out, env):
        ph = (self.k // self.n) % 2
        self.k += 1
        return np.full(N_INT, ph)


def _phase_queues(out):
    q = out.q_obs
    ns = np.array([q[4 * i + 0] + q[4 * i + 2] for i in range(N_INT)])
    ew = np.array([q[4 * i + 1] + q[4 * i + 3] for i in range(N_INT)])
    return ns, ew


class Actuated(Policy):
    """Queue-actuated control: extend the current green while its queue is served, switch to the
    other phase once the minimum green has elapsed and the other phase has more demand."""
    name = "actuated"

    def __init__(self, min_steps=2, max_steps=6, hyst=1.5):
        self.mn, self.mx, self.hyst = int(min_steps), int(max_steps), float(hyst)

    def reset(self, out, env):
        self.elapsed = np.ones(N_INT, int) * 0

    def act(self, out, env):
        ns, ew = _phase_queues(out)
        cur = out.phase.copy()
        self.elapsed += 1
        act = cur.copy()
        for i in range(N_INT):
            qc, qo = (ns[i], ew[i]) if cur[i] == 0 else (ew[i], ns[i])
            if self.elapsed[i] >= self.mn and ((qo > qc + self.hyst) or (qc < 1.0 and qo > 1.0)
                                               or (self.elapsed[i] >= self.mx and qo > 0.5)):
                act[i] = 1 - cur[i]
        self.elapsed = np.where(act != cur, 0, self.elapsed)
        return act


class MaxPressure(Policy):
    """Max-pressure: pressure = upstream queue minus turn-weighted downstream queues."""
    name = "max_pressure"

    def __init__(self, min_steps=2, margin=1.0, turn_probs=(0.7, 0.15, 0.15)):
        self.mn, self.margin, self.tp = int(min_steps), float(margin), turn_probs

    def reset(self, out, env):
        self.elapsed = np.zeros(N_INT, int)

    def _pressure(self, out):
        q = out.q_obs
        p = np.zeros((N_INT, 2))
        for i in range(N_INT):
            for h in range(4):
                k = 4 * i + h
                down = 0.0
                for t in range(3):
                    nk = NXT[k][t]
                    if nk >= 0:
                        down += self.tp[t] * q[nk]
                p[i, h & 1] += q[k] - down
        return p

    def act(self, out, env):
        p = self._pressure(out)
        cur = out.phase.copy()
        self.elapsed += 1
        act = cur.copy()
        for i in range(N_INT):
            other = 1 - cur[i]
            if self.elapsed[i] >= self.mn and p[i, other] > p[i, cur[i]] + self.margin:
                act[i] = other
        self.elapsed = np.where(act != cur, 0, self.elapsed)
        return act


class WithEVP(Policy):
    """Wrap a rule-based controller with simple emergency-vehicle pre-emption: if an emergency
    vehicle is detected on an approach that currently has red, switch to serve it."""

    def __init__(self, base: Policy):
        self.base = base
        self.name = base.name + "+evp"

    def reset(self, out, env):
        self.base.reset(out, env)

    def act(self, out, env):
        act = self.base.act(out, env)
        for i in range(N_INT):
            if out.ev[i].any():
                want = int(out.ev[i, 1] > out.ev[i, 0])
                act[i] = want
        # keep base elapsed counters consistent
        if hasattr(self.base, "elapsed"):
            self.base.elapsed = np.where(act != out.phase, 0, self.base.elapsed)
        return act
