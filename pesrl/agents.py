"""DQN agents.  One configurable class covers the baselines and the proposed model.

    name          history  belief  health  randomised-training   role
    dqn              1       -       -            -              plain DQN baseline
    dqn_stack        4       -       -            -              strong baseline (history stacking)
    pes_paper        1      yes      -            -              PREVIOUS WORK: PES-HMM-DL (HMM belief + original priority)
    stack_health     4       -      yes           -              ablation: only the sensor-health channel
    stack_rand       4       -       -           yes             ablation: only randomised sensor degradation
    rs_dqn           4       -      yes          yes             PROPOSED: Robust Sensor-aware history DQN

Shared by all: Double-DQN target, Huber loss, importance weights, one parameter-shared network for the four
intersections (local observations only), soft target update.
The emergency-vehicle SHIELD is a deployment-time wrapper (controllers.WithEVP) applied to any agent.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .env import OBS_DIM, HEALTH_DIM, N_INT
from .nn import MLP, Adam
from .replay import Replay
from .controllers import Policy

N_ACTIONS = 2


@dataclass(frozen=True)
class AgentConfig:
    name: str = "dqn"
    use_belief: bool = False
    use_health: bool = False      # append the sensor-health channel (reading age / missing flags)
    randomize: bool = False       # train under randomly degraded sensors (noise, drop-out, hit-rate)
    frames: int = 1
    per: bool = False
    prio: str = "none"            # none | paper  (paper: kappa * A[z, z'], the original PES-HMM-DL priority)
    kappa: float = 0.0
    alpha: float = 0.6
    beta0: float = 0.4
    xi: float = 1e-6
    gamma: float = 0.9
    lr: float = 5e-4
    hidden: tuple = (128, 64, 32)
    batch: int = 128
    target_every: int = 500
    tau: float = 0.01
    capacity: int = 100_000
    warmup: int = 2000
    updates_per_step: int = 2
    eps_start: float = 1.0
    eps_end: float = 0.05
    double: bool = True


# Ranges used by randomised training (uniform per episode).  Test sweeps deliberately go beyond them.
RANDOMIZE_RANGES = dict(q_noise_sd=(0.0, 3.0), dropout_p=(0.0, 0.3), inflow_detect_p=(0.6, 1.0))

VARIANTS = {
    "dqn":          AgentConfig("dqn"),
    "dqn_stack":    AgentConfig("dqn_stack", frames=4),
    "pes_paper":    AgentConfig("pes_paper", use_belief=True, per=True, prio="paper", kappa=0.1),
    "stack_health": AgentConfig("stack_health", frames=4, use_health=True),
    "stack_rand":   AgentConfig("stack_rand", frames=4, randomize=True),
    "rs_dqn":       AgentConfig("rs_dqn", frames=4, use_health=True, randomize=True),
}

LABELS = {
    "fixed": "Fixed-time (GA-tuned)", "actuated": "Actuated (GA-tuned)", "max_pressure": "Max-pressure (GA-tuned)",
    "max_pressure+evp": "Max-pressure + EV pre-emption",
    "dqn": "DQN", "dqn_stack": "DQN + frame stack", "pes_paper": "PES-HMM-DL (previous work)",
    "stack_health": "Stack + sensor-health", "stack_rand": "Stack + randomised training",
    "rs_dqn": "RS-DQN (proposed)",
}


class BeliefFilter:
    """Online HMM filter shared by all intersections (only used by the previous-work baseline)."""

    def __init__(self, hmm):
        self.hmm = hmm
        self.b = None

    def reset(self, feat):
        self.b = self.hmm.initial_belief(feat)
        return self.b

    def update(self, feat):
        b, kl, tt = self.hmm.filter_step(self.b, feat)
        self.b = b
        return b, tt


class DQNAgent:
    episode = 0

    def __init__(self, cfg: AgentConfig, hmm=None, seed=0, total_episodes=1):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        if (cfg.use_belief or cfg.prio != "none") and hmm is None:
            raise ValueError(f"{cfg.name} needs a fitted HMM")
        self.in_dim = (cfg.frames * OBS_DIM + (3 if cfg.use_belief else 0) + (HEALTH_DIM if cfg.use_health else 0))
        sizes = [self.in_dim, *cfg.hidden, N_ACTIONS]
        self.net, self.tgt = MLP(sizes, self.rng), MLP(sizes, self.rng)
        self.tgt.copy_from(self.net)
        self.opt = Adam(self.net.params(), lr=cfg.lr)
        self.buf = Replay(cfg.capacity, self.in_dim, self.rng, per=cfg.per, alpha=cfg.alpha,
                          kappa=cfg.kappa if cfg.prio != "none" else 0.0, xi=cfg.xi)
        self.total_episodes = max(total_episodes, 1)
        self.updates = 0
        self.filter = BeliefFilter(hmm) if (cfg.use_belief and hmm is not None) else None
        self.hist = None
        self.x = None

    # --------------------------------------------------------- input assembly
    def _build(self, obs, belief, health):
        x = self.hist.reshape(N_INT, -1) if self.cfg.frames > 1 else obs
        if self.cfg.use_belief:
            x = np.concatenate([x, belief], axis=1)
        if self.cfg.use_health:
            x = np.concatenate([x, health], axis=1)
        return x.astype(np.float32)

    def begin_episode(self, out):
        if self.cfg.frames > 1:
            self.hist = np.repeat(out.obs[:, None, :], self.cfg.frames, axis=1)
        b = self.filter.reset(out.feat) if self.filter is not None else None
        self.x = self._build(out.obs, b, out.health)

    def act(self, eps=0.0):
        a = self.net.predict(self.x).argmax(1)
        if eps > 0:
            rand = self.rng.random(N_INT) < eps
            a = np.where(rand, self.rng.integers(0, N_ACTIONS, N_INT), a)
        return a

    def observe(self, a, out, learn=True):
        cfg = self.cfg
        if cfg.frames > 1:
            self.hist = np.concatenate([self.hist[:, 1:], out.obs[:, None, :]], axis=1)
        h = np.zeros(N_INT, np.float32)
        b = None
        if self.filter is not None:
            b, tt = self.filter.update(out.feat)
            if cfg.prio == "paper":
                h = tt.astype(np.float32)
        x2 = self._build(out.obs, b, out.health)
        if learn:
            self.buf.add(self.x, np.asarray(a), out.reward, x2, h)
            if self.buf.size >= cfg.warmup:
                for _ in range(cfg.updates_per_step):
                    self._learn()
        self.x = x2

    # --------------------------------------------------------- learning
    def beta(self, episode):
        return self.cfg.beta0 + (1.0 - self.cfg.beta0) * min(episode / self.total_episodes, 1.0)

    def _learn(self):
        cfg, buf = self.cfg, self.buf
        idx, w = buf.sample(cfg.batch, self.beta(self.episode))
        x, a, r, x2 = buf.x[idx], buf.a[idx], buf.r[idx], buf.x2[idx]
        n = np.arange(len(idx))
        if cfg.double:
            q2 = self.tgt.predict(x2)[n, self.net.predict(x2).argmax(1)]
        else:
            q2 = self.tgt.predict(x2).max(1)
        y = r + cfg.gamma * q2
        qa, acts = self.net.forward(x)
        td = y - qa[n, a]
        dout = np.zeros_like(qa)
        dout[n, a] = -(w * np.clip(td, -1.0, 1.0)) / len(idx)            # Huber gradient
        gW, gb = self.net.backward(acts, dout)
        self.opt.step(gW + gb)
        buf.update(idx, td)
        self.updates += 1
        if cfg.tau > 0:
            for pt, pn in zip(self.tgt.params(), self.net.params()):
                pt *= (1.0 - cfg.tau)
                pt += cfg.tau * pn
        elif self.updates % cfg.target_every == 0:
            self.tgt.copy_from(self.net)

    def eps(self, episode, n_episodes):
        frac = min(episode / max(0.5 * n_episodes, 1), 1.0)
        return self.cfg.eps_start * (self.cfg.eps_end / self.cfg.eps_start) ** frac

    def td_error(self, x, a, r, x2):
        n = np.arange(len(a))
        q2 = self.tgt.predict(x2)[n, self.net.predict(x2).argmax(1)]
        return float(np.abs(r + self.cfg.gamma * q2 - self.net.predict(x)[n, a]).mean())

    def snapshot(self):
        return self.net.state()

    def restore(self, st):
        self.net.load_state(st)


class AgentPolicy(Policy):
    """Greedy evaluation wrapper (eps=0, no learning)."""

    def __init__(self, agent: DQNAgent, name=None):
        self.agent = agent
        self.name = name or agent.cfg.name

    def reset(self, out, env):
        self.agent.begin_episode(out)
        self._first = True

    def act(self, out, env):
        if not self._first:
            self.agent.observe(None, out, learn=False)
        self._first = False
        return self.agent.act(0.0)
