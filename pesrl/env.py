"""2x2 signalised grid: fast queue-based (store-and-forward) simulator with partial observability.

Why not SUMO?  The environment is deliberately self-contained (pure Python/NumPy) so that
(i) it runs anywhere, (ii) one 1-hour episode takes a fraction of a second, which makes
multi-seed experiments feasible on a laptop CPU, and (iii) every random draw is seeded.
It is a *mesoscopic* model: vehicles are counted, not individually simulated.  Waiting time is
the exact vehicle-seconds spent in stop-line queues (Little's law), divided by vehicles entered.

Topology (headings): 0=S(+row) 1=W(-col) 2=N(-row) 3=E(+col).  Approach k = 4*i + h is the
approach of intersection i that vehicles with heading h use.  Phase 0 serves headings {0,2}
(north-south traffic), phase 1 serves headings {1,3} (east-west traffic).
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
import numpy as np

from .config import Scenario, SCENARIOS, regime_chain, REGIME_RATES

DR = (1, 0, -1, 0)
DC = (0, -1, 0, 1)
N_INT, N_APP = 4, 16
OBS_DIM = 13
HEALTH_DIM = 8   # per intersection: age of last valid queue reading (x4), inflow-reading-missing flag (x4)
HMM_DIM = 5     # [sum inflow, sum queue, max queue, inflow NS, inflow EW]  (raw detector features)


@dataclass
class EnvConfig:
    horizon_s: int = 3600
    decision_s: int = 10          # agent acts every 10 s: chooses which phase is green
    sat_flow: float = 0.5         # veh/s/approach discharge while green (1800 veh/h)
    lost_time_s: int = 4          # yellow (3 s) + start-up (1 s) every time the phase changes
    link_s: int = 22              # 300 m at ~13.9 m/s
    storage: int = 40             # vehicles per link (spill-back limit)
    turn_probs: tuple = (0.70, 0.15, 0.15)   # straight, left, right
    # --- sensing (partial observability) ---
    q_noise_sd: float = 1.0       # std of queue-length detector error (vehicles)
    q_det_max: float = 30.0       # detector range (saturates)
    inflow_detect_p: float = 0.9  # probability an upstream detector counts a passing vehicle
    dropout_p: float = 0.05       # per-approach probability that a reading is missing (held at last value)
    entry_imbalance_sd: float = 0.2   # per-episode log-normal imbalance between entries
    ev_weight: float = 1.5        # reward weight for emergency-vehicle waiting
    reward_scale: float = 5.0


@dataclass
class StepOut:
    obs: np.ndarray        # (4, 13) normalised local observation for each intersection
    feat: np.ndarray       # (4, 3) raw features for the HMM emission
    reward: np.ndarray     # (4,)
    q_obs: np.ndarray      # (16,) noisy queue readings (used by rule-based controllers)
    ev: np.ndarray         # (4, 2) emergency vehicle flags [NS, EW]
    health: np.ndarray     # (4, 8) sensor-health channel (reading age / missing flags)
    phase: np.ndarray      # (4,)
    since: np.ndarray      # (4,) seconds since last phase change
    regime: int            # latent regime index (0..2) at end of step
    true_state: int        # congestion class of the instantaneous demand (ground truth for HMM scoring)
    done: bool


def _build_topology():
    """For every approach k and turn t (0 straight,1 left,2 right): downstream approach or -1."""
    nxt = [[-1, -1, -1] for _ in range(N_APP)]
    entries = []
    for i in range(N_INT):
        r, c = divmod(i, 2)
        for h in range(4):
            k = 4 * i + h
            ur, uc = r - DR[h], c - DC[h]          # upstream intersection
            if not (0 <= ur < 2 and 0 <= uc < 2):
                entries.append(k)
            for t, hh in enumerate((h, (h - 1) % 4, (h + 1) % 4)):
                nr, nc = r + DR[hh], c + DC[hh]
                if 0 <= nr < 2 and 0 <= nc < 2:
                    nxt[k][t] = 4 * (2 * nr + nc) + hh
    return nxt, entries


NXT, ENTRIES = _build_topology()      # 8 boundary entries


class GridEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()

    # ------------------------------------------------------------------ reset
    def reset(self, scenario: Scenario | str, seed: int, **overrides) -> StepOut:
        cfg = self.cfg
        for k, v in overrides.items():
            setattr(cfg, k, v)
        if isinstance(scenario, str):
            scenario = SCENARIOS[scenario]
        self.sc = scenario
        self.rng = np.random.default_rng(seed)
        self.pyrng = random.Random(seed ^ 0x5F3759DF)
        T = cfg.horizon_s
        n_min = T // 60 + 1

        # latent regime chain (per minute) -> per-second arrays
        if scenario.latent:
            A = regime_chain(scenario.pi, scenario.stay_prob)
            pi0 = np.maximum(np.asarray(scenario.pi, float), 1e-3)
            z = np.empty(n_min, dtype=int)
            z[0] = self.rng.choice(3, p=pi0 / pi0.sum())
            for m in range(1, n_min):
                z[m] = self.rng.choice(3, p=A[z[m - 1]])
        else:
            z = np.ones(n_min, dtype=int)
        self.regime_min = z
        rate_min = np.array(REGIME_RATES, float)[z] * scenario.scale          # veh/h per entry
        self.rate_sec = np.repeat(rate_min, 60)[:T]
        self.regime_sec = np.repeat(z, 60)[:T]
        self.state_sec = self.regime_sec

        imb = np.exp(self.rng.normal(0.0, cfg.entry_imbalance_sd, len(ENTRIES)))
        lam = (self.rate_sec[:, None] / 3600.0) * imb[None, :]          # (T, 8) veh/s
        self.arr = self.rng.poisson(lam).tolist()

        # emergency vehicles
        self.ev_spawn = {}
        if scenario.ev_mean_gap_s > 0:
            t = self.rng.exponential(scenario.ev_mean_gap_s)
            while t < T - 120:
                self.ev_spawn.setdefault(int(t), []).append(int(self.rng.integers(len(ENTRIES))))
                t += self.rng.exponential(scenario.ev_mean_gap_s)
        self.ev_active, self.ev_at, self.ev_done_waits = [], [[] for _ in range(N_APP)], []

        # state
        self.t = 0
        self.P = cfg.link_s + 1
        self.q = [0] * N_APP
        self.pipe = [[0] * N_APP for _ in range(self.P)]
        self.pipe_n = [0] * N_APP
        self.acc = [0.0] * N_APP
        self.phase = [0] * N_INT
        self.lost = [0] * N_INT
        self.since = [0] * N_INT
        self.last_qobs = np.zeros(N_APP)
        self.last_inflow = np.zeros(N_APP)
        self.q_age = np.zeros(N_APP)
        # metrics
        self.m = dict(entered=0, exited=0, qsec=0.0, stops=0, green_s=0, green_used=0,
                      spill=0, crossed=0, qseries=[], qmax=0)
        return self._observe([0] * N_APP, [0.0] * N_INT, init=True)

    # ------------------------------------------------------------------ step
    def step(self, actions) -> StepOut:
        cfg = self.cfg
        q, pipe, pipe_n, acc, lost = self.q, self.pipe, self.pipe_n, self.acc, self.lost
        phase, P, L = self.phase, self.P, cfg.link_s
        sat, storage = cfg.sat_flow, cfg.storage
        t_p0, t_p1 = cfg.turn_probs[0], cfg.turn_probs[0] + cfg.turn_probs[1]
        rnd = self.pyrng.random
        m = self.m

        for i in range(N_INT):
            a = int(actions[i])
            if a != phase[i]:
                phase[i] = a
                lost[i] = cfg.lost_time_s
                self.since[i] = 0

        q_sum = [0.0] * N_APP
        inflow = [0] * N_APP
        ev_wait = [0.0] * N_INT
        used_step = [False] * N_INT

        for _ in range(cfg.decision_s):
            t = self.t
            slot = t % P
            row = pipe[slot]
            # 1) vehicles reaching the stop-line area
            for k in range(N_APP):
                n = row[k]
                if n:
                    i = k >> 2
                    serving = (phase[i] & 1) == (k & 1) and lost[i] == 0
                    if q[k] > 0 or not serving:
                        m["stops"] += n
                    q[k] += n
                    pipe_n[k] -= n
                    row[k] = 0
            if self.ev_active:
                for ev in self.ev_active:
                    if ev["stage"] == "pipe" and ev["arrive"] == t:
                        ev["stage"] = "queue"
                        ev["ahead"] = max(q[ev["k"]] - 1, 0)
                        self.ev_at[ev["k"]].append(ev)
            # 2) exogenous arrivals enter the entry links
            ext = self.arr[t]
            dst = pipe[(t + L) % P]
            for b in range(8):
                n = ext[b]
                if n:
                    k = ENTRIES[b]
                    dst[k] += n
                    pipe_n[k] += n
                    inflow[k] += n
                    m["entered"] += n
            for b in self.ev_spawn.get(t, ()):
                k = ENTRIES[b]
                dst[k] += 1
                pipe_n[k] += 1
                inflow[k] += 1
                m["entered"] += 1
                ev = dict(k=k, stage="pipe", arrive=t + L, ahead=0, wait=0.0)
                self.ev_active.append(ev)
            # 3) discharge
            for i in range(N_INT):
                if lost[i] > 0:
                    lost[i] -= 1
                    continue
                base = i << 2
                hs = (0, 2) if phase[i] == 0 else (1, 3)
                m["green_s"] += 1
                used = False
                for h in hs:
                    k = base + h
                    if q[k] <= 0:
                        acc[k] = 0.0
                        continue
                    acc[k] += sat
                    if acc[k] < 1.0:
                        continue
                    head_ev = None
                    evl = self.ev_at[k]
                    if evl:
                        for ev in evl:
                            if ev["ahead"] == 0:
                                head_ev = ev
                                break
                    if head_ev is not None:
                        turn = 0
                    else:
                        u = rnd()
                        turn = 0 if u < t_p0 else (1 if u < t_p1 else 2)
                    nk = NXT[k][turn]
                    if nk >= 0 and q[nk] + pipe_n[nk] >= storage:
                        m["spill"] += 1
                        acc[k] = 1.0
                        continue
                    q[k] -= 1
                    acc[k] -= 1.0
                    m["crossed"] += 1
                    used = True
                    if nk >= 0:
                        pipe[(t + L) % P][nk] += 1
                        pipe_n[nk] += 1
                        inflow[nk] += 1
                    else:
                        m["exited"] += 1
                    if evl:
                        if head_ev is not None:
                            evl.remove(head_ev)
                            if nk >= 0:
                                head_ev["k"] = nk
                                head_ev["stage"] = "pipe"
                                head_ev["arrive"] = t + L
                            else:
                                head_ev["stage"] = "done"
                                self.ev_active.remove(head_ev)
                                self.ev_done_waits.append(head_ev["wait"])
                        for ev in evl:
                            ev["ahead"] -= 1
                if used:
                    m["green_used"] += 1
                    used_step[i] = True
            # 4) accumulate waiting
            tot = 0
            for k in range(N_APP):
                qk = q[k]
                q_sum[k] += qk
                tot += qk
            m["qsec"] += tot
            if self.ev_active:
                for ev in self.ev_active:
                    if ev["stage"] == "queue":
                        ev["wait"] += 1.0
                        ev_wait[ev["k"] >> 2] += 1.0
            self.t += 1
            for i in range(N_INT):
                self.since[i] += 1
        return self._observe(inflow, ev_wait, q_sum=q_sum)

    # ------------------------------------------------------------------ observation
    def _observe(self, inflow, ev_wait, q_sum=None, init=False) -> StepOut:
        cfg = self.cfg
        rng = self.rng
        q_true = np.asarray(self.q, float)
        qo = np.clip(q_true + rng.normal(0.0, cfg.q_noise_sd, N_APP), 0.0, cfg.q_det_max)
        io = rng.binomial(np.asarray(inflow, int), cfg.inflow_detect_p).astype(float)
        miss = np.zeros(N_APP, bool); miss2 = np.zeros(N_APP, bool)
        if not init and cfg.dropout_p > 0:
            miss = rng.random(N_APP) < cfg.dropout_p
            qo[miss] = self.last_qobs[miss]
            miss2 = rng.random(N_APP) < cfg.dropout_p
            io[miss2] = self.last_inflow[miss2]
        self.q_age = np.where(miss, self.q_age + 1, 0.0)
        self.last_qobs, self.last_inflow = qo, io

        ev = np.zeros((N_INT, 2))
        for e in self.ev_active:
            ev[e["k"] >> 2, (e["k"] & 1)] = 1.0

        obs = np.zeros((N_INT, OBS_DIM), np.float32)
        health = np.zeros((N_INT, HEALTH_DIM), np.float32)
        feat = np.zeros((N_INT, HMM_DIM), np.float32)
        reward = np.zeros(N_INT, np.float32)
        qtot_series = []
        for i in range(N_INT):
            sl = slice(4 * i, 4 * i + 4)
            obs[i, 0:4] = qo[sl] / 6.0
            obs[i, 4:8] = io[sl] / 3.0
            obs[i, 8 + self.phase[i]] = 1.0
            obs[i, 10] = min(self.since[i], 60) / 60.0
            obs[i, 11:13] = ev[i]
            feat[i] = (io[sl].sum(), qo[sl].sum(), qo[sl].max(),
                       io[4 * i] + io[4 * i + 2], io[4 * i + 1] + io[4 * i + 3])
            health[i, 0:4] = np.minimum(self.q_age[sl], 10.0) / 10.0
            health[i, 4:8] = miss2[sl]
            qtot_series.append(q_true[sl].sum())
            if q_sum is not None:
                mean_q = sum(q_sum[4 * i:4 * i + 4]) / cfg.decision_s
                reward[i] = -(mean_q / cfg.reward_scale) - cfg.ev_weight * ev_wait[i] / cfg.decision_s
        if not init:
            self.m["qseries"].append(qtot_series)
            self.m["qmax"] = max(self.m["qmax"], float(q_true.max()))
        t_idx = min(max(self.t - 1, 0), cfg.horizon_s - 1)
        return StepOut(obs=obs, feat=feat, reward=reward, q_obs=qo, ev=ev, health=health,
                       phase=np.array(self.phase), since=np.array(self.since),
                       regime=int(self.regime_sec[t_idx]), true_state=int(self.state_sec[t_idx]),
                       done=self.t >= cfg.horizon_s)

    # ------------------------------------------------------------------ metrics
    def metrics(self) -> dict:
        m, cfg = self.m, self.cfg
        hours = self.t / 3600.0
        qs = np.asarray(m["qseries"]) if m["qseries"] else np.zeros((1, N_INT))
        mean_q = qs.mean(axis=0)
        cv = np.where(mean_q > 1e-9, qs.std(axis=0) / np.maximum(mean_q, 1e-9), 0.0)
        ev_w = self.ev_done_waits + [e["wait"] for e in self.ev_active]
        return dict(
            avg_wait_s=m["qsec"] / max(m["entered"], 1),
            throughput_vph=m["exited"] / hours,
            crossings_per_min_per_int=m["crossed"] / (self.t / 60.0) / N_INT,
            mean_queue=float(qs.mean() / 4.0),               # vehicles per approach
            qsi=float(cv.mean()),
            green_util=100.0 * m["green_used"] / max(m["green_s"], 1),
            stops_per_veh=m["stops"] / max(m["entered"], 1),
            spillback_frac=m["spill"] / max(self.t * N_INT * 2, 1),
            ev_wait_s=float(np.mean(ev_w)) if ev_w else float("nan"),
            n_ev=len(ev_w),
            entered=m["entered"],
        )


def make_env(cfg=None):
    """Environment factory.  PESRL_ENV=sumo selects the SUMO/TraCI backend (see sumo_rs/)."""
    import os
    if os.environ.get("PESRL_ENV", "meso") == "sumo":
        from sumo_rs.sumo_env import SumoGridEnv
        return SumoGridEnv(cfg)
    return GridEnv(cfg)
