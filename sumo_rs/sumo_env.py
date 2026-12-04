"""SumoGridEnv: drop-in replacement for pesrl.env.GridEnv that drives SUMO through TraCI/libsumo.

Same interface (reset / step / metrics, StepOut), same observation (13 numbers per intersection), same
health channel, same sensing model (noise, drop-out, detector hit rate), same demand generator
(hidden 3-regime Markov chain, per-entry Poisson arrivals, EV Poisson process), same reward.
Only the traffic dynamics are SUMO's (car following, junction conflicts, real queues).

Select it with   PESRL_ENV=sumo     (scripts/run_sumo.py does this).
Optional env vars: PESRL_HORIZON (episode length in s), PESRL_SUMO_GUI=1, PESRL_USE_TRACI_SOCKET=1,
                   PESRL_FAKE_TRACI=1 (unit-test backend, no SUMO needed).
"""
from __future__ import annotations
import os, sys, shutil, socket
import numpy as np

from pesrl.config import SCENARIOS, regime_chain, REGIME_RATES
from pesrl.env import (EnvConfig, StepOut, NXT, ENTRIES, N_INT, N_APP, OBS_DIM, HEALTH_DIM, HMM_DIM)
from . import network

STORAGE = 40.0          # vehicles per 300 m link (7.5 m per vehicle)
_BACKEND = {}


def _backend():
    """Import libsumo (fast, in-process) or traci (socket).  Returns (module, is_libsumo)."""
    if "t" in _BACKEND:
        return _BACKEND["t"], _BACKEND["lib"]
    if os.environ.get("PESRL_FAKE_TRACI") == "1":
        from . import fake_traci as t
        lib = True
    else:
        t, lib = None, False
        if os.environ.get("PESRL_USE_TRACI_SOCKET") != "1":
            try:
                import libsumo as t
                lib = True
            except ImportError:
                t = None
        if t is None:
            try:
                import traci as t
            except ImportError:
                home = os.environ.get("SUMO_HOME")
                if not home:
                    raise RuntimeError("Cannot import traci/libsumo: install SUMO's Python tools "
                                       "(pip install eclipse-sumo traci libsumo) or set SUMO_HOME")
                sys.path.append(os.path.join(home, "tools"))
                import traci as t
    _BACKEND["t"], _BACKEND["lib"] = t, lib
    return t, lib


def _sumo_binary(gui):
    name = "sumo-gui" if gui else "sumo"
    exe = shutil.which(name)
    if exe:
        return exe
    home = os.environ.get("SUMO_HOME")
    if home:
        for c in (os.path.join(home, "bin", name), os.path.join(home, "bin", name + ".exe")):
            if os.path.exists(c):
                return c
    try:                                         # pip install eclipse-sumo
        import sumo
        return os.path.join(sumo.SUMO_HOME, "bin", name)
    except Exception:
        pass
    raise RuntimeError(f"{name} not found: add SUMO's bin folder to PATH or set SUMO_HOME")


def _free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _heading_of_edge(e):
    """Heading (0 S, 1 W, 2 N, 3 E) of the vehicles that travel on an in{k} or out_{i}_{h} edge."""
    if e.startswith("in"):
        return int(e[2:]) % 4
    if e.startswith("out_"):
        return int(e.split("_")[2])
    return None


class SumoGridEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.t_api, self.lib = _backend()
        self.open = False
        self.signal_axes = None        # per junction: list of (axis, is_left) per signal index
        self.metrics_cache = None
        self.label = f"rs{os.getpid()}"

    # ------------------------------------------------------------------ SUMO process
    def _start(self, seed):
        t = self.t_api
        if os.environ.get("PESRL_FAKE_TRACI") == "1":
            t.start(["fake"], seed=seed)
            return
        net = network.build()
        gui = os.environ.get("PESRL_SUMO_GUI") == "1"
        cmd = [_sumo_binary(gui), "-n", net, "-r", network.VTYPES, "--no-step-log", "true", "--no-warnings", "true",
               "--seed", str(int(seed) % 2_000_000_000), "--time-to-teleport", "-1", "--step-length", "1",
               "--waiting-time-memory", "3600", "--duration-log.disable", "true"]
        if gui:
            cmd += ["--start", "true", "--quit-on-end", "true", "--delay", "20"]
        if self.lib:
            t.start(cmd)
        else:
            t.start(cmd, port=_free_port(), label=self.label)
        self.open = True

    def _stop(self):
        if self.open:
            try:
                self.t_api.close()
            except Exception:
                pass
        self.open = False

    def __del__(self):
        try:
            self._stop()
        except Exception:
            pass

    # ------------------------------------------------------------------ signals
    def _read_signals(self):
        """Map every signal index of every junction to (axis, is_left).  axis 0 = NS (headings 0,2), 1 = EW."""
        if self.signal_axes is not None:
            return
        tl = self.t_api.trafficlight
        axes = []
        for i in range(N_INT):
            links = tl.getControlledLinks(f"J{i}")
            lst = []
            for lk in links:
                inlane, outlane = lk[0][0], lk[0][1]
                ein, eout = inlane.rsplit("_", 1)[0], outlane.rsplit("_", 1)[0]
                h, h2 = _heading_of_edge(ein), _heading_of_edge(eout)
                lst.append((h & 1, h2 == (h - 1) % 4))
            axes.append(lst)
        self.signal_axes = axes

    def _state(self, i, axis, yellow=False):
        s = []
        for ax, left in self.signal_axes[i]:
            if ax == axis:
                s.append("y" if yellow else ("g" if left else "G"))
            else:
                s.append("r")
        return "".join(s)

    def _set_green(self, i, axis):
        self.t_api.trafficlight.setRedYellowGreenState(f"J{i}", self._state(i, axis))

    def _set_yellow(self, i, axis):
        self.t_api.trafficlight.setRedYellowGreenState(f"J{i}", self._state(i, axis, yellow=True))

    # ------------------------------------------------------------------ reset
    def reset(self, scenario, seed, **overrides) -> StepOut:
        cfg = self.cfg
        for k, v in overrides.items():
            setattr(cfg, k, v)
        if isinstance(scenario, str):
            scenario = SCENARIOS[scenario]
        self.sc = scenario
        self._stop()
        self.rng = np.random.default_rng(seed)
        self.rrng = np.random.default_rng(int(seed) ^ 0x5F3759DF)          # route / turn sampling
        T = int(os.environ.get("PESRL_HORIZON", cfg.horizon_s))
        self.T = T
        n_min = T // 60 + 1
        if scenario.latent:
            A = regime_chain(scenario.pi, scenario.stay_prob)
            pi0 = np.maximum(np.asarray(scenario.pi, float), 1e-3)
            z = np.empty(n_min, dtype=int)
            z[0] = self.rng.choice(3, p=pi0 / pi0.sum())
            for m in range(1, n_min):
                z[m] = self.rng.choice(3, p=A[z[m - 1]])
        else:
            z = np.ones(n_min, dtype=int)
        rate_min = np.array(REGIME_RATES, float)[z] * scenario.scale
        self.regime_sec = np.repeat(z, 60)[:T]
        rate_sec = np.repeat(rate_min, 60)[:T]
        imb = np.exp(self.rng.normal(0.0, cfg.entry_imbalance_sd, len(ENTRIES)))
        lam = (rate_sec[:, None] / 3600.0) * imb[None, :]
        self.arr = self.rng.poisson(lam)                                     # (T, 8)
        self.ev_spawn = {}
        if scenario.ev_mean_gap_s > 0:
            tt = self.rng.exponential(scenario.ev_mean_gap_s)
            while tt < T - 180:
                self.ev_spawn.setdefault(int(tt), []).append(int(self.rng.integers(len(ENTRIES))))
                tt += self.rng.exponential(scenario.ev_mean_gap_s)

        self._start(seed)
        self._read_signals()
        self.edges_in = [f"in{k}" for k in range(N_APP)]
        self.routes = set()
        self.t = 0
        self.phase = [0] * N_INT
        self.since = [0] * N_INT
        for i in range(N_INT):
            self._set_green(i, 0)
        self.prev_ids = [set() for _ in range(N_APP)]
        self.last_qobs = np.zeros(N_APP)
        self.last_inflow = np.zeros(N_APP)
        self.q_age = np.zeros(N_APP)
        self.ev_active, self.ev_done_waits, self.ev_n = {}, [], 0
        self.ev_flags = np.zeros((N_INT, 2))
        self.m = dict(entered=0, exited=0, qsec=0.0, green_s=0, green_used=0, spill=0, crossed=0, qseries=[], qmax=0)
        self.metrics_cache = None
        return self._observe([0] * N_APP, [0.0] * N_INT, init=True)

    # ------------------------------------------------------------------ demand
    def _route_for(self, k):
        edges = [f"in{k}"]
        tp = self.cfg.turn_probs
        while True:
            h, i = k % 4, k // 4
            turn = int(self.rrng.choice(3, p=tp))
            hh = (h, (h - 1) % 4, (h + 1) % 4)[turn]
            nk = NXT[k][turn]
            if nk >= 0:
                edges.append(f"in{nk}")
                k = nk
            else:
                edges.append(f"out_{i}_{hh}")
                break
        rid = "|".join(edges)
        if rid not in self.routes:
            self.t_api.route.add(rid, edges)
            self.routes.add(rid)
        return rid

    def _insert(self, t):
        api = self.t_api.vehicle
        row = self.arr[t]
        for b in range(len(ENTRIES)):
            for _ in range(int(row[b])):
                vid = f"v{t}_{b}_{_}"
                api.add(vid, self._route_for(ENTRIES[b]), typeID="car", depart="now", departLane="best",
                        departSpeed="max")
        for j, b in enumerate(self.ev_spawn.get(t, ())):
            vid = f"ev{t}_{j}"
            api.add(vid, self._route_for(ENTRIES[b]), typeID="ev", depart="now", departLane="best", departSpeed="max")
            self.ev_active[vid] = 0.0
            self.ev_n += 1

    # ------------------------------------------------------------------ step
    def step(self, actions) -> StepOut:
        cfg, api, m = self.cfg, self.t_api, self.m
        edge, veh, sim = api.edge, api.vehicle, api.simulation
        yellow_s = 3
        switching = []
        for i in range(N_INT):
            a = int(actions[i])
            if a != self.phase[i]:
                switching.append((i, self.phase[i], a))
                self.since[i] = 0
        q_sum = [0.0] * N_APP
        inflow = [0] * N_APP
        ev_wait = [0.0] * N_INT
        used_step = [False] * N_INT
        for sec in range(cfg.decision_s):
            if sec == 0:
                for i, old, new in switching:
                    self._set_yellow(i, old)
            if sec == yellow_s:
                for i, old, new in switching:
                    self._set_green(i, new)
                    self.phase[i] = new
            if self.t < self.T:
                self._insert(self.t)
            sim_step = api.simulationStep
            sim_step()
            m["entered"] += int(sim.getDepartedNumber())
            arrived = set(sim.getArrivedIDList())
            m["exited"] += len(arrived)
            tot = 0
            for k in range(N_APP):
                e = self.edges_in[k]
                cur = set(edge.getLastStepVehicleIDs(e))
                new = len(cur - self.prev_ids[k])
                left = len(self.prev_ids[k] - cur)
                self.prev_ids[k] = cur
                inflow[k] += new
                m["crossed"] += left
                if left:
                    used_step[k >> 2] = True
                qk = int(edge.getLastStepHaltingNumber(e))
                q_sum[k] += qk
                tot += qk
                if qk >= 0.9 * STORAGE:
                    m["spill"] += 1
            m["qsec"] += tot
            for i in range(N_INT):
                in_yellow = any(i == s[0] for s in switching) and sec < yellow_s
                if not in_yellow:
                    m["green_s"] += 1
                    if used_step[i]:
                        m["green_used"] += 1
                        used_step[i] = False
            if self.ev_active:
                self.ev_flags[:] = 0
                for vid in list(self.ev_active):
                    if vid in arrived:
                        self.ev_done_waits.append(self.ev_active.pop(vid))
                        continue
                    try:
                        road = veh.getRoadID(vid)
                    except Exception:
                        continue                                           # not inserted yet
                    if road.startswith("in"):
                        k = int(road[2:])
                        self.ev_flags[k >> 2, k & 1] = 1.0
                        if veh.getSpeed(vid) < 0.1:
                            self.ev_active[vid] += 1.0
                            ev_wait[k >> 2] += 1.0
            self.t += 1
            for i in range(N_INT):
                self.since[i] += 1
        out = self._observe(inflow, ev_wait, q_sum=q_sum)
        if out.done:
            self.metrics_cache = self._metrics_now()
            self._stop()
        return out

    # ------------------------------------------------------------------ observation (identical to GridEnv)
    def _observe(self, inflow, ev_wait, q_sum=None, init=False) -> StepOut:
        cfg, rng = self.cfg, self.rng
        q_true = np.zeros(N_APP) if init else self._q_true
        qo = np.clip(q_true + rng.normal(0.0, cfg.q_noise_sd, N_APP), 0.0, cfg.q_det_max)
        io = rng.binomial(np.asarray(inflow, int), cfg.inflow_detect_p).astype(float)
        miss = np.zeros(N_APP, bool)
        miss2 = np.zeros(N_APP, bool)
        if not init and cfg.dropout_p > 0:
            miss = rng.random(N_APP) < cfg.dropout_p
            qo[miss] = self.last_qobs[miss]
            miss2 = rng.random(N_APP) < cfg.dropout_p
            io[miss2] = self.last_inflow[miss2]
        self.q_age = np.where(miss, self.q_age + 1, 0.0)
        self.last_qobs, self.last_inflow = qo, io
        ev = self.ev_flags.copy()
        obs = np.zeros((N_INT, OBS_DIM), np.float32)
        health = np.zeros((N_INT, HEALTH_DIM), np.float32)
        feat = np.zeros((N_INT, HMM_DIM), np.float32)
        reward = np.zeros(N_INT, np.float32)
        qtot = []
        for i in range(N_INT):
            sl = slice(4 * i, 4 * i + 4)
            obs[i, 0:4] = qo[sl] / 6.0
            obs[i, 4:8] = io[sl] / 3.0
            obs[i, 8 + self.phase[i]] = 1.0
            obs[i, 10] = min(self.since[i], 60) / 60.0
            obs[i, 11:13] = ev[i]
            feat[i] = (io[sl].sum(), qo[sl].sum(), qo[sl].max(), io[4 * i] + io[4 * i + 2], io[4 * i + 1] + io[4 * i + 3])
            health[i, 0:4] = np.minimum(self.q_age[sl], 10.0) / 10.0
            health[i, 4:8] = miss2[sl]
            qtot.append(q_true[sl].sum())
            if q_sum is not None:
                mean_q = sum(q_sum[4 * i:4 * i + 4]) / cfg.decision_s
                reward[i] = -(mean_q / cfg.reward_scale) - cfg.ev_weight * ev_wait[i] / cfg.decision_s
        if not init:
            self.m["qseries"].append(qtot)
            self.m["qmax"] = max(self.m["qmax"], float(q_true.max()))
        t_idx = min(max(self.t - 1, 0), self.T - 1)
        reg = int(self.regime_sec[t_idx])
        return StepOut(obs=obs, feat=feat, reward=reward, q_obs=qo, ev=ev, health=health,
                       phase=np.array(self.phase), since=np.array(self.since), regime=reg, true_state=reg,
                       done=self.t >= self.T)

    @property
    def _q_true(self):
        edge = self.t_api.edge
        return np.array([float(edge.getLastStepHaltingNumber(e)) for e in self.edges_in])

    # ------------------------------------------------------------------ metrics
    def _metrics_now(self):
        m = self.m
        hours = max(self.t, 1) / 3600.0
        qs = np.asarray(m["qseries"]) if m["qseries"] else np.zeros((1, N_INT))
        mean_q = qs.mean(axis=0)
        cv = np.where(mean_q > 1e-9, qs.std(axis=0) / np.maximum(mean_q, 1e-9), 0.0)
        ev_w = self.ev_done_waits + list(self.ev_active.values())
        return dict(
            avg_wait_s=m["qsec"] / max(m["entered"], 1),
            throughput_vph=m["exited"] / hours,
            crossings_per_min_per_int=m["crossed"] / (self.t / 60.0) / N_INT,
            mean_queue=float(qs.mean() / 4.0),
            qsi=float(cv.mean()),
            green_util=100.0 * m["green_used"] / max(m["green_s"], 1),
            stops_per_veh=float("nan"),                       # not available from edge-level TraCI queries
            spillback_frac=m["spill"] / max(self.t * N_INT * 2, 1),
            ev_wait_s=float(np.mean(ev_w)) if ev_w else float("nan"),
            n_ev=len(ev_w),
            entered=m["entered"],
        )

    def metrics(self) -> dict:
        return self.metrics_cache if self.metrics_cache is not None else self._metrics_now()
