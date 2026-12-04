"""Tiny stand-in for TraCI used ONLY to unit-test the Python glue without SUMO (PESRL_FAKE_TRACI=1).
It is a crude queue model (instant movement between edges, 0.5 veh/s discharge on green).  Its numbers
mean nothing; real results need real SUMO."""
from __future__ import annotations
import numpy as np
from collections import deque
from pesrl.env import NXT

_S = {}


def start(cmd, seed=0, **kw):
    rng = np.random.default_rng(seed)
    _S.clear()
    _S.update(rng=rng, q={f"in{k}": deque() for k in range(16)}, route={}, veh={}, pend=[], arrived=[], departed=0,
              state={f"J{i}": "G" * 12 for i in range(4)}, acc={f"in{k}": 0.0 for k in range(16)}, t=0)


def close():
    _S.clear()


def simulationStep():
    S = _S
    S["arrived"] = []
    S["departed"] = 0
    for vid, rid in S["pend"]:
        e = S["route"][rid]
        S["veh"][vid] = [e, 0]
        S["q"][e[0]].append(vid)
        S["departed"] += 1
    S["pend"] = []
    for k in range(16):
        e = f"in{k}"
        i = k // 4
        st = S["state"][f"J{i}"]
        # signal index order used by the fake: 3 links per approach (h*3 .. h*3+2)
        h = k % 4
        green = st[3 * h] in "Gg"
        if green and S["q"][e]:
            S["acc"][e] += 0.5
            if S["acc"][e] >= 1.0:
                S["acc"][e] -= 1.0
                vid = S["q"][e].popleft()
                route, idx = S["veh"][vid]
                idx += 1
                if idx >= len(route):
                    S["arrived"].append(vid)
                    del S["veh"][vid]
                elif route[idx].startswith("out_"):
                    S["arrived"].append(vid)
                    del S["veh"][vid]
                else:
                    S["veh"][vid][1] = idx
                    S["q"][route[idx]].append(vid)
    S["t"] += 1


class _Sim:
    def getDepartedNumber(self): return _S["departed"]
    def getArrivedIDList(self): return tuple(_S["arrived"])


class _Route:
    def add(self, rid, edges): _S["route"][rid] = list(edges)


class _Veh:
    def add(self, vid, rid, typeID="car", **kw): _S["pend"].append((vid, rid))
    def getRoadID(self, vid):
        if vid not in _S["veh"]: raise KeyError(vid)
        r, i = _S["veh"][vid]
        return r[i]
    def getSpeed(self, vid): return 0.0


class _Edge:
    def getLastStepVehicleIDs(self, e): return tuple(_S["q"][e])
    def getLastStepHaltingNumber(self, e): return len(_S["q"][e])


class _TL:
    def getControlledLinks(self, tls):
        i = int(tls[1:])
        out = []
        for h in range(4):
            k = 4 * i + h
            for t, hh in enumerate((h, (h - 1) % 4, (h + 1) % 4)):
                nk = NXT[k][t]
                outl = f"in{nk}_0" if nk >= 0 else f"out_{i}_{hh}_0"
                out.append([(f"in{k}_0", outl, "")])
        return out
    def setRedYellowGreenState(self, tls, state): _S["state"][tls] = state


simulation, route, vehicle, edge, trafficlight = _Sim(), _Route(), _Veh(), _Edge(), _TL()
