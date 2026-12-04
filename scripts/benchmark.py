#!/usr/bin/env python3
"""Measure computational cost on YOUR machine (fills the paper's 'computational cost' table)."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from pesrl.env import GridEnv
from pesrl.train import fit_hmm
from pesrl.agents import DQNAgent, VARIANTS

hmm = fit_hmm()
b = hmm.initial_belief(np.ones((4, 5)) * 3)
x = np.random.default_rng(0).poisson(5, (4, 5)).astype(float)
n = 20000; t = time.perf_counter()
for _ in range(n): b, _, _ = hmm.filter_step(b, x)
t_hmm = (time.perf_counter() - t) / n * 1e6
ag = DQNAgent(VARIANTS["pes_paper"], hmm=hmm)
xin = np.random.default_rng(1).random((4, ag.in_dim)).astype(np.float32)
t = time.perf_counter()
for _ in range(n): ag.net.predict(xin)
t_net = (time.perf_counter() - t) / n * 1e6
env = GridEnv(); out = env.reset("peak", 0); t = time.perf_counter()
while not out.done: out = env.step([0, 1, 0, 1])
t_ep = time.perf_counter() - t
print(f"HMM filter step (4 intersections): {t_hmm:8.1f} us")
print(f"Q-network forward (4 intersections): {t_net:6.1f} us")
print(f"Simulated hour of traffic: {t_ep:.3f} s  ({3600 / t_ep:.0f}x real time)")
print(f"Network parameters: {sum(p.size for p in ag.net.params())}")
