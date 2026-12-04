"""Scenarios and global configuration.

Latent state
------------
Demand is driven by a hidden 3-state Markov chain (steps of one minute) with the SAME arrival
rate per regime in every scenario:   FF (free-flow) / MO (moderate) / CG (congested).
Scenarios differ in how often each regime occurs (their stationary distribution), not in what a
regime means.  The ground truth used to score the HMM is therefore the generator's regime index,
which is exogenous to the controller and is not an emission feature (the paper's queue-occupancy
reference was both partly circular and controller dependent).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

STATE_NAMES = ("FF", "MO", "CG")
REGIME_RATES = (250.0, 450.0, 680.0)      # veh/h per boundary entry in FF / MO / CG


@dataclass(frozen=True)
class Scenario:
    name: str
    pi: tuple                    # stationary distribution over (FF, MO, CG)
    ev_mean_gap_s: float = 0.0   # >0: Poisson emergency vehicles with this mean gap
    latent: bool = True          # False -> constant demand (control experiment: nothing to infer)
    stay_prob: float = 0.92      # per-minute probability that the least sticky regime is kept
    scale: float = 1.0           # global demand multiplier (used for the unseen "surge" test)


SCENARIOS = {
    "off_peak":   Scenario("off_peak",   (0.80, 0.20, 0.00)),
    "low":        Scenario("low",        (0.55, 0.40, 0.05)),
    "moderate":   Scenario("moderate",   (0.20, 0.60, 0.20)),
    "peak":       Scenario("peak",       (0.05, 0.25, 0.70)),
    "emergency":  Scenario("emergency",  (0.20, 0.60, 0.20), ev_mean_gap_s=600.0),
    "stationary": Scenario("stationary", (0.00, 1.00, 0.00), latent=False),      # control
    # never seen during training -> generalisation test (heavier demand, faster regime switching)
    "surge":      Scenario("surge",      (0.00, 0.30, 0.70), stay_prob=0.85, scale=1.10),
}

TRAIN_SCENARIOS = ("off_peak", "low", "moderate", "peak", "emergency", "stationary")
EVAL_SCENARIOS = ("off_peak", "low", "moderate", "peak", "emergency", "stationary", "surge")
VAL_SCENARIOS = ("moderate", "peak", "emergency")


def regime_chain(pi, stay: float) -> np.ndarray:
    """Reversible banded (FF<->MO<->CG) chain with stationary distribution `pi`
    (Metropolis-Hastings construction); the fastest-leaving regime leaves with prob 1-stay per minute."""
    pi = np.asarray(pi, float)
    if pi.min() <= 0:                                  # keep chain irreducible; vanishing mass
        pi = np.maximum(pi, 1e-3)
        pi /= pi.sum()
    nb = {0: [1], 1: [0, 2], 2: [1]}
    P = np.zeros((3, 3))
    for i in range(3):
        for j in nb[i]:
            qij, qji = 1.0 / len(nb[i]), 1.0 / len(nb[j])
            P[i, j] = qij * min(1.0, pi[j] * qji / (pi[i] * qij))
    leave = P.sum(1)
    P *= (1.0 - stay) / leave.max()
    P[np.arange(3), np.arange(3)] = 1.0 - P.sum(1)
    return P


# Seeds: disjoint ranges so train / validation / test never overlap
SEED_HMM = 10_000
SEED_VAL = 20_000
SEED_TEST = 30_000
