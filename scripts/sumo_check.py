"""Sanity check of the SUMO set-up: one episode per rule-based controller with timings, plus an EV episode."""
import time
import numpy as np


def run_check():
    from pesrl.evaluate import run_episode
    from pesrl.controllers import FixedTime, Actuated, MaxPressure, WithEVP
    rows = []
    for name, pol, sc in (("fixed", FixedTime(4), "moderate"), ("actuated", Actuated(), "moderate"),
                          ("max_pressure", MaxPressure(), "moderate"), ("max_pressure", MaxPressure(), "peak"),
                          ("max_pressure", MaxPressure(), "emergency"), ("max_pressure+evp", WithEVP(MaxPressure()), "emergency")):
        t = time.time()
        m = run_episode(pol, sc, 12345)
        dt = time.time() - t
        print(f"{name:17s} {sc:10s} avg_wait {m['avg_wait_s']:6.1f}s  entered {m['entered']:5d}  throughput {m['throughput_vph']:6.0f} veh/h"
              f"  mean_q {m['mean_queue']:5.2f}  EV wait {m['ev_wait_s']:5.1f}s (n={m['n_ev']})  [{dt:.0f}s wall]")
    print("\nWhat to look for:\n * entered ~ 3500-4500 veh/h (moderate) and avg_wait in the tens of seconds, not hundreds\n"
          " * max_pressure <= fixed in wait; max_pressure+evp has a much shorter EV wait than max_pressure\n"
          " * wall time per episode tells you how to scale the profile (see README_SUMO.md)")
