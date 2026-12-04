# SUMO validation (sumo_rs/)

Replaces the mesoscopic simulator by SUMO and re-runs the same study (same agents, controllers, GA tuning,
statistics, tables and figures). Use it to answer "does this hold in a real microscopic simulator?".

**Status: written and glue-tested against a fake TraCI backend only. It has not been run against real SUMO.**
Run the checks below first and expect to fix small things (see "Likely trouble spots").

## 0. Requirements
SUMO >= 1.14 with `netconvert` and `sumo` on PATH (or `SUMO_HOME` set), and the Python bindings:
```bash
pip install -r requirements.txt
pip install eclipse-sumo traci libsumo        # skip if SUMO is installed with its own Python tools; libsumo is optional
```
`libsumo` (in-process, fast) is used when importable, otherwise TraCI sockets. `--socket` forces sockets.

## 1. Check the set-up (2-5 minutes)
```bash
python -m sumo_rs.network                     # builds sumo_rs/net/grid.net.xml with netconvert
python scripts/run_sumo.py --check            # one episode per rule-based controller + timings
```
Look at the printed table: `entered` should be about 3500-4500 vehicles for the moderate scenario, waits in the tens of
seconds, max-pressure at least as good as fixed-time, and `max_pressure+evp` giving a clearly shorter EV wait than
`max_pressure`. The wall time per episode decides how to scale the runs. Open the network once to look at it:
`PESRL_SUMO_GUI=1 python scripts/run_sumo.py --check` (sumo-gui, slower).

## 2. Smoke test (a few minutes)
```bash
python scripts/run_sumo.py --profile smoke --workers 2 --results results/sumo_smoke
```

## 3. The SUMO study
```bash
python scripts/run_sumo.py --profile validate --workers 6 --results results/sumo
```
`validate`: 5 agents x 4 variants (DQN, DQN+stack, PES-HMM-DL, RS-DQN), 100 training episodes, 5 test episodes per scenario
(moderate, peak, emergency, surge), 13 degradation settings, GA tuning of the classical baselines inside SUMO (population 8, 4 generations).
Add the two ablations with `--variants main`, all seven scenarios with `--all-scenarios`, and a longer study with `--profile full`
(10 agents, 200 episodes). Resumable: rerun the same command after an interruption.

**Budget:** episodes = agents x variants x (training episodes + validation episodes) + tuning + evaluation + robustness.
Measure the seconds per episode with `--check`, divide by the number of workers. If it is too slow, lower `episodes` in `PROFILES`
inside `scripts/run_sumo.py` or `PESRL_HORIZON`.

Output: same `tables/` and `figures/` as the mesoscopic study.

## What is identical to the mesoscopic study
Demand (hidden three-regime chain, 250/450/680 veh/h per entry, per-entry imbalance, Poisson arrivals, EV process), observation
(13 numbers per intersection), sensing model (noise, drop-out, hit rate), health channel, reward, 10 s decisions, agents, shield.

## What differs
- Dynamics are SUMO's: car following (default Krauss, sigma 0.5), real junction conflicts and left turns (permissive, yielding),
  3 s yellow when a phase changes (no extra start-up loss), no teleporting, one lane per approach. Absolute waiting times are therefore
  not comparable to the mesoscopic ones; compare rankings and relative differences.
- Waiting time = vehicle-seconds with speed < 0.1 m/s on the 16 approach edges / vehicles inserted. Vehicles that cannot be inserted
  because the entry link is full are not counted.
- Not available from edge-level queries and reported as NaN or approximate: `stops_per_veh` (NaN), `green_util` (fraction of green seconds
  with a vehicle leaving the approach), `spillback_frac` (approach-seconds with >= 36 halted vehicles).
- EVs are detected without error when on an approach edge and are not given priority by SUMO itself (the shield does that).
- The HMM stage is lean (few fitting episodes, no noise sweeps), so `hmm_eval.json` has no noise table.

## Likely trouble spots (untested against real SUMO)
1. `netconvert` fails or warns about node types: edit `sumo_rs/network.py` (boundary nodes are `dead_end`).
2. Signal states: `getControlledLinks` ordering is read at run time; check in sumo-gui that NS and EW greens alternate and left turns yield.
3. `libsumo` API differences between versions: try `--socket`.
4. `traci.vehicle.add(..., depart="now")` with a full entry link: vehicles wait in SUMO's insertion buffer (see waiting-time note above).
5. Gridlock under heavy demand: teleporting is disabled on purpose; if episodes stall, lower the surge demand or the horizon.
