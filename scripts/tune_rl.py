#!/usr/bin/env python3
"""Genetic-algorithm tuning of RL hyper-parameters on VALIDATION seeds only.

   python scripts/tune_rl.py --variant dqn_stack --workers 14

The GA tunes the STRONGEST plain baseline (default dqn_stack), not the HMM variants, so tuning cannot
favour the proposed method.  The resulting JSON is then applied to every variant:
   python scripts/run_all.py --profile full --rl-hparams results/tune/best_rl.json --results results/v3_tuned
(use a fresh --results directory: all agents must be retrained with the same hyper-parameters).
"""
import os, sys, json, argparse, tempfile, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from multiprocessing import Pool
from pesrl.tune import run_ga
from pesrl.train import train_variant, fit_hmm
from pesrl.hmm import GaussianHMM

SPACE = [dict(name="lr", kind="log", lo=1e-4, hi=2e-3), dict(name="gamma", kind="float", lo=0.8, hi=0.97),
         dict(name="tau", kind="log", lo=0.003, hi=0.03), dict(name="batch", kind="int", lo=64, hi=256),
         dict(name="updates_per_step", kind="int", lo=1, hi=2)]
DEFAULT = dict(lr=5e-4, gamma=0.9, tau=0.01, batch=128, updates_per_step=2)
ARGS = None


def _one(job):
    params, seed = job
    d = tempfile.mkdtemp(prefix="gatune_")
    hmm = GaussianHMM.load(ARGS["hmm"]) if ARGS["hmm"] else None
    ov = dict(params); ov["batch"] = int(ov["batch"]); ov["updates_per_step"] = int(ov["updates_per_step"])
    train_variant(ARGS["variant"], seed, ARGS["episodes"], hmm, d, eval_every=max(ARGS["episodes"] // 6, 5), n_val=3,
                  overrides=ov, log=None)
    return float(np.load(os.path.join(d, f"{ARGS['variant']}_seed{seed}.npz"))["best_val"])


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="dqn_stack")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--hmm", default=None, help="hmm.npz (only needed if the tuned variant uses the HMM)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "tune"))
    a = ap.parse_args()
    ARGS = dict(variant=a.variant, episodes=a.episodes, hmm=a.hmm)
    os.makedirs(a.out, exist_ok=True)
    seeds = [100 + k for k in range(a.seeds)]          # never used by the main experiments (seeds 0..9)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(ARGS,)) as pool:
        def map_fn(_f, pop):
            jobs = [(p, s) for p in pop for s in seeds]
            r = pool.map(_one, jobs)
            return [float(np.mean(r[i * len(seeds):(i + 1) * len(seeds)])) for i in range(len(pop))]
        best, val, hist = run_ga(SPACE, None, pop=a.pop, gens=a.gens, seed=1, map_fn=map_fn, seeds_init=[DEFAULT])
    json.dump(dict(variant=a.variant, params=best, val_wait=val, default=DEFAULT, history=hist),
              open(os.path.join(a.out, "best_rl.json"), "w"), indent=1)
    print(f"best validation wait {val:.2f}s with {best}  ({(time.time() - t0) / 60:.1f} min)")
    print("saved", os.path.join(a.out, "best_rl.json"))


def _init(args):
    global ARGS
    ARGS = args


if __name__ == "__main__":
    main()
