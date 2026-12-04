#!/usr/bin/env python3
"""SUMO validation of the RS-DQN study.   python scripts/run_sumo.py --profile validate --workers 6

Same agents, controllers, statistics and figures as scripts/run_all.py; only the traffic simulator
is replaced by SUMO (through sumo_rs.sumo_env.SumoGridEnv).  One SUMO episode costs seconds, not
milliseconds, so the study is leaner than the mesoscopic one (see PROFILES).  Resumable.

    python scripts/run_sumo.py --check                      # build the net, run 1 episode, print timings
    python scripts/run_sumo.py --profile smoke  --workers 2 --results results/sumo_smoke
    python scripts/run_sumo.py --profile validate --workers 6 --results results/sumo
"""
import os, sys, argparse, time, json

PROFILES = {   # seeds, training episodes, test episodes / scenario, robustness episodes, GA size, + SUMO knobs
    "smoke":    dict(seeds=2, episodes=4,   eval_eps=1,  rob_eps=1, ga_pop=4,  ga_gens=2, horizon=600,
                     hmm_eps=6,  hmm_test=1, val_eps=1, nval=1, eval_every=2),
    "validate": dict(seeds=5, episodes=100, eval_eps=5,  rob_eps=3, ga_pop=8,  ga_gens=4, horizon=3600,
                     hmm_eps=12, hmm_test=2, val_eps=2, nval=1, eval_every=10),
    "full":     dict(seeds=10, episodes=200, eval_eps=10, rob_eps=5, ga_pop=12, ga_gens=5, horizon=3600,
                     hmm_eps=24, hmm_test=3, val_eps=3, nval=1, eval_every=10),
}
DEFAULT_VARIANTS = "dqn,dqn_stack,pes_paper,rs_dqn"      # add the ablations with --variants main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="validate", choices=list(PROFILES))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--results", default=None)
    ap.add_argument("--variants", default=DEFAULT_VARIANTS, help="comma list, or 'main' for all six")
    ap.add_argument("--stages", default="hmm,tune,train,eval,robust,analyze,figures")
    ap.add_argument("--all-scenarios", action="store_true", help="evaluate all 7 scenarios (default: moderate,peak,emergency,surge)")
    ap.add_argument("--check", action="store_true", help="build the network, run one episode per controller, print timings")
    ap.add_argument("--socket", action="store_true", help="use TraCI sockets instead of libsumo")
    a = ap.parse_args()
    prof = PROFILES[a.profile]

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, ".."))
    sys.path.insert(0, here)
    env = os.environ
    env["PESRL_ENV"] = "sumo"
    env["PESRL_HORIZON"] = str(prof["horizon"])
    env["PESRL_HMM_EPS"], env["PESRL_HMM_TEST"] = str(prof["hmm_eps"]), str(prof["hmm_test"])
    env["PESRL_VAL_EPS"], env["PESRL_NVAL"], env["PESRL_EVAL_EVERY"] = str(prof["val_eps"]), str(prof["nval"]), str(prof["eval_every"])
    env["PESRL_ROB_LEAN"] = "1"
    env["PESRL_EVAL_SCENARIOS"] = "off_peak,low,moderate,peak,emergency,stationary,surge" if a.all_scenarios else "moderate,peak,emergency,surge"
    if a.socket:
        env["PESRL_USE_TRACI_SOCKET"] = "1"
    env.setdefault("OMP_NUM_THREADS", "1")

    from sumo_rs import network
    if env.get("PESRL_FAKE_TRACI") != "1":
        network.build()
    if a.check:
        from sumo_check import run_check
        return run_check()

    import run_all as RA                      # imported AFTER the environment variables are set
    from pesrl.agents import VARIANTS
    variants = list(VARIANTS) if a.variants == "main" else a.variants.split(",")
    R = a.results or os.path.join(here, "..", "results", "sumo_" + a.profile)
    os.makedirs(R, exist_ok=True)
    json.dump(dict(profile=a.profile, backend="sumo", **prof), open(os.path.join(R, "profile.json"), "w"))
    st = a.stages.split(",")
    t0 = time.time()
    if "hmm" in st: RA.stage_hmm(R, prof)
    if "tune" in st: RA.tune_baselines(R, a.workers, prof["ga_pop"], prof["ga_gens"])
    if "train" in st: RA.stage_train(R, prof, a.workers, variants, None)
    if "eval" in st: RA.stage_eval(R, prof, a.workers, variants)
    if "robust" in st: RA.stage_robust(R, prof, a.workers)
    if "analyze" in st:
        from pesrl import analysis; analysis.run(R)
    if "figures" in st:
        from pesrl import plots; plots.run(R)
    print(f"finished in {(time.time() - t0) / 60:.1f} min -> {R}")


if __name__ == "__main__":
    main()
