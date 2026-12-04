#!/usr/bin/env python3
"""Run the whole study.   python scripts/run_all.py --profile standard --workers 8

Stages (each is resumable; existing outputs are skipped):
  tune     genetic-algorithm tuning of the classic baselines on validation seeds
  hmm      fit the HMM offline on training rollouts and evaluate it against the TRUE latent regime
  train    train every (variant, seed) agent
  eval     evaluate all controllers on all scenarios with unseen test seeds
  robust   test-time sensor degradation sweeps
  analyze  statistics, CSV + LaTeX tables
  figures  all figures
"""
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from multiprocessing import Pool

from pesrl.config import EVAL_SCENARIOS, SEED_TEST, SEED_VAL, VAL_SCENARIOS
from pesrl.train import fit_hmm, collect_probe, train_variant, load_agent
from pesrl.agents import VARIANTS, AgentPolicy
from pesrl.controllers import FixedTime, Actuated, MaxPressure, WithEVP
from pesrl.evaluate import run_episode
from pesrl import hmm_eval
from pesrl.hmm import GaussianHMM
from pesrl.tune import run_ga

PROFILES = {   # seeds, episodes, eval episodes per scenario, robustness episodes
    "smoke":    dict(seeds=2, episodes=30,  eval_eps=4,  rob_eps=3,  ga_pop=6,  ga_gens=3),
    "standard": dict(seeds=4, episodes=200, eval_eps=12, rob_eps=6,  ga_pop=12, ga_gens=6),
    "full":     dict(seeds=10, episodes=400, eval_eps=20, rob_eps=10, ga_pop=16, ga_gens=10),
}
MAIN_VARIANTS = list(VARIANTS)      # dqn, dqn_stack, pes_paper, stack_health, stack_rand, rs_dqn
ROB_VARIANTS = list(VARIANTS)
METRICS = ["avg_wait_s", "throughput_vph", "mean_queue", "qsi", "green_util", "stops_per_veh",
           "spillback_frac", "ev_wait_s", "return", "crossings_per_min_per_int"]


def P(R, *a): return os.path.join(R, *a)


# --------------------------------------------------------------------------- stages
def stage_hmm(R, prof):
    f = P(R, "hmm.npz")
    if not os.path.exists(f):
        t = time.time()
        h = fit_hmm(n_episodes=int(os.environ.get("PESRL_HMM_EPS", 36)))
        h.save(f)
        print(f"HMM fitted in {time.time() - t:.1f}s, EM iterations {len(h.ll_history)}")
    h = GaussianHMM.load(f)
    if not os.path.exists(P(R, "hmm_eval.json")):
        recs = hmm_eval.collect_test(int(os.environ.get("PESRL_HMM_TEST", 6)))
        res = dict(main=hmm_eval.evaluate_hmm(h, recs), A=h.A.tolist(), pi=h.pi.tolist(),
                   mu=h.mu.tolist(), var=h.var.tolist())
        # (a) emission feature-set ablation  (b) noise robustness of state recovery
        feats = {"inflow (default)": [0], "inflow NS+EW": [3, 4], "inflow+queue": [0, 1],
                 "inflow+queue+max": [0, 1, 2], "all five": [0, 1, 2, 3, 4]}
        res["feature_sets"] = {}
        from pesrl.config import TRAIN_SCENARIOS, SEED_HMM
        pols = [FixedTime(3), Actuated(), MaxPressure()]
        seqs = []
        for k in range(int(os.environ.get("PESRL_HMM_EPS", 36))):
            _, rec = run_episode(pols[k % 3], TRAIN_SCENARIOS[k % 6], SEED_HMM + k, record=True)
            seqs += [rec["feat"][:, i, :] for i in range(4)]
        for name, cols in feats.items():
            hh = GaussianHMM(cols=cols).fit(np.asarray(seqs))
            e = hmm_eval.evaluate_hmm(hh, recs)
            res["feature_sets"][name] = dict(acc=e["filtered"]["acc"], macro_f1=e["filtered"]["macro_f1"])
        res["noise"] = {}
        for sd in ([] if os.environ.get("PESRL_ENV") == "sumo" else [0.0, 1.0, 2.0, 4.0]):
            e = hmm_eval.evaluate_hmm(h, hmm_eval.collect_test(3, cfg_over=dict(q_noise_sd=sd)))
            res["noise"][f"q_sd={sd}"] = e["filtered"]["acc"]
        for p in ([] if os.environ.get("PESRL_ENV") == "sumo" else [0.0, 0.05, 0.2, 0.4]):
            e = hmm_eval.evaluate_hmm(h, hmm_eval.collect_test(3, cfg_over=dict(dropout_p=p)))
            res["noise"][f"dropout={p}"] = e["filtered"]["acc"]
        for p in ([] if os.environ.get("PESRL_ENV") == "sumo" else [0.6, 0.9]):
            e = hmm_eval.evaluate_hmm(h, hmm_eval.collect_test(3, cfg_over=dict(inflow_detect_p=p)))
            res["noise"][f"detect_p={p}"] = e["filtered"]["acc"]
        json.dump(res, open(P(R, "hmm_eval.json"), "w"), indent=1)
        print("HMM eval: filtered acc %.3f  smoothed %.3f  per-step ML %.3f  majority %.3f" % (
            res["main"]["filtered"]["acc"], res["main"]["smoothed"]["acc"], res["main"]["per_step_ml"]["acc"],
            res["main"]["majority_acc"]))


def _train_job(a):
    R, v, s, episodes, ov = a
    out = P(R, "runs")
    if os.path.exists(P(out, f"{v}_seed{s}.npz")):
        return v, s, "skip"
    hmm = GaussianHMM.load(P(R, "hmm.npz"))
    sumo = os.environ.get("PESRL_ENV") == "sumo"
    probe = None if sumo else collect_probe()
    n_ev_ = int(os.environ.get("PESRL_EVAL_EVERY", max(episodes // 20, 5)))
    train_variant(v, s, episodes, hmm, out, eval_every=n_ev_, n_val=int(os.environ.get("PESRL_NVAL", 3)), probe=probe,
                  overrides=ov or None, log=lambda m: print(m, flush=True))
    return v, s, "done"


def stage_train(R, prof, workers, variants, overrides=None):
    jobs = [(R, v, s, prof["episodes"], overrides) for s in range(prof["seeds"]) for v in variants]
    os.makedirs(P(R, "runs"), exist_ok=True)
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_train_job, jobs):
            pass


def _val_wait(make_policy):
    return float(np.mean([run_episode(make_policy(), sc, SEED_VAL + 100 + k)["avg_wait_s"]
                          for sc in VAL_SCENARIOS for k in range(int(os.environ.get("PESRL_VAL_EPS", 6)))]))


def _fit_fixed(p): return _val_wait(lambda: FixedTime(int(p["steps"])))
def _fit_act(p): return _val_wait(lambda: Actuated(p["min_steps"], max(p["max_steps"], p["min_steps"]), p["hyst"]))
def _fit_mp(p): return _val_wait(lambda: MaxPressure(p["min_steps"], p["margin"]))


def tune_baselines(R, workers=1, pop=16, gens=8):
    """Tune the classic controllers with a genetic algorithm on VALIDATION seeds so that the
    'RL beats classic control' claim is made against well-tuned baselines."""
    f = P(R, "baselines_tuned.json")
    if os.path.exists(f):
        return json.load(open(f))
    spaces = {
        "fixed": ([dict(name="steps", kind="int", lo=1, hi=9)], _fit_fixed, dict(steps=3)),
        "actuated": ([dict(name="min_steps", kind="int", lo=1, hi=4), dict(name="max_steps", kind="int", lo=3, hi=12),
                      dict(name="hyst", kind="float", lo=0.0, hi=5.0)], _fit_act, dict(min_steps=2, max_steps=6, hyst=1.5)),
        "max_pressure": ([dict(name="min_steps", kind="int", lo=1, hi=4), dict(name="margin", kind="float", lo=0.0, hi=5.0)],
                         _fit_mp, dict(min_steps=2, margin=1.0)),
    }
    out = {}
    for name, (space, fit, default) in spaces.items():
        base = fit(default)
        if workers > 1:
            with Pool(workers) as pool:
                best, val, hist = run_ga(space, fit, pop=pop, gens=gens, seed=0, seeds_init=[default], log=None,
                                         map_fn=lambda f, xs: pool.map(f, xs))
        else:
            best, val, hist = run_ga(space, fit, pop=pop, gens=gens, seed=0, seeds_init=[default], log=None)
        out[name] = dict(params=best, val_wait=val, default_params=default, default_val_wait=base, history=hist)
        print(f"GA-tuned {name}: val wait {val:.2f}s (default {base:.2f}s) params {best}", flush=True)
    json.dump(out, open(f, "w"), indent=1)
    return out


def rule_policies(R):
    t = tune_baselines(R)          # cached by stage 'tune'; falls back to a serial run if missing
    fp, ap, mp = t["fixed"]["params"], t["actuated"]["params"], t["max_pressure"]["params"]
    mx = max(ap["max_steps"], ap["min_steps"])
    return {"fixed": FixedTime(int(fp["steps"])), "actuated": Actuated(ap["min_steps"], mx, ap["hyst"]),
            "max_pressure": MaxPressure(mp["min_steps"], mp["margin"]),
            "max_pressure+evp": WithEVP(MaxPressure(mp["min_steps"], mp["margin"]))}


def _rule_job(a):
    R, name, sc, e, ov = a
    pol = rule_policies(R)[name]
    m = run_episode(pol, sc, SEED_TEST + e, **ov)
    return name, sc, e, ov, m


def _eval_agent(a):
    R, v, s, eval_eps = a
    hmm = GaussianHMM.load(P(R, "hmm.npz"))
    ag = load_agent(P(R, "runs", f"{v}_seed{s}.npz"), v, hmm, seed=s)
    pol = AgentPolicy(ag)
    rows = []
    for sc in EVAL_SCENARIOS:
        for e in range(eval_eps):
            m = run_episode(pol, sc, SEED_TEST + e)
            rows.append(dict(ctrl=v, train_seed=s, scenario=sc, eval_ep=e, **{k: m[k] for k in METRICS}))
            if sc == "emergency":      # same agent behind the emergency-vehicle pre-emption shield
                m = run_episode(WithEVP(pol), sc, SEED_TEST + e)
                rows.append(dict(ctrl=v + "+evp", train_seed=s, scenario=sc, eval_ep=e, **{k: m[k] for k in METRICS}))
    return rows


def stage_eval(R, prof, workers, variants):
    f = P(R, "eval_all.csv")
    if os.path.exists(f):
        return
    rows = []
    rule_jobs = [(R, name, sc, e, {}) for name in rule_policies(R) for sc in EVAL_SCENARIOS for e in range(prof["eval_eps"])]
    jobs = [(R, v, s, prof["eval_eps"]) for v in variants for s in range(prof["seeds"])
            if os.path.exists(P(R, "runs", f"{v}_seed{s}.npz"))]
    with Pool(workers) as pool:
        for name, sc, e, ov, m in pool.imap_unordered(_rule_job, rule_jobs):
            rows.append(dict(ctrl=name, train_seed=-1, scenario=sc, eval_ep=e, **{k: m[k] for k in METRICS}))
        for r in pool.imap_unordered(_eval_agent, jobs):
            rows += r
    pd.DataFrame(rows).to_csv(f, index=False)
    print("wrote", f, len(rows), "rows")


# (setting, value, overrides).  Randomised training covers q_noise_sd<=3, dropout<=0.3, hit-rate>=0.6;
# the last value of each sweep and the combined levels 3 go BEYOND that range (extrapolation test).
ROB_SETTINGS = ([("q_noise_sd", x, dict(q_noise_sd=x)) for x in (0.0, 1.0, 2.0, 3.0, 5.0)] +
                [("dropout_p", x, dict(dropout_p=x)) for x in (0.0, 0.05, 0.2, 0.3, 0.5)] +
                [("inflow_detect_p", x, dict(inflow_detect_p=x)) for x in (1.0, 0.9, 0.75, 0.6, 0.45)] +
                [("combined_level", 0, dict()),
                 ("combined_level", 1, dict(q_noise_sd=2.0, dropout_p=0.15, inflow_detect_p=0.8)),
                 ("combined_level", 2, dict(q_noise_sd=3.0, dropout_p=0.3, inflow_detect_p=0.6)),
                 ("combined_level", 3, dict(q_noise_sd=5.0, dropout_p=0.5, inflow_detect_p=0.45))])


# lean mode (used by the SUMO study, where one episode costs seconds instead of milliseconds)
if os.environ.get("PESRL_ROB_LEAN") == "1":
    _LEAN = dict(q_noise_sd=(1.0, 3.0, 5.0), dropout_p=(0.05, 0.3, 0.5), inflow_detect_p=(0.9, 0.6, 0.45))
    ROB_SETTINGS = [x for x in ROB_SETTINGS if x[0] == "combined_level" or x[1] in _LEAN[x[0]]]
if os.environ.get("PESRL_EVAL_SCENARIOS"):
    EVAL_SCENARIOS = tuple(os.environ["PESRL_EVAL_SCENARIOS"].split(","))


def _rob_agent(a):
    R, v, s, n = a
    hmm = GaussianHMM.load(P(R, "hmm.npz"))
    ag = load_agent(P(R, "runs", f"{v}_seed{s}.npz"), v, hmm, seed=s)
    pol = AgentPolicy(ag)
    rows = []
    for key, val, ov in ROB_SETTINGS:
        for sc in ("moderate", "peak"):
            for e in range(n):
                m = run_episode(pol, sc, SEED_TEST + e, **ov)
                rows.append(dict(ctrl=v, train_seed=s, setting=key, value=val, scenario=sc, eval_ep=e,
                                 avg_wait_s=m["avg_wait_s"]))
    return rows


def _rule_rob_job(a):
    R, name, sc, e, ov, key, val = a
    m = run_episode(rule_policies(R)[name], sc, SEED_TEST + e, **ov)
    return name, sc, e, m, key, val


def stage_robust(R, prof, workers):
    f = P(R, "robust.csv")
    if os.path.exists(f):
        return
    rows = []
    rule_jobs = [(R, name, sc, e, ov, key, val) for name in ("fixed", "actuated", "max_pressure")
                 for key, val, ov in ROB_SETTINGS for sc in ("moderate", "peak") for e in range(prof["rob_eps"])]
    with Pool(workers) as pool:
        for name, sc, e, m, key, val in pool.imap_unordered(_rule_rob_job, rule_jobs):
            rows.append(dict(ctrl=name, train_seed=-1, setting=key, value=val, scenario=sc, eval_ep=e, avg_wait_s=m["avg_wait_s"]))
    jobs = [(R, v, s, prof["rob_eps"]) for v in ROB_VARIANTS for s in range(prof["seeds"])
            if os.path.exists(P(R, "runs", f"{v}_seed{s}.npz"))]
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_rob_agent, jobs):
            rows += r
    pd.DataFrame(rows).to_csv(f, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="standard", choices=list(PROFILES))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--results", default=None)
    ap.add_argument("--rl-hparams", default=None, help="JSON from scripts/tune_rl.py (lr, gamma, tau, ...) applied to ALL RL variants; use a NEW --results dir")
    ap.add_argument("--stages", default="hmm,tune,train,eval,robust,analyze,figures")
    ap.add_argument("--variants", default="main", help="main | comma-separated names")
    a = ap.parse_args()
    prof = PROFILES[a.profile]
    R = a.results or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", a.profile)
    os.makedirs(R, exist_ok=True)
    json.dump(dict(profile=a.profile, **prof), open(P(R, "profile.json"), "w"))
    variants = MAIN_VARIANTS if a.variants == "main" else a.variants.split(",")
    st = a.stages.split(",")
    t0 = time.time()
    ov = json.load(open(a.rl_hparams))["params"] if a.rl_hparams else None
    if "hmm" in st: stage_hmm(R, prof)
    if "tune" in st: tune_baselines(R, a.workers, prof["ga_pop"], prof["ga_gens"])
    if "train" in st: stage_train(R, prof, a.workers, variants, ov)
    if "eval" in st: stage_eval(R, prof, a.workers, variants)
    if "robust" in st: stage_robust(R, prof, a.workers)
    if "analyze" in st:
        from pesrl import analysis; analysis.run(R)
    if "figures" in st:
        from pesrl import plots; plots.run(R)
    print(f"all requested stages finished in {(time.time() - t0) / 60:.1f} min -> {R}")


if __name__ == "__main__":
    main()
