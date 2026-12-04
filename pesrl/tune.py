"""A small, dependency-free genetic algorithm (tournament selection, uniform crossover,
Gaussian/step mutation, elitism).  Used to tune (a) the classic baselines and (b) RL hyper-parameters.

space: list of dicts  {name, kind: 'int'|'float'|'log', lo, hi}
fitness(params: dict) -> float (LOWER is better)
Evaluating a whole generation can be parallelised by passing `map_fn` (e.g. Pool.map)."""
from __future__ import annotations
import numpy as np


def _rand(sp, rng):
    if sp["kind"] == "int":
        return int(rng.integers(sp["lo"], sp["hi"] + 1))
    if sp["kind"] == "log":
        return float(np.exp(rng.uniform(np.log(sp["lo"]), np.log(sp["hi"]))))
    return float(rng.uniform(sp["lo"], sp["hi"]))


def _mutate(v, sp, rng):
    if sp["kind"] == "int":
        return int(np.clip(v + rng.integers(-2, 3), sp["lo"], sp["hi"]))
    if sp["kind"] == "log":
        return float(np.clip(v * np.exp(rng.normal(0, 0.35)), sp["lo"], sp["hi"]))
    return float(np.clip(v + rng.normal(0, 0.15 * (sp["hi"] - sp["lo"])), sp["lo"], sp["hi"]))


def run_ga(space, fitness, pop=16, gens=8, elite=2, p_mut=0.3, seed=0, map_fn=None, seeds_init=None, log=print):
    rng = np.random.default_rng(seed)
    map_fn = map_fn or (lambda f, xs: [f(x) for x in xs])
    P = [{sp["name"]: _rand(sp, rng) for sp in space} for _ in range(pop)]
    for ind in (seeds_init or []):                    # inject known-good starting points (e.g. the defaults)
        P[len(P) - 1 - (seeds_init.index(ind))] = dict(ind)
    hist, best = [], (None, np.inf)
    for g in range(gens):
        fit = list(map_fn(fitness, P))
        order = np.argsort(fit)
        if fit[order[0]] < best[1]:
            best = (dict(P[order[0]]), float(fit[order[0]]))
        hist.append(dict(gen=g, best=float(fit[order[0]]), mean=float(np.mean(fit)), params=dict(P[order[0]])))
        if log:
            log(f"  GA gen {g + 1}/{gens}: best {fit[order[0]]:.3f}  mean {np.mean(fit):.3f}  {P[order[0]]}")
        nxt = [dict(P[i]) for i in order[:elite]]
        while len(nxt) < pop:
            def pick():
                c = rng.choice(len(P), 3, replace=False)
                return P[c[np.argmin([fit[i] for i in c])]]
            a, b = pick(), pick()
            child = {sp["name"]: (a if rng.random() < 0.5 else b)[sp["name"]] for sp in space}
            for sp in space:
                if rng.random() < p_mut:
                    child[sp["name"]] = _mutate(child[sp["name"]], sp, rng)
            nxt.append(child)
        P = nxt
    return best[0], best[1], hist
